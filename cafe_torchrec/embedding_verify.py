# cafe_torchrec/embedding_verify.py

import torch
import torch.nn as nn
import numpy as np
from typing import List, Optional

from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

try:
    from .hotsketch_manager import HotSketchManager
except ImportError:
    from hotsketch_manager import HotSketchManager


class CafeEmbeddingBagCollection(nn.Module):
    """
    【验证专用版】CAFE Embedding 模块
    
    用途：
    验证 "Real_n 增长缓慢是否由梯度归一化导致"。
    
    逻辑：
    忽略所有梯度，强制将分数设为 1.0 (模拟频率计数模式)。
    """

    def __init__(
        self,
        embedding_configs: List[EmbeddingBagConfig], 
        hotsketch_manager: HotSketchManager,
        device: torch.device,
        global_offsets: List[int], 
        hash_sizes: List[int],     
    ):
        super().__init__()
        
        self.manager = hotsketch_manager
        self.device = device
        self.global_offsets_list = global_offsets
        
        self.register_buffer('global_offsets', torch.tensor(global_offsets, dtype=torch.int32))
        self.register_buffer('hash_sizes', torch.tensor(hash_sizes, dtype=torch.int32, device=device))
        
        self.ebc = EmbeddingBagCollection(
            tables=embedding_configs,
            device=device,
        )
        
        self.num_features = len(global_offsets)
        self.hot_keys = [f"cafe_hot_{i}" for i in range(self.num_features)]
        self.hash_keys = [f"cafe_hash_{i}" for i in range(self.num_features)]
        
        self._flat_global_ids_for_update: Optional[torch.Tensor] = None
        self._flat_query_results_for_update: Optional[torch.Tensor] = None
        self._batch_sizes_for_update: Optional[List[int]] = None
        self._needs_grad_processing = False

    def forward(self, dense_x, lS_o: List[torch.Tensor], lS_i: List[torch.Tensor]) -> List[torch.Tensor]:
        self._needs_grad_processing = True
        
        # === 1. 数据准备 ===
        flat_global_ids_list = []
        batch_sizes = []
        
        for i, local_ids in enumerate(lS_i):
            local_ids_cpu = local_ids.cpu()
            global_ids = local_ids_cpu + self.global_offsets_list[i]
            flat_global_ids_list.append(global_ids)
            batch_sizes.append(local_ids_cpu.numel())

        all_global_ids = torch.cat(flat_global_ids_list)
        all_global_ids_np = all_global_ids.numpy().astype(np.uint32)
        
        self._flat_global_ids_for_update = all_global_ids
        self._batch_sizes_for_update = batch_sizes
        
        # === 2. Sketch 查询 ===
        query_results_np = self.manager.query(all_global_ids_np + 1)
        query_results = torch.from_numpy(query_results_np).long() 
        self._flat_query_results_for_update = query_results

        # === 3. 构建 KJT ===
        split_query_results = torch.split(query_results, batch_sizes)
        split_local_ids = lS_i 
        split_offsets = lS_o
        
        kjt_keys = []
        kjt_values_list = []
        kjt_lengths_list = []
        
        batch_size_val = len(split_offsets[0])
        
        for i in range(self.num_features):
            q_res = split_query_results[i].to(self.device)
            loc_ids = split_local_ids[i].to(self.device)
            offsets = split_offsets[i].to(self.device)
            is_hot = q_res < 0
            
            hot_vals = torch.abs(q_res[is_hot])
            cold_vals_raw = loc_ids[~is_hot]
            cold_vals = cold_vals_raw % self.hash_sizes[i]
            
            num_indices = loc_ids.numel()
            offsets_ext = torch.cat([offsets, torch.tensor([num_indices], device=self.device)])
            sample_lens = offsets_ext[1:] - offsets_ext[:-1]
            sample_indices = torch.repeat_interleave(torch.arange(batch_size_val, device=self.device), sample_lens)
            
            hot_lengths = torch.bincount(sample_indices, weights=is_hot.float(), minlength=batch_size_val).long()
            cold_lengths = sample_lens - hot_lengths
            
            kjt_keys.extend([self.hot_keys[i], self.hash_keys[i]])
            kjt_values_list.extend([hot_vals, cold_vals])
            kjt_lengths_list.extend([hot_lengths, cold_lengths])

        if kjt_values_list:
            all_values = torch.cat(kjt_values_list)
            all_lengths = torch.cat(kjt_lengths_list)
        else:
            all_values = torch.tensor([], device=self.device)
            all_lengths = torch.tensor([], device=self.device)

        kjt = KeyedJaggedTensor(keys=kjt_keys, values=all_values, lengths=all_lengths)
        pooled = self.ebc(kjt)
        
        result_list = []
        for i in range(self.num_features):
            res = pooled[self.hot_keys[i]] + pooled[self.hash_keys[i]]
            result_list.append(res)
        return result_list

    @torch.no_grad()
    def update_and_migrate(self):
        """
        [验证模式核心逻辑]
        """
        if not self._needs_grad_processing: return
        if self._flat_global_ids_for_update is None: return

        # === 1. 准备数据 ===
        input_ids = self._flat_global_ids_for_update 
        
        # 创建分数 Tensor
        scores = torch.zeros(input_ids.shape, dtype=torch.float32, device=self.device)
        
        # ========================================================
        # 【暴力验证】
        # 不计算任何梯度，也不做任何归一化。
        # 直接填充 1.0，模拟纯粹的频率统计。
        # ========================================================
        scores.fill_(1.0) 
        # ========================================================

        # === 2. Update Sketch (CPU) ===
        scores_np = scores.cpu().numpy()
        global_ids_np = input_ids.numpy().astype(np.uint32)
        
        # 发送 1.0 给 C++
        migration_mask_np = self.manager.update(global_ids_np + 1, scores_np)
        
        # === 3. Migration ===
        migrated_indices = np.where(migration_mask_np == 1)[0]
        if len(migrated_indices) > 0:
            self._perform_migration(migrated_indices, global_ids_np)

        self._needs_grad_processing = False

    def _accumulate_grad_norm(self, grad, table_indices, score_indices, scores_tensor):
        pass # 验证模式不需要计算梯度

    def _perform_migration(self, migrated_indices, global_ids_np):
        migrated_gids = torch.from_numpy(global_ids_np[migrated_indices]).long() 
        new_query_np = self.manager.query(migrated_gids.numpy().astype(np.uint32) + 1)
        new_query = torch.from_numpy(new_query_np).long() 
        
        valid_mask = (new_query < 0)
        if not valid_mask.any(): return
        
        migrated_gids = migrated_gids[valid_mask]
        migrated_gids_gpu = migrated_gids.to(self.device)
        target_hot_indices = torch.abs(new_query[valid_mask]).to(self.device)
        
        feature_idxs = torch.bucketize(migrated_gids_gpu, self.global_offsets, right=True) - 1
        unique_features = torch.unique(feature_idxs)
        hot_param = self.ebc.embedding_bags["global_hot_table"].weight
        
        for f_idx in unique_features:
            mask = (feature_idxs == f_idx)
            gids_sub = migrated_gids_gpu[mask]
            dst_idx_sub = target_hot_indices[mask]
            
            offset = self.global_offsets[f_idx]
            hash_size = self.hash_sizes[f_idx]
            src_hash_indices = (gids_sub - offset) % hash_size
            
            hash_param = self.ebc.embedding_bags[f"cafe_hash_table_{f_idx.item()}"].weight
            hot_param.data[dst_idx_sub] = hash_param.data[src_hash_indices]