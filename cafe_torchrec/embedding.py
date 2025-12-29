# cafe_torchrec/embedding.py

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
    【架构升级版】CAFE Embedding 模块
    
    特性：
    1. Global Shared Hot Table: 所有特征共享一个巨大的热表。
    2. Dynamic Independent Hash Tables: 每个特征拥有独立的动态大小哈希表。
    3. Global Sketching: 统一管理所有特征的频率。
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
        
        # 保存一份原始 List，确保在 forward 中与 CPU Tensor 运算时不报错
        self.global_offsets_list = global_offsets
        
        # 注册 Buffer 
        self.register_buffer('global_offsets', torch.tensor(global_offsets, dtype=torch.int32))
        self.register_buffer('hash_sizes', torch.tensor(hash_sizes, dtype=torch.int32, device=device))
        
        # 初始化 TorchRec EBC
        self.ebc = EmbeddingBagCollection(
            tables=embedding_configs,
            device=device,
        )
        
        self.num_features = len(global_offsets)
        
        # 生成 Key 名称列表
        self.hot_keys = [f"cafe_hot_{i}" for i in range(self.num_features)]
        self.hash_keys = [f"cafe_hash_{i}" for i in range(self.num_features)]
        
        # 状态存储
        self._flat_global_ids_for_update: Optional[torch.Tensor] = None
        self._flat_query_results_for_update: Optional[torch.Tensor] = None
        self._batch_sizes_for_update: Optional[List[int]] = None
        self._needs_grad_processing = False

    def forward(self, 
                dense_x, 
                lS_o: List[torch.Tensor], 
                lS_i: List[torch.Tensor]
               ) -> List[torch.Tensor]:
        """
        前向传播：接收所有特征输入，统一查询 Sketch，并路由到对应的表。
        """
        self._needs_grad_processing = True
        
        # === 1. 数据准备 (Flatten) ===
        flat_global_ids_list = []
        batch_sizes = []
        
        for i, local_ids in enumerate(lS_i):
            local_ids_cpu = local_ids.cpu()
            # Local -> Global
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

        # === 3. 构建 KeyedJaggedTensor ===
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
            
            # A. 热特征路由
            hot_vals = torch.abs(q_res[is_hot])
            
            # B. 冷特征路由
            cold_vals_raw = loc_ids[~is_hot]
            cold_vals = cold_vals_raw % self.hash_sizes[i]
            
            # C. 计算 Lengths
            num_indices = loc_ids.numel()
            offsets_ext = torch.cat([offsets, torch.tensor([num_indices], device=self.device)])
            sample_lens = offsets_ext[1:] - offsets_ext[:-1]
            
            sample_indices = torch.repeat_interleave(
                torch.arange(batch_size_val, device=self.device), sample_lens
            )
            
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

        kjt = KeyedJaggedTensor(
            keys=kjt_keys,
            values=all_values,
            lengths=all_lengths,
        )

        # === 4. EBC 计算 ===
        pooled = self.ebc(kjt)
        
        # === 5. 结果合并 ===
        result_list = []
        for i in range(self.num_features):
            res = pooled[self.hot_keys[i]] + pooled[self.hash_keys[i]]
            result_list.append(res)
            
        return result_list

    @torch.no_grad()
    def update_and_migrate(self):
        """
        [高性能向量化版] 更新阶段：
        1. 收集梯度。
        2. 使用 table_ids 和 scatter_reduce 实现并行的逐表归一化。
           (效果等同于循环，但速度快得多)
        3. 更新 Sketch 并执行 Migration。
        """
        if not self._needs_grad_processing: return
        if self._flat_global_ids_for_update is None: return

        # === 1. 计算原始梯度分数 ===
        input_ids = self._flat_global_ids_for_update 
        query_res = self._flat_query_results_for_update
        
        # scores 存储梯度范数
        scores = torch.zeros(input_ids.shape, dtype=torch.float32, device=self.device)
        split_query = torch.split(query_res, self._batch_sizes_for_update)
        
        # A. Global Hot Table
        hot_param = self.ebc.embedding_bags["global_hot_table"].weight
        if hot_param.grad is not None:
            mask = query_res < 0
            if mask.any():
                indices = torch.nonzero(mask).squeeze(1).to(self.device)
                hot_indices = torch.abs(query_res[mask]).long().to(self.device)
                self._accumulate_grad_norm(hot_param.grad, hot_indices, indices, scores)

        # B. Hash Tables (这部分依然需要循环获取param引用，但计算是向量化的)
        current_idx_offset = 0
        for i in range(self.num_features):
            batch_len = self._batch_sizes_for_update[i]
            q_res_chunk = split_query[i]
            mask_cold = q_res_chunk >= 0
            if mask_cold.any():
                hash_param = self.ebc.embedding_bags[f"cafe_hash_table_{i}"].weight
                if hash_param.grad is not None:
                    cold_vals_shifted = q_res_chunk[mask_cold].long().to(self.device)
                    hash_indices = (cold_vals_shifted - 1) % self.hash_sizes[i]
                    local_indices = torch.nonzero(mask_cold).squeeze(1)
                    global_indices = local_indices.to(self.device) + current_idx_offset
                    self._accumulate_grad_norm(hash_param.grad, hash_indices, global_indices, scores)
            current_idx_offset += batch_len

        # === [核心优化] 2. 向量化逐表归一化 ===
        # 替代之前的 for loop，完全避免 CPU-GPU 同步阻塞
        
        # 2.1 构造 table_ids 索引 (例如: [0,0,0, ..., 1,1,1, ..., 25,25,25])
        batch_sizes_tensor = torch.tensor(self._batch_sizes_for_update, device=self.device)
        table_ids = torch.repeat_interleave(
            torch.arange(len(batch_sizes_tensor), device=self.device),
            batch_sizes_tensor
        )

        # 2.2 计算每张表的总分 (Parallel Reduction)
        num_tables = len(self._batch_sizes_for_update)
        table_sums = torch.zeros(num_tables, device=self.device, dtype=torch.float32)
        # index_add_ 将 scores 按照 table_ids 累加到 table_sums 中
        # table_sums[0] 只包含表 0 的梯度和，与表 1 无关
        table_sums.index_add_(0, table_ids, scores)
        
        # 2.3 计算归一化系数
        # Factor = Batch_Size / (Sum + epsilon)
        table_factors = batch_sizes_tensor.float() / (table_sums + 1e-9)
        
        # 2.4 将系数广播回每个样本
        # 样本属于哪张表，就乘哪张表的系数
        per_sample_factors = table_factors[table_ids]
        
        # 2.5 执行归一化
        scores = scores * per_sample_factors

        # ==========================================

        # === 3. Update Sketch (CPU) ===
        scores_np = scores.cpu().numpy()
        global_ids_np = input_ids.numpy().astype(np.uint32)
        
        migration_mask_np = self.manager.update(global_ids_np + 1, scores_np)
        
        # === 4. Migration ===
        migrated_indices = np.where(migration_mask_np == 1)[0]
        if len(migrated_indices) > 0:
            self._perform_migration(migrated_indices, global_ids_np)

        self._needs_grad_processing = False

    def _accumulate_grad_norm(self, grad, table_indices, score_indices, scores_tensor):
        if grad.is_sparse:
            grad_indices = grad._indices()[0]
            grad_values = grad._values()
            sparse_norms = torch.norm(grad_values, p=2, dim=1)
            temp_buffer = torch.zeros(grad.shape[0], device=self.device)
            temp_buffer.index_add_(0, grad_indices, sparse_norms)
            batch_norms = temp_buffer[table_indices]
        else:
            batch_norms = torch.norm(grad[table_indices], p=2, dim=1)
        
        scores_tensor[score_indices] = batch_norms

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