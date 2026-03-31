import math
import torch
import torch.distributed as dist

#todo:混合精度
def _flatten_dense_tensors(tensors):
    """flatten成一个大长条，分配一块连续的内存"""
    return torch.cat([t.contiguous().view(-1) for t in tensors])

def _unflatten_dense_tensors(
    flat,
    tensors,
):
    """把flatten成一维的tensor再对应回原始的shape, 
    对这段连续内存建立一个view, 为后续将模型参数指向该连续内存做准备"""
    outputs, offset = [], 0
    for t in tensors:
        n = t.numel()
        outputs.append(flat[offset : offset + n].view(t.shape))
        offset += n
    return outputs

def _get_partition_info(
    params,
    partition_size,
    partition_id,
):
    """
    当all_reduce后, 梯度只更新在模型参数上, 
    当前rank负责的参数切片还没有同步，
    该函数的作用就是为后续step参数更新做些准备工作,
    记录下当前rank都负责哪些param以及该param在该rank中贡献了多少元素 
    """
    start = partition_id * partition_size #该rank负责的flatten长内存的起始位置
    end = start + partition_size #该rank负责的flatten长内存的结束位置
 
    params_in_partition = []
    params_not_in_partition = []
    first_offset = 0
    current_index = 0
    first_included = True
 
    for param in params:
        n = param.numel()
        param_end = current_index + n
 
        if param_end <= start or current_index >= end:
            params_not_in_partition.append(param) #当前参数完全落在rank切片之外
        else:
            #当前参数在该rank中的贡献元素量, 主要考虑头尾参数被截断到不同rank的情况
            contribution = min(param_end, end) - max(current_index, start)
            params_in_partition.append((param, contribution))
 
            if first_included:
                first_offset = max(0, start - current_index)
                first_included = False
 
        current_index += n
    return params_in_partition, params_not_in_partition, first_offset

class ZeRO1Optimizer:
    #allgather分桶传输
    def __init__(
        self,
        params,
        optimizer_cls,
        allgather_bucket_size,
        **optimizer_kwargs,
    ):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.allgather_bucket_size = int(allgather_bucket_size)
 
        # 收集所有需要梯度的参数
        all_params = [p for p in params if p.requires_grad]
        param_tensors = [p.data for p in all_params]
 
        # 计算padding使flatten长度能被world_size整除
        total = sum(t.numel() for t in param_tensors)
        remainder = total % self.world_size
        if remainder > 0:
            self.padding_size = self.world_size - remainder
            padding = torch.zeros(
                self.padding_size,
                dtype=all_params[0].data.dtype,
                device=all_params[0].data.device,
            )
            tensors_to_flatten = param_tensors + [padding]
        else:
            self.padding_size = 0
            tensors_to_flatten = param_tensors
        
        # Flatten 并让 param.data 成为 flatten 的 view
        self.flatten = _flatten_dense_tensors(tensors_to_flatten)
        views = _unflatten_dense_tensors(self.flatten, tensors_to_flatten)
        for param, view in zip(all_params, views):
            param.data = view
 
        self.all_params = all_params
        self.flat_numel = self.flatten.numel()            # 含 padding
        self.partition_size = self.flat_numel // self.world_size
        
        #rank切片的partition view 列表
        self.partitions = [
            self.flatten[r * self.partition_size : (r + 1) * self.partition_size]
            for r in range(self.world_size)
        ]
        #本rank的参数切片, 分配新内存
        self.rank_partition = (
            self.partitions[self.rank]
            .clone()
            .detach()
            .requires_grad_(True)
        )
        #本rank负责的param及param元素贡献
        (
            self.params_in_partition,   
            self.params_not_in_partition,
            self.first_offset,
        ) = _get_partition_info(all_params, self.partition_size, self.rank)

        self.optimizer = optimizer_cls([self.rank_partition], **optimizer_kwargs)

        #分多少个桶及当前rank对每桶贡献元素量
        self._num_shards, self._shard_size = self._calc_shards()
    
    def _calc_shards(self):
        """
        计算分桶数量与rank对每桶贡献元素量
        """
        total_comm = self.partition_size * self.world_size
        num_shards = max(1, total_comm // self.allgather_bucket_size)
        #注意这里的ceil会不会引入 最后一个桶大小不对齐问题 不会 这里固定了桶的最大值 实际数量少的话会padding
        shard_size = math.ceil(self.partition_size / num_shards)
        return num_shards, shard_size

    def _build_partition_grad(self):
        """
        拿到本rank负责的param的梯度并flatten成一维(为了与优化器的rank_partition对齐)
        记得处理最后一个rank有padding的情况
        """
        grad_parts = []
        for i, (param, contribution) in enumerate(self.params_in_partition):
            if param.grad is None:
                seg = torch.zeros(
                    contribution, dtype=param.dtype, device=param.device
                )
            else:
                # reshape 而非 view：非连续 tensor 时自动返回连续副本
                grad_flat = param.grad.reshape(-1)
                offset = self.first_offset if i == 0 else 0
                seg = grad_flat[offset : offset + contribution]
            grad_parts.append(seg)
 
        if grad_parts:
            grad_cat = torch.cat(grad_parts)
        else:
            # 本 rank 分区完全落在 padding 段（极端情况）
            grad_cat = torch.zeros(
                0,
                dtype=self.rank_partition.dtype,
                device=self.rank_partition.device,
            )
        # 补齐 padding 段（partition 末尾可能超出真实参数范围）
        pad_len = self.partition_size - grad_cat.numel()
        if pad_len > 0:
            grad_cat = torch.cat([
                grad_cat,
                torch.zeros(
                    pad_len,
                    dtype=grad_cat.dtype,
                    device=grad_cat.device,
                ),
            ])
        return grad_cat

    def _bucketed_allgather(self):
        """
        分桶 all-gather，将各 rank 更新后参数的分片同步到所有 rank 的 flatten中
        """
        for shard_id in range(self._num_shards):
            shard_start = shard_id * self._shard_size
            actual_len  = min(self._shard_size, self.partition_size - shard_start)
 
            # 统一长度的发送缓冲（不足 shard_size 时末尾为零）
            #可以在init里预分配
            send_buf = torch.zeros(
                self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            # 直接从 rank_partition 取最新值
            send_buf[:actual_len].copy_(
                self.rank_partition.narrow(0, shard_start, actual_len)
            )
            #可以在init里预分配
            recv_buf = torch.empty(
                self.world_size * self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            dist.all_gather_into_tensor(recv_buf, send_buf)
 
            # 将所有 rank 的结果写回 flatten 对应位置
            # 本 rank 的段也在这里完成写回，param.data view 自动感知
            for r in range(self.world_size):
                dst_start = r * self.partition_size + shard_start#该rank负责的当前桶数据在flatten中的起始位置
                src_start = r * self._shard_size#该rank负责的当前桶数据在all-gather后的recv_buf的起始位置
                self.flatten.narrow(0, dst_start, actual_len).copy_(
                    recv_buf[src_start : src_start + actual_len]
                )
    
    def zero_grad(self, set_to_none = True):
        """清空所有参数梯度
        如果不重构的话，各rank直接调用optimizer_cls的zero_grad只会把rank_partition的梯度清空
        完整的模型参数梯度还在all_params里
        """
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
                
       

    def step(self):
        """
        优化器分片更新过程
 
          1. 梯度 all-reduce（均值）-在ddp_bucket.py里处理
          2. 组装本分区梯度并赋给 rank_partition.grad
          3. 底层优化器 step（只更新本分片）
          4. padding 段防御性清零（防止 weight decay 污染）
          5. 分桶 all-gather：同步完整参数到所有 rank
        """
        # ── Step 1: 梯度 all-reduce ────────────────────────────────────────
        #pass
 
        # ── Step 2: 组装本分区梯度 ─────────────────────────────────────────
        self.rank_partition.grad = self._build_partition_grad()
 
        # ── Step 3: 底层优化器更新本分片 ──────────────────────────────────
        self.optimizer.step()
 
        # ── Step 4: padding 防御性清零 ─────────────────────────────────────
        # padding 仅出现在最后一个 rank 的分区末尾
        # AdamW weight decay 对零值参数无害，但防御未来初始化方式改变
        if self.padding_size > 0 and self.rank == self.world_size - 1:
            self.rank_partition.data[-self.padding_size:].zero_()
 
        # ── Step 5: 分桶 all-gather，写回 flatten，param.data 自动同步 ─────
        self._bucketed_allgather()
        
        self.rank_partition.grad = None
 
