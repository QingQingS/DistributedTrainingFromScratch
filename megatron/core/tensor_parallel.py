"""
Tensor Parallelism 核心模块 (v2)
================================
相比 v1 的改进:
  - ColumnParallelLinear / RowParallelLinear 支持 use_bias=False
  - 统一 init_method 接口（可选，默认 xavier_uniform）
"""

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parameter import Parameter
from typing import Optional, Callable
import math

from common.process_group import ParallelContext
from common.utils import divide, get_partition_range


# ──────────────────────────────────────────────
# 属性工具
# ──────────────────────────────────────────────

_MODEL_PARALLEL_ATTRIBUTE_DEFAULTS = {
    "tensor_model_parallel": False,
    "partition_dim": -1,
    "partition_stride": 1,
}


def set_tensor_model_parallel_attributes(tensor, is_parallel, dim, stride):
    for attribute in _MODEL_PARALLEL_ATTRIBUTE_DEFAULTS:
        assert not hasattr(tensor, attribute)
    setattr(tensor, "tensor_model_parallel", is_parallel)
    setattr(tensor, "partition_dim", dim)
    setattr(tensor, "partition_stride", stride)


def _default_init(weight: torch.Tensor):
    nn.init.xavier_uniform_(weight)


# ──────────────────────────────────────────────
# VocabParallelEmbedding
# ──────────────────────────────────────────────

class VocabEmbeddingFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, weight, start_index, end_index, tp_group):
        ctx.save_for_backward(input_, weight)
        ctx.start_index = start_index
        ctx.end_index = end_index
        ctx.tp_group = tp_group

        input_mask = (input_ < start_index) | (input_ >= end_index)
        masked_input = torch.where(
            input_mask, torch.zeros_like(input_), input_ - start_index
        )
        output_parallel = weight[masked_input]
        output_parallel[input_mask, :] = 0.0
        dist.all_reduce(output_parallel.contiguous(), group=tp_group)
        return output_parallel

    @staticmethod
    def backward(ctx, grad_output):
        input_, weight = ctx.saved_tensors
        start_index = ctx.start_index
        end_index = ctx.end_index

        grad_weight = torch.zeros_like(weight)
        input_mask = (input_ < start_index) | (input_ >= end_index)
        valid = ~input_mask
        masked_input = torch.where(
            input_mask, torch.zeros_like(input_), input_ - start_index
        )
        local_indices = masked_input[valid]
        local_grad = grad_output[valid]
        grad_weight.index_add_(
            0, local_indices.view(-1),
            local_grad.view(-1, grad_output.shape[-1]),
        )
        return None, grad_weight, None, None, None


class VocabParallelEmbedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        tp_ctx: ParallelContext,
        params_dtype: torch.dtype = torch.float32,
        init_method: Optional[Callable] = None,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.tp_group = tp_ctx.get_tp_group()
        self.tp_size = tp_ctx.get_tp_world_size()
        self.tp_rank = tp_ctx.get_tp_rank()

        (self.vocab_start_index, self.vocab_end_index) = get_partition_range(
            self.num_embeddings, self.tp_rank, self.tp_size
        )
        self.num_embeddings_per_partition = (
            self.vocab_end_index - self.vocab_start_index
        )

        self.weight = Parameter(
            torch.empty(
                self.num_embeddings_per_partition, self.embedding_dim,
                device=torch.cuda.current_device(), dtype=params_dtype,
            )
        )
        init_fn = init_method or _default_init
        with torch.no_grad():
            init_fn(self.weight)

        set_tensor_model_parallel_attributes(
            tensor=self.weight, is_parallel=True, dim=0, stride=1
        )

    def forward(self, input_):
        return VocabEmbeddingFunction.apply(
            input_, self.weight,
            self.vocab_start_index, self.vocab_end_index,
            self.tp_group,
        )


# ──────────────────────────────────────────────
# ColumnParallelLinear
# ──────────────────────────────────────────────

class ColumnParallelLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, weight, bias, tp_group):
        ctx.save_for_backward(input_, weight)
        ctx.tp_group = tp_group
        ctx.use_bias = bias is not None

        output_parallel = torch.matmul(input_, weight.t())
        if bias is not None:
            output_parallel = output_parallel + bias
        return output_parallel

    @staticmethod
    def backward(ctx, grad_output):
        input_, weight = ctx.saved_tensors

        grad_input = torch.matmul(grad_output, weight)
        dist.all_reduce(grad_input, group=ctx.tp_group)

        grad_output_2d = grad_output.reshape(-1, grad_output.size(-1))
        input_2d = input_.reshape(-1, input_.size(-1))
        grad_weight = torch.matmul(grad_output_2d.t(), input_2d)
        grad_bias = grad_output_2d.sum(dim=0) if ctx.use_bias else None

        return grad_input, grad_weight, grad_bias, None


# def gather_from_tensor_model_parallel_region(output_parallel, group):
#     """将各 rank 的列并行输出在最后一维上拼接。"""
#     world_size = dist.get_world_size(group)
#     if world_size == 1:
#         return output_parallel

#     last_dim = output_parallel.dim() - 1
#     gather_shape = list(output_parallel.shape)
#     gather_shape[0] = gather_shape[0] * world_size
#     gathered = torch.empty(
#         gather_shape, dtype=output_parallel.dtype, device=output_parallel.device,
#     )
#     dist.all_gather_into_tensor(gathered, output_parallel.contiguous(), group=group)
#     chunks = gathered.chunk(world_size, dim=0)
#     return torch.cat(chunks, dim=last_dim).contiguous()

class _GatherFromModelParallelRegion(torch.autograd.Function):
    """
    正向：All-Gather 收集各 rank 的分片，拼成完整 Tensor。
    反向：Reduce-Scatter 将完整梯度求和并分发回各 rank。
    """
    @staticmethod
    def forward(ctx, input_, group):
        ctx.group = group
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return input_

        last_dim = input_.dim() - 1
        # 预分配空间：在最后一维（特征维）扩充 world_size 倍
        input_list = [torch.empty_like(input_) for _ in range(world_size)]
        dist.all_gather(input_list, input_, group=group)
        
        output = torch.cat(input_list, dim=last_dim).contiguous()
        return output

    @staticmethod
    def backward(ctx, grad_output):
        group = ctx.group
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return grad_output, None

        # 正向是 cat (最后一维)，反向就是将梯度按最后一维 split
        last_dim = grad_output.dim() - 1
        grad_chunks = torch.chunk(grad_output, world_size, dim=last_dim)
        
        # 核心：为了保证 grad_input 的正确性，需要进行一次 reduce_scatter 
        # 或者先对所有块求和再分发。但在 ColumnParallel 的 gather 场景下，
        # 反向实际上只需要取出自己对应的那一列梯度。
        
        # 这里的关键是：ColumnParallel 正向输出是拼接，反向对应分片提取
        grad_input = grad_chunks[dist.get_rank(group)].contiguous()
        return grad_input, None

def gather_from_tensor_model_parallel_region(input_, group):
    return _GatherFromModelParallelRegion.apply(input_, group)


class ColumnParallelLinear(nn.Module):
    """列并行线性层: 权重按输出维度 (dim=0) 切分。"""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_ctx: ParallelContext,
        params_dtype: torch.dtype = torch.float32,
        init_method: Optional[Callable] = None,
        gather_output: bool = False,
        use_bias: bool = True,
        stride: int = 1,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.gather_output = gather_output

        self.tp_group = tp_ctx.get_tp_group()
        tp_size = tp_ctx.get_tp_world_size()
        self.output_size_per_partition = divide(output_size, tp_size)

        self.weight = Parameter(
            torch.empty(
                self.output_size_per_partition, self.input_size,
                device=torch.cuda.current_device(), dtype=params_dtype,
            )
        )
        set_tensor_model_parallel_attributes(
            tensor=self.weight, is_parallel=True, dim=0, stride=stride
        )
        init_fn = init_method or _default_init
        with torch.no_grad():
            init_fn(self.weight)

        if use_bias:
            self.bias = Parameter(
                torch.zeros(
                    self.output_size_per_partition,
                    device=torch.cuda.current_device(), dtype=params_dtype,
                )
            )
            set_tensor_model_parallel_attributes(
                tensor=self.bias, is_parallel=True, dim=0, stride=stride
            )
        else:
            self.bias = None

    def forward(self, input_):
        output_parallel = ColumnParallelLinearFunction.apply(
            input_, self.weight, self.bias, self.tp_group
        )
        if self.gather_output:
            return gather_from_tensor_model_parallel_region(
                output_parallel, group=self.tp_group
            )
        return output_parallel


# ──────────────────────────────────────────────
# RowParallelLinear
# ──────────────────────────────────────────────

class RowParallelLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, weight, bias, input_is_parallel,
                tp_group, tp_rank, tp_size, input_size_per_partition):
        ctx.tp_group = tp_group
        ctx.input_is_parallel = input_is_parallel
        ctx.tp_rank, ctx.tp_size = tp_rank, tp_size
        ctx.input_size_per_partition = input_size_per_partition
        ctx.use_bias = bias is not None

        if ctx.input_is_parallel:
            input_parallel = input_
        else:
            input_parallel = torch.split(
                input_, ctx.input_size_per_partition, dim=-1
            )[ctx.tp_rank].contiguous()

        ctx.save_for_backward(input_parallel, weight)
        output_parallel = torch.matmul(input_parallel, weight.t()).contiguous()
        dist.all_reduce(output_parallel, group=ctx.tp_group)

        if bias is not None:
            return output_parallel + bias
        return output_parallel

    @staticmethod
    def backward(ctx, grad_output):
        input_parallel, weight = ctx.saved_tensors
        grad_input_parallel = torch.matmul(grad_output, weight)

        if ctx.input_is_parallel:
            grad_input = grad_input_parallel
        else:
            last_dim = grad_input_parallel.dim() - 1
            shape = list(grad_input_parallel.shape)
            shape[0] = shape[0] * ctx.tp_size
            gather_buf = torch.empty(
                shape, dtype=input_parallel.dtype,
                device=torch.cuda.current_device(),
            )
            dist.all_gather_into_tensor(
                gather_buf, grad_input_parallel.contiguous(), group=ctx.tp_group,
            )
            chunks = gather_buf.chunk(ctx.tp_size, dim=0)
            grad_input = torch.cat(chunks, dim=last_dim).contiguous()

        grad_output_2d = grad_output.reshape(-1, grad_output.size(-1))
        input_parallel_2d = input_parallel.reshape(-1, input_parallel.size(-1))
        grad_weight = grad_output_2d.t() @ input_parallel_2d
        grad_bias = grad_output_2d.sum(dim=0) if ctx.use_bias else None

        return grad_input, grad_weight, grad_bias, None, None, None, None, None


class RowParallelLinear(nn.Module):
    """行并行线性层: 权重按输入维度 (dim=1) 切分。"""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        tp_ctx: ParallelContext,
        input_is_parallel: bool = True,
        params_dtype: torch.dtype = torch.float32,
        init_method: Optional[Callable] = None,
        use_bias: bool = True,
        stride: int = 1,
    ):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.input_is_parallel = input_is_parallel

        self.tp_group = tp_ctx.get_tp_group()
        self.tp_size = tp_ctx.get_tp_world_size()
        self.tp_rank = tp_ctx.get_tp_rank()
        self.input_size_per_partition = divide(input_size, self.tp_size)

        self.weight = Parameter(
            torch.empty(
                self.output_size, self.input_size_per_partition,
                device=torch.cuda.current_device(), dtype=params_dtype,
            )
        )
        set_tensor_model_parallel_attributes(
            tensor=self.weight, is_parallel=True, dim=1, stride=stride
        )
        init_fn = init_method or _default_init
        with torch.no_grad():
            init_fn(self.weight)

        if use_bias:
            self.bias = Parameter(
                torch.zeros(
                    self.output_size,
                    device=torch.cuda.current_device(), dtype=params_dtype,
                )
            )
        else:
            self.bias = None

    def forward(self, x):
        return RowParallelLinearFunction.apply(
            x, self.weight, self.bias, self.input_is_parallel,
            self.tp_group, self.tp_rank, self.tp_size,
            self.input_size_per_partition,
        )


# ──────────────────────────────────────────────
# LMHead
# ──────────────────────────────────────────────

class LMHead(nn.Module):
    """语言模型输出头, 与 VocabParallelEmbedding 权重绑定。"""

    def __init__(self, vocabparallel: VocabParallelEmbedding, tp_ctx: ParallelContext):
        super().__init__()
        self.weight = vocabparallel.weight
        self.tp_group = tp_ctx.get_tp_group()

    def forward(self, input_):
        return ColumnParallelLinearFunction.apply(
            input_, self.weight, None, self.tp_group
        )


# ──────────────────────────────────────────────
# VocabParallelCrossEntropy
# ──────────────────────────────────────────────

class VocabParallelCrossEntropyFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vocab_parallel_logits, target, tp_group,
                vocab_start_index, vocab_end_index):
        ctx.tp_group = tp_group
        ctx.vocab_start_index = vocab_start_index
        ctx.vocab_end_index = vocab_end_index

        vocab_parallel_logits = vocab_parallel_logits.float()

        max_logits = vocab_parallel_logits.max(dim=-1, keepdim=True).values
        dist.all_reduce(max_logits, op=dist.ReduceOp.MAX, group=tp_group)
        vocab_parallel_logits = vocab_parallel_logits - max_logits

        exp_logits = torch.exp(vocab_parallel_logits)
        sum_exp_logits = exp_logits.sum(dim=-1)
        dist.all_reduce(sum_exp_logits, op=dist.ReduceOp.SUM, group=tp_group)

        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        local_indices = torch.where(
            target_mask, torch.zeros_like(target), target - vocab_start_index
        )

        logits_2d = vocab_parallel_logits.view(-1, vocab_parallel_logits.size(-1))
        indices_2d = local_indices.view(-1, 1)
        target_logits = torch.gather(logits_2d, dim=1, index=indices_2d)
        target_logits = target_logits.view_as(target)
        target_logits[target_mask] = 0.0
        dist.all_reduce(target_logits, op=dist.ReduceOp.SUM, group=tp_group)

        loss = torch.log(sum_exp_logits) - target_logits
        ctx.save_for_backward(exp_logits / sum_exp_logits.unsqueeze(-1), target)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        softmax_prob, target = ctx.saved_tensors
        vocab_start_index = ctx.vocab_start_index
        vocab_end_index = ctx.vocab_end_index

        grad_logits = softmax_prob.clone()
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        local_indices = torch.where(
            target_mask, torch.zeros_like(target), target - vocab_start_index
        )

        grad_logits_2d = grad_logits.view(-1, grad_logits.size(-1))
        indices_2d = local_indices.view(-1, 1)
        one_hot_grad = torch.zeros_like(grad_logits_2d)
        one_hot_grad.scatter_(dim=1, index=indices_2d, value=-1.0)
        one_hot_grad.view_as(grad_logits)[target_mask] = 0.0
        grad_logits = grad_logits + one_hot_grad.view_as(grad_logits)

        grad_logits = grad_logits * grad_output.unsqueeze(-1)
        return grad_logits, None, None, None, None


def vocab_parallel_cross_entropy(
    vocab_parallel_logits: torch.Tensor,
    target: torch.Tensor,
    vocab_size: int,
    tp_ctx: ParallelContext,
) -> torch.Tensor:
    tp_group = tp_ctx.get_tp_group()
    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    (vocab_start_index, vocab_end_index) = get_partition_range(
        vocab_size, tp_rank, tp_size
    )
    return VocabParallelCrossEntropyFunction.apply(
        vocab_parallel_logits, target,
        tp_group, vocab_start_index, vocab_end_index,
    )
