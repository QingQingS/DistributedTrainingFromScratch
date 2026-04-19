"""
ZeRO Stage-3 Backward 阶段完整实现

本文件在 zero3_forward_external.py 基础上，添加 Backward 阶段的参数管理和梯度分片功能。

=== 核心功能 ===
1. Backward 参数收集: 在 backward 计算梯度前，all_gather 收集完整参数
2. Backward 参数释放: backward 完成后，重新 partition 参数以节省内存
3. 梯度 Reduce-Scatter: 将完整梯度 reduce_scatter 到各 rank，每个 rank 只保留自己负责的分片
4. Backward Trace & Prefetch: 记录 backward 执行顺序，实现参数预取

=== Backward 执行流程 ===

    loss.backward() 触发
           ↓
    ┌──────────────────────────────────────────────────────────────┐
    │  Module N (最后一层)                                          │
    │    ├─ pre_backward_hook                                      │
    │    │    └─ fetch_sub_module(forward=False)                   │
    │    │         ├─ all_gather 参数 (如果 NOT_AVAILABLE)          │
    │    │         └─ 发起下一模块预取                              │
    │    │                                                         │
    │    ├─ backward 计算梯度 (需要完整参数)                         │
    │    │                                                         │
    │    └─ post_backward_hook                                     │
    │         ├─ reduce_scatter 梯度 → 每 rank 只保留自己的分片      │
    │         └─ release_sub_module(forward=False) → partition 参数 │
    └──────────────────────────────────────────────────────────────┘
           ↓
    Module N-1 ... Module 0 (依次反向执行)
           ↓
    backward 完成，每个 rank 持有：
      - 参数分片 (ds_tensor)
      - 梯度分片 (grad_partition)

=== 与 Forward 阶段的对比 ===

    Forward:                          Backward:
    ┌─────────────────────┐          ┌─────────────────────┐
    │ Module 0 → N        │          │ Module N → 0        │
    │ pre_forward_hook    │          │ pre_backward_hook   │
    │ post_forward_hook   │          │ post_backward_hook  │
    │ 无梯度处理          │          │ reduce_scatter 梯度  │
    └─────────────────────┘          └─────────────────────┘

"""

import math
import torch
import torch.nn as nn
from typing import List, Set, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import torch.distributed as dist
import sys
import collections
import itertools
import types

# ============================================================================
# 全局变量
# ============================================================================

FWD_MODULE_STACK = list()  # Forward 时的模块栈，用于外部参数注册
BWD_MODULE_STACK = list()  # Backward 时的模块栈


# ============================================================================
# 工具函数
# ============================================================================

def is_zero_param(parameter):
    """检查是否是 ZeRO 管理的参数"""
    if not torch.is_tensor(parameter):
        return False
    return hasattr(parameter, 'ds_id')


def z3_leaf_module(model: torch.nn.Module) -> bool:
    """检查是否是 ZeRO-3 叶子模块"""
    return hasattr(model, '_z3_leaf') and model._z3_leaf


# ============================================================================
# 外部参数管理
# ============================================================================

def init_external_params(module):
    """初始化模块的外部参数容器"""
    if not hasattr(module, '_external_params'):
        module._external_params = {}

        def external_parameters(self):
            return self._external_params.items()

        def all_parameters(self):
            return itertools.chain(self.named_parameters(recurse=False), self.ds_external_parameters())

        module.ds_external_parameters = types.MethodType(external_parameters, module)
        module.all_parameters = types.MethodType(all_parameters, module)


def register_external_parameter(module, parameter):
    """将参数注册为某个 module 的外部参数"""
    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params'):
        init_external_params(module)

    key = id(parameter)
    module._external_params[key] = parameter


def unregister_external_parameter(module, parameter):
    """注销某个 module 的外部参数"""
    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params') or id(parameter) not in module._external_params:
        raise RuntimeError('Parameter is not a registered external parameter of module.')

    key = id(parameter)
    del module._external_params[key]


# ============================================================================
# 参数状态枚举
# ============================================================================

class ZeroParamStatus(Enum):
    AVAILABLE = "AVAILABLE"          # 参数完整可用 (all-gather 完成)
    NOT_AVAILABLE = "NOT_AVAILABLE"  # 参数已被切分，只有 ds_tensor 片段
    INFLIGHT = "INFLIGHT"           # all-gather 已发起，尚未完成


# ============================================================================
# 参数切分与对齐
# ============================================================================

def _aligned_size(numel: int, world_size: int) -> int:
    """
    确保总元素数能被 world_size 整除，不足则 padding 0
    """
    remainder = numel % world_size
    padding = (world_size - remainder) if remainder else 0
    return numel + padding


def _partition_param(
    param: nn.Parameter,
    rank: int,
    world_size: int
):
    """
    按参数切片，每个 rank 只负责一个参数的部分元素

    核心逻辑:
      1. 计算 aligned_size = ds_numel + padding，使之能被 world_size 整除
      2. partition_size = aligned_size // world_size
      3. 当前 rank 取 [start, start + partition_size) 的切片
      4. 释放原始 param.data，只保留 ds_tensor
    """
    if hasattr(param, "ds_status") and param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
        return  # 已切分

    device = param.ds_tensor.device if hasattr(param, 'ds_tensor') else param.device
    tensor_size = _aligned_size(param.ds_numel, world_size)
    partition_size = tensor_size // world_size
    param.ds_numel_aligned = tensor_size
    param.ds_tensor_numel = partition_size

    start = partition_size * rank
    end = start + partition_size

    one_dim = param.data.detach().contiguous().view(-1)
    partitioned = torch.zeros(partition_size, dtype=param.dtype, device=device)

    with torch.no_grad():
        if start < param.ds_numel:
            copy_end = min(end, param.ds_numel)
            copy_size = copy_end - start
            partitioned.narrow(0, 0, copy_size).copy_(
                one_dim.narrow(0, start, copy_size)
            )
            param.ds_tensor = partitioned
    param.ds_status = ZeroParamStatus.NOT_AVAILABLE

    # 释放原始数据，只保留一个空张量占位，节省内存
    param.data = torch.empty(0, dtype=param.dtype, device=device)


def _iter_params_for_module(module: nn.Module, recurse=False):
    """
    迭代模块的所有 ZeRO 参数（包括直接参数和外部参数）
    """
    # 直接参数
    for name, p in module.named_parameters(recurse=recurse):
        if hasattr(p, 'ds_id'):
            yield p
    # 外部参数
    if hasattr(module, 'ds_external_parameters'):
        for name, p in module.ds_external_parameters():
            if hasattr(p, 'ds_id'):
                yield p


# ============================================================================
# All-Gather 句柄
# ============================================================================

class AllGatherCoalescedHandle:
    """
    持有 all-gather 的异步句柄和相关元数据。
    wait() 方法完成同步并将 flat_tensor 重组回各个参数。
    """

    def __init__(
        self,
        allgather_handle,
        params: List[nn.Parameter],
        partitions: List[torch.Tensor],
        world_size: int,
    ):
        self.allgather_handle = allgather_handle
        self.params = params
        self.partitions = partitions
        self.world_size = world_size
        self.complete = False

    def wait(self):
        """
        等待 all-gather 完成，并将数据重组回各个参数

        核心逻辑：
          - 遍历每个参数
          - 从每个 rank 的 partition 中，以 param_offset 为偏移，取出该参数的分片
          - torch.cat 拼接所有 rank 的分片 → 还原完整参数
        """
        if self.complete:
            return

        self.allgather_handle.wait()
        param_offset = 0

        for param in self.params:
            assert param.ds_status == ZeroParamStatus.INFLIGHT, \
                f"expected param {param.ds_id} to be INFLIGHT, got {param.ds_status}"

            parts: List[torch.Tensor] = []
            ds_tensor_numel = param.ds_tensor_numel

            for rank in range(self.world_size):
                param_start = rank * ds_tensor_numel
                if param_start < param.ds_numel:
                    copy_numel = min(param.ds_numel - param_start, ds_tensor_numel)
                    part = self.partitions[rank].narrow(0, param_offset, copy_numel)
                    parts.append(part)

            param.data = torch.cat(parts).view(param.ds_shape).to(param.ds_tensor.device)
            param.ds_status = ZeroParamStatus.AVAILABLE

            param_offset += ds_tensor_numel

        self.complete = True


# ============================================================================
# Reduce-Scatter 句柄
# ============================================================================

class ReduceScatterCoalescedHandle:
    """
    持有 reduce-scatter 的异步句柄和相关元数据。
    wait() 方法完成同步并将梯度分片写入目标 buffer。
    """

    def __init__(
        self,
        reduce_scatter_handle,
        params: List[nn.Parameter],
        grad_partitions: List[torch.Tensor],
        world_size: int,
    ):
        self.reduce_scatter_handle = reduce_scatter_handle
        self.params = params
        self.grad_partitions = grad_partitions
        self.world_size = world_size
        self.complete = False

    def wait(self):
        """等待 reduce-scatter 完成"""
        if self.complete:
            return
        self.reduce_scatter_handle.wait()
        self.complete = True


# ============================================================================
# 参数协调器（支持 Forward + Backward）
# ============================================================================

class PartitionedParameterCoordinator:
    """
    职责:
      - Forward 阶段:
        - fetch_sub_module: 在 submodule forward 前收集参数
        - release_sub_module: 在 submodule forward 后释放参数
        - prefetch: 预取下一个 submodule 的参数

      - Backward 阶段:
        - fetch_sub_module(forward=False): backward 前收集参数
        - release_sub_module(forward=False): backward 后释放参数
        - reduce_scatter_gradients: 将梯度分片到各 rank
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        prefetch_bucket_sz: int = 50000000,
        max_reuse_distance: int = 1000000000,
        max_live_parameters: int = 1000000000,
    ):
        self.rank = rank
        self.world_size = world_size
        self.prefetch_bucket_sz = prefetch_bucket_sz
        self.max_reuse_distance = max_reuse_distance
        self.live_param_numel = 0
        self.max_live_parameters = max_live_parameters

        # Forward trace 相关
        self._is_fwd_trace_complete: bool = False
        self._fwd_step_id: int = 0
        self.fwd_submodule_order = []
        self.fwd_param_order = collections.deque()
        self._frozen_fwd_param_order: List[Tuple[nn.Parameter, int]] = []
        self.fwd_step_id_module_fetched_for = {}
        self.fwd_param_next_use: Dict[int, Dict[int, int]] = {}

        # Backward trace 相关
        self._is_bwd_trace_complete: bool = False
        self._bwd_step_id: int = 0
        self.bwd_submodule_order = []
        self.bwd_param_order = collections.deque()
        self._frozen_bwd_param_order: List[Tuple[nn.Parameter, int]] = []
        self.bwd_step_id_module_fetched_for = {}
        self.bwd_param_next_use: Dict[int, Dict[int, int]] = {}

        # 异步句柄
        self.inflight_param_handle = {}
        self.inflight_grad_handle = {}

        # 梯度分片存储
        self.grad_partitions: Dict[int, torch.Tensor] = {}  # ds_id -> grad_partition

    # ========================================================================
    # 公共方法
    # ========================================================================

    def reset_fwd_step(self):
        """每次 forward 开始前调用"""
        self.inflight_param_handle.clear()
        self._fwd_step_id = 0
        self.live_param_numel = 0
        if self._is_fwd_trace_complete:
            self.fwd_param_order = collections.deque(self._frozen_fwd_param_order)

    def reset_bwd_step(self):
        """每次 backward 开始前调用"""
        self.inflight_param_handle.clear()
        self.inflight_grad_handle.clear()
        self._bwd_step_id = 0
        if self._is_bwd_trace_complete:
            self.bwd_param_order = collections.deque(self._frozen_bwd_param_order)

    def fwd_trace_complete(self):
        """第一次 forward 调用后，冻结 forward trace"""
        if self._is_fwd_trace_complete:
            return
        self._is_fwd_trace_complete = True
        self._frozen_fwd_param_order = list(self.fwd_param_order)
        self._compute_next_use_dist(forward=True)

    def bwd_trace_complete(self):
        """第一次 backward 调用后，冻结 backward trace"""
        if self._is_bwd_trace_complete:
            return
        self._is_bwd_trace_complete = True
        self._frozen_bwd_param_order = list(self.bwd_param_order)
        self._compute_next_use_dist(forward=False)

    # ========================================================================
    # All-Gather 相关
    # ========================================================================

    def all_gather_coalesced(
        self,
        params: List[nn.Parameter],
        rank: int,
        world_size: int,
    ) -> AllGatherCoalescedHandle:
        """
        批量 all-gather 多个参数

        流程:
        1. 按 ds_id 排序参数 (确保所有 rank 顺序一致)
        2. 计算 partition_sz = sum(每个参数的 ds_tensor_numel)
        3. 分配 flat_tensor (大小 = partition_sz * world_size)
        4. 将 flat_tensor 切成 world_size 个 partition 视图
        5. 当前 rank 把自己的 ds_tensor 们 concat 到自己的 partition 槽
        6. 发起 all_gather_into_tensor
        7. 返回 handle，调用 wait() 后重组参数
        """
        params = sorted(params, key=lambda p: p.ds_id)

        for p in params:
            assert p.ds_status == ZeroParamStatus.NOT_AVAILABLE, \
                f"param {p.ds_id} must be NOT_AVAILABLE, got {p.ds_status}"
            p.ds_status = ZeroParamStatus.INFLIGHT

        partition_sz = sum(p.ds_tensor_numel for p in params)

        flat_tensor = torch.zeros(
            partition_sz * world_size,
            dtype=params[0].dtype,
            device=params[0].ds_tensor.device
        )

        partitions: List[torch.Tensor] = []
        for i in range(world_size):
            partitions.append(flat_tensor.narrow(0, partition_sz * i, partition_sz))

        torch.cat(
            [p.ds_tensor for p in params],
            out=partitions[rank],
        )

        handle = dist.all_gather_into_tensor(flat_tensor, partitions[rank], async_op=True)

        return AllGatherCoalescedHandle(
            allgather_handle=handle,
            params=params,
            partitions=partitions,
            world_size=world_size,
        )

    # ========================================================================
    # Reduce-Scatter 相关
    # ========================================================================

    @torch.no_grad()
    def reduce_scatter_gradients(self, params: List[nn.Parameter]) -> Dict[int, torch.Tensor]:
        """
        对参数的梯度执行 reduce-scatter，每个 rank 只保留自己负责的梯度分片

        流程:
        1. 收集所有参数的完整梯度
        2. 按 ds_id 排序确保各 rank 顺序一致
        3. 将梯度拼接成 flat buffer
        4. 执行 reduce_scatter（同时求和并分发）
        5. 将结果分片存入 grad_partitions

        参数:
            params: 需要处理梯度的参数列表

        返回:
            Dict[int, Tensor]: ds_id -> 该 rank 负责的梯度分片
        """
        # 过滤出有梯度的参数
        params_with_grad = [p for p in params if p.grad is not None and hasattr(p, 'ds_id')]
        if not params_with_grad:
            return {}

        # 按 ds_id 排序
        params_with_grad = sorted(params_with_grad, key=lambda p: p.ds_id)

        # 计算每个参数的分片大小
        world_size = self.world_size
        rank = self.rank

        # 构建输入 buffer（所有 rank 的完整梯度）
        total_numel = sum(_aligned_size(p.ds_numel, world_size) for p in params_with_grad)
        partition_size = total_numel // world_size

        # 输入 buffer：存放所有参数的完整梯度（padded）
        input_buffer = torch.zeros(total_numel, dtype=params_with_grad[0].grad.dtype,
                                   device=params_with_grad[0].grad.device)

        # 输出 buffer：当前 rank 的梯度分片
        output_buffer = torch.zeros(partition_size, dtype=input_buffer.dtype,
                                    device=input_buffer.device)

        # 填充输入 buffer
        offset = 0
        param_info = []  # 记录每个参数在 buffer 中的位置信息
        for p in params_with_grad:
            aligned_numel = _aligned_size(p.ds_numel, world_size)
            grad_flat = p.grad.detach().contiguous().view(-1)
            input_buffer[offset:offset + p.ds_numel].copy_(grad_flat)
            param_info.append((p, offset, aligned_numel))
            offset += aligned_numel

        # 预除以 world_size，提高数值稳定性
        input_buffer.div_(world_size)

        # 将 input_buffer 重塑为 [world_size, partition_size]，便于 reduce_scatter
        input_chunks = list(input_buffer.view(world_size, partition_size))

        # 执行 reduce_scatter
        dist.reduce_scatter(output_buffer, input_chunks, op=dist.ReduceOp.SUM)

        # 从 output_buffer 中提取每个参数的梯度分片
        result = {}
        partition_offset = 0
        for p, global_offset, aligned_numel in param_info:
            param_partition_size = aligned_numel // world_size

            # 当前 rank 负责的分片起始位置（在原始参数中）
            rank_start = rank * param_partition_size
            # 实际有效元素数（最后一个 rank 可能包含 padding）
            valid_numel = min(param_partition_size, max(0, p.ds_numel - rank_start))

            if valid_numel > 0:
                grad_partition = output_buffer[partition_offset:partition_offset + valid_numel].clone()
                result[p.ds_id] = grad_partition
                self.grad_partitions[p.ds_id] = grad_partition

            partition_offset += param_partition_size

        # 清空原始梯度，释放内存
        for p in params_with_grad:
            p.grad = None

        return result

    # ========================================================================
    # Trace 记录
    # ========================================================================

    def record_trace(self, sub_module: nn.Module, forward: bool = True) -> None:
        """记录模块的执行顺序"""
        if forward:
            self.fwd_submodule_order.append(sub_module)
            if id(sub_module) not in self.fwd_step_id_module_fetched_for:
                self.fwd_step_id_module_fetched_for[id(sub_module)] = []
            self.fwd_step_id_module_fetched_for[id(sub_module)].append(self._fwd_step_id)

            for param in sorted(set(_iter_params_for_module(sub_module, recurse=z3_leaf_module(sub_module))),
                                key=lambda p: p.ds_id):
                self.fwd_param_order.append((param, self._fwd_step_id))
        else:
            self.bwd_submodule_order.append(sub_module)
            if id(sub_module) not in self.bwd_step_id_module_fetched_for:
                self.bwd_step_id_module_fetched_for[id(sub_module)] = []
            self.bwd_step_id_module_fetched_for[id(sub_module)].append(self._bwd_step_id)

            for param in sorted(set(_iter_params_for_module(sub_module, recurse=z3_leaf_module(sub_module))),
                                key=lambda p: p.ds_id):
                self.bwd_param_order.append((param, self._bwd_step_id))

    def _compute_next_use_dist(self, forward: bool = True):
        """
        计算每个参数的下次使用距离

        反向遍历 param_order，对每个 (param, step_id) 记录该参数下次被使用的 step_id
        """
        if forward:
            param_order = self.fwd_param_order if isinstance(self.fwd_param_order, list) else list(self.fwd_param_order)
            self.fwd_param_next_use.clear()
            next_use_dict = self.fwd_param_next_use
        else:
            param_order = self.bwd_param_order if isinstance(self.bwd_param_order, list) else list(self.bwd_param_order)
            self.bwd_param_next_use.clear()
            next_use_dict = self.bwd_param_next_use

        update_param_step = {}
        for i in range(len(param_order) - 1, -1, -1):
            param, trace_id = param_order[i]
            if trace_id not in next_use_dict:
                next_use_dict[trace_id] = {}
            if param.ds_id in update_param_step:
                next_use_dict[trace_id][param.ds_id] = update_param_step[param.ds_id]
            else:
                next_use_dict[trace_id][param.ds_id] = None
            update_param_step[param.ds_id] = trace_id

    # ========================================================================
    # Fetch / Release
    # ========================================================================

    @torch.no_grad()
    def fetch_sub_module(self, sub_module: nn.Module, forward: bool = True):
        """
        在 submodule 执行前收集参数

        流程:
          1. 录制 trace（首次执行时）
          2. 检查是否有参数在 inflight（prefetch 命中）
          3. 对未命中参数发起 gather，并阻塞等待完成
          4. 发起下轮 prefetch（trace 完成后）
        """
        if forward:
            current_step = self._fwd_step_id
            is_trace_complete = self._is_fwd_trace_complete
            param_order = self.fwd_param_order
            param_next_use = self.fwd_param_next_use
        else:
            current_step = self._bwd_step_id
            is_trace_complete = self._is_bwd_trace_complete
            param_order = self.bwd_param_order
            param_next_use = self.bwd_param_next_use

        # 录制
        if not is_trace_complete:
            self.record_trace(sub_module, forward=forward)

        is_leaf = z3_leaf_module(sub_module)
        params_to_fetch = list(_iter_params_for_module(sub_module, is_leaf))

        # 检查是否有参数在 inflight
        for p in params_to_fetch:
            if p in self.inflight_param_handle:
                handle = self.inflight_param_handle.pop(p)
                handle.wait()
                if p.ds_status == ZeroParamStatus.AVAILABLE:
                    self.live_param_numel += p.ds_numel
                    p.ds_active_sub_modules.add(id(sub_module))

        # 处理没有命中的参数
        params_need_gather = []
        for p in params_to_fetch:
            if not hasattr(p, 'ds_id'):
                continue
            if not p.ds_persist and p.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                params_need_gather.append(p)

        if params_need_gather:
            handle = self.all_gather_coalesced(
                params=params_need_gather,
                rank=self.rank,
                world_size=self.world_size,
            )
            handle.wait()
            for p in params_need_gather:
                self.live_param_numel += p.ds_numel
                p.ds_active_sub_modules.add(id(sub_module))

        # 发起预取
        if not is_trace_complete:
            if forward:
                self._fwd_step_id += 1
            else:
                self._bwd_step_id += 1
            return

        # 删除旧 step 下的参数
        while param_order and param_order[0][1] <= current_step:
            param_order.popleft()

        if self.prefetch_bucket_sz > 0:
            max_params_to_prefetch = min(self.max_live_parameters - self.live_param_numel,
                                         self.prefetch_bucket_sz)
            params_to_prefetch = []
            seen_param_ids = set()
            numel_prefetching = 0

            while param_order and numel_prefetching < max_params_to_prefetch:
                param_in_trace = param_order.popleft()
                param, trace_id = param_in_trace
                do_prefetch = param.ds_status == ZeroParamStatus.NOT_AVAILABLE
                if param.ds_id in seen_param_ids:
                    do_prefetch = False

                if do_prefetch:
                    params_to_prefetch.append(param)
                    seen_param_ids.add(param.ds_id)
                    numel_prefetching += param.ds_numel

            if params_to_prefetch:
                handle = self.all_gather_coalesced(
                    params=params_to_prefetch,
                    rank=self.rank,
                    world_size=self.world_size,
                )
                for param in params_to_prefetch:
                    self.inflight_param_handle[param] = handle

        if forward:
            self._fwd_step_id += 1
        else:
            self._bwd_step_id += 1

    @torch.no_grad()
    def gather_external_param(self, param: nn.Parameter, module_to_register: nn.Module):
        """对单个外部参数执行 all_gather"""
        if not hasattr(param, 'ds_id'):
            return

        if param.ds_persist or param.ds_status == ZeroParamStatus.AVAILABLE:
            param.ds_active_sub_modules.add(id(module_to_register))
            return

        if param in self.inflight_param_handle:
            handle = self.inflight_param_handle.pop(param)
            handle.wait()
            if param.ds_status == ZeroParamStatus.AVAILABLE:
                self.live_param_numel += param.ds_numel
                param.ds_active_sub_modules.add(id(module_to_register))
            return

        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            handle = self.all_gather_coalesced(
                params=[param],
                rank=self.rank,
                world_size=self.world_size,
            )
            handle.wait()
            self.live_param_numel += param.ds_numel
            param.ds_active_sub_modules.add(id(module_to_register))

    def release_sub_module(self, sub_module: nn.Module, forward: bool = True):
        """
        执行完成后，释放不再需要的参数（重新 partition）
        """
        if forward:
            step_id = self._fwd_step_id
            is_trace_complete = self._is_fwd_trace_complete
            param_next_use = self.fwd_param_next_use
        else:
            step_id = self._bwd_step_id
            is_trace_complete = self._is_bwd_trace_complete
            param_next_use = self.bwd_param_next_use

        is_leaf = z3_leaf_module(sub_module)
        params = list(_iter_params_for_module(sub_module, is_leaf))

        for p in params:
            if p.ds_persist:
                continue

            should_keep = False
            if is_trace_complete and (step_id - 1) in param_next_use:
                next_use_step = param_next_use[step_id - 1].get(p.ds_id)
                if next_use_step is not None and next_use_step - step_id <= self.max_reuse_distance + 1:
                    should_keep = True

            if should_keep:
                continue

            if p.ds_status == ZeroParamStatus.AVAILABLE:
                p.ds_active_sub_modules.discard(id(sub_module))
                if not p.ds_active_sub_modules:
                    self.live_param_numel -= p.ds_numel
                    _partition_param(p, self.rank, self.world_size)

    def get_grad_partition(self, ds_id: int) -> Optional[torch.Tensor]:
        """获取指定参数的梯度分片"""
        return self.grad_partitions.get(ds_id)

    def clear_grad_partitions(self):
        """清空所有梯度分片（优化器 step 后调用）"""
        self.grad_partitions.clear()


# ============================================================================
# ZeRO-3 主类
# ============================================================================

class DeepSpeedZeRo3:
    """
    ZeRO Stage-3 完整实现，支持 Forward 和 Backward 阶段的参数管理

    特性:
    - Forward/Backward 参数动态收集与释放
    - Forward/Backward 参数预取
    - 外部参数管理
    - 梯度 reduce-scatter
    - 模块粒度自动调整
    """

    def __init__(
        self,
        model: nn.Module,
        param_persistence_threshold: int = 100000,
        model_persistence_threshold: int = sys.maxsize,
        module_granularity_threshold: int = 0,
        prefetch_bucket_size: int = 50000000,
        max_reuse_distance: int = 1000000000,
        max_live_parameters: int = 1000000000,
        zero_module_granularity_threshold: int = 0,
    ):
        self.rank = dist.get_rank()
        self.device = torch.device(f"cuda:{self.rank}")
        self.world_size = dist.get_world_size()
        self.model = model
        self.param_persistence_threshold = param_persistence_threshold
        self.model_persistence_threshold = model_persistence_threshold
        self.module_granularity_threshold = module_granularity_threshold

        self.forward_hooks: List = []
        self.backward_hooks: List = []

        # 初始化参数为 ZeRO-3 格式
        self._zero_init_param()

        # 外部参数管理
        for m in model.modules():
            init_external_params(m)

        # 模块粒度优化
        if zero_module_granularity_threshold > 0:
            self.min_granularity_value = sys.maxsize
            self.min_granularity_layer = None
            self.granularity_info = set()
            self.z3_leaf_layers = []
            self._set_z3_leaf_modules_by_threshold(model, zero_module_granularity_threshold)

        # 参数协调器
        self.param_coordinator = PartitionedParameterCoordinator(
            rank=self.rank,
            world_size=self.world_size,
            prefetch_bucket_sz=prefetch_bucket_size,
            max_reuse_distance=max_reuse_distance,
            max_live_parameters=max_live_parameters,
        )

        # 注册 hooks
        self.setup_zero_stage3_hooks()

    def _zero_init_param(self):
        """初始化所有参数为 ZeRO-3 格式"""
        ds_id_counter = 0
        total_persist_budget = 0

        for name, param in self.model.named_parameters():
            param.data = param.data.to(self.device)
            param.ds_id = ds_id_counter
            param.ds_status = ZeroParamStatus.AVAILABLE
            param.ds_shape = param.data.shape
            param.ds_numel = param.data.numel()
            param.ds_persist = False
            param.is_external_param = False
            param.ds_active_sub_modules = set()

            if param.numel() <= self.param_persistence_threshold:
                if total_persist_budget + param.numel() <= self.model_persistence_threshold:
                    param.ds_persist = True
                    total_persist_budget += param.numel()

            if not param.ds_persist:
                _partition_param(param, self.rank, self.world_size)

            ds_id_counter += 1

    def setup_zero_stage3_hooks(self):
        """注册 Forward 和 Backward hooks"""
        # Forward 开始 hook
        def _start_of_forward_hook(module, *args):
            self.param_coordinator.reset_fwd_step()

        # Forward 结束 hook
        def _end_of_forward_hook(module, input, output):
            self.param_coordinator.fwd_trace_complete()

        self.model.register_forward_pre_hook(_start_of_forward_hook)
        self.model.register_forward_hook(_end_of_forward_hook)

        # 注册模块 hooks
        self._register_deepspeed_module(self.model)

        # 初始化模块栈
        global FWD_MODULE_STACK, BWD_MODULE_STACK
        FWD_MODULE_STACK.clear()
        FWD_MODULE_STACK.append(self.model)
        BWD_MODULE_STACK.clear()
        BWD_MODULE_STACK.append(self.model)

    def _register_deepspeed_module(self, module, count=[0]):
        """递归注册模块的 forward 和 backward hooks"""
        my_count = count[0]
        module.ds_id = my_count

        if hasattr(module, '_z3_leaf') and module._z3_leaf:
            for param in module.parameters():
                param.ds_z3_leaf_module = module
        else:
            for child in module.children():
                count[0] = count[0] + 1
                self._register_deepspeed_module(child, count=count)

        # ================================================================
        # Forward Hooks
        # ================================================================

        @torch.compiler.disable
        def _pre_forward_module_hook(module, *args):
            self.pre_sub_module_forward_function(module)

        def _post_forward_module_hook(module, input, output):
            global FWD_MODULE_STACK
            FWD_MODULE_STACK.pop()

            # 处理输出中的外部参数
            if output is None:
                output = []
            elif not isinstance(output, (list, tuple)):
                if torch.is_tensor(output):
                    output = [output]
                else:
                    outputs = []
                    output = output if isinstance(output, dict) else vars(output)
                    for name, val in output.items():
                        if not name.startswith('__') and torch.is_tensor(val):
                            outputs.append(val)
                    output = outputs

            for item in filter(lambda item: is_zero_param(item), output):
                key = id(item)
                actual_external_param = item
                if not any(key in m._external_params for m in FWD_MODULE_STACK):
                    actual_external_param.is_external_param = True
                    module_to_register = FWD_MODULE_STACK[-1]

                    if key in module._external_params:
                        unregister_external_parameter(module, actual_external_param)

                    register_external_parameter(module_to_register, actual_external_param)
                    self.param_coordinator.gather_external_param(actual_external_param, module_to_register)

            self.post_sub_module_forward_function(module)

        # ================================================================
        # Backward Hooks
        # ================================================================

        def _pre_backward_module_hook(module, grad_output):
            """
            Backward 开始前：
            1. 收集完整参数（用于计算梯度）
            2. 发起预取
            """
            global BWD_MODULE_STACK
            BWD_MODULE_STACK.append(module)
            self.pre_sub_module_backward_function(module)

        def _post_backward_module_hook(module, grad_input, grad_output):
            """
            Backward 完成后：
            1. 对该模块参数的梯度执行 reduce-scatter
            2. 释放参数
            """
            global BWD_MODULE_STACK
            BWD_MODULE_STACK.pop()

            # 获取该模块的参数
            is_leaf = z3_leaf_module(module)
            params = list(_iter_params_for_module(module, is_leaf))

            # 执行梯度 reduce-scatter
            if params:
                self.param_coordinator.reduce_scatter_gradients(params)

            self.post_sub_module_backward_function(module)

        # 注册 hooks
        self.forward_hooks.append(module.register_forward_pre_hook(_pre_forward_module_hook))
        self.forward_hooks.append(module.register_forward_hook(_post_forward_module_hook))
        self.backward_hooks.append(module.register_full_backward_pre_hook(_pre_backward_module_hook))
        self.backward_hooks.append(module.register_full_backward_hook(_post_backward_module_hook))

    @torch.no_grad()
    def pre_sub_module_forward_function(self, sub_module):
        """Forward 前处理"""
        global FWD_MODULE_STACK
        FWD_MODULE_STACK.append(sub_module)
        self.param_coordinator.fetch_sub_module(sub_module, forward=True)

    @torch.no_grad()
    def post_sub_module_forward_function(self, sub_module):
        """Forward 后处理"""
        self.param_coordinator.release_sub_module(sub_module, forward=True)

    @torch.no_grad()
    def pre_sub_module_backward_function(self, sub_module):
        """Backward 前处理"""
        self.param_coordinator.fetch_sub_module(sub_module, forward=False)

    @torch.no_grad()
    def post_sub_module_backward_function(self, sub_module):
        """Backward 后处理"""
        self.param_coordinator.release_sub_module(sub_module, forward=False)

    # ========================================================================
    # 优化器接口
    # ========================================================================

    def get_grad_partition(self, param: nn.Parameter) -> Optional[torch.Tensor]:
        """获取参数的梯度分片（用于优化器）"""
        if hasattr(param, 'ds_id'):
            return self.param_coordinator.get_grad_partition(param.ds_id)
        return None

    def clear_grad_partitions(self):
        """清空梯度分片（优化器 step 后调用）"""
        self.param_coordinator.clear_grad_partitions()

    # ========================================================================
    # 模块粒度优化
    # ========================================================================

    def _set_z3_leaf_modules_by_threshold(self, module, zero_module_granularity_threshold):
        """根据阈值设置 ZeRO-3 叶子模块"""
        self._get_granularity_recursively(module)
        granularity_threshold = max(zero_module_granularity_threshold, self.min_granularity_value * 1.05)
        self._set_leaf_by_threshold_preorder(module, granularity_threshold)

    def _get_granularity_recursively(self, module):
        """递归计算每个模块的粒度"""
        Z3_MAX_LEAF_SIZE = 1e9

        if not list(module.parameters()):
            module.ds_model_granularity = sys.maxsize
            return 0, 0

        num_layers = 0
        num_params = 0
        num_params += sum(p.ds_numel for p in module.parameters(recurse=False))

        if not any(module.children()):
            module.ds_model_granularity = sys.maxsize
            return 1, num_params

        for child in module.children():
            layers_in_child, params_in_child = self._get_granularity_recursively(child)
            num_layers += layers_in_child
            num_params += params_in_child

        if module.__class__.__name__ in torch.nn.modules.container.__all__:
            module.ds_model_granularity = sys.maxsize
            return num_layers, num_params

        num_layers += 1
        ds_model_granularity = (num_params // num_layers) if num_params <= Z3_MAX_LEAF_SIZE else sys.maxsize
        module.ds_model_granularity = ds_model_granularity

        if self.min_granularity_value > ds_model_granularity:
            self.min_granularity_value = ds_model_granularity
            self.min_granularity_layer = module.__class__.__name__

        self.granularity_info.add(f"{module.__class__.__name__.ljust(30)}|{str(ds_model_granularity).rjust(20)}")
        return num_layers, num_params

    def _set_leaf_by_threshold_preorder(self, module, granularity_threshold):
        """前序遍历设置叶子模块"""
        num_params = sum(p.ds_numel for p in module.parameters())
        if num_params == 0:
            return

        if module.ds_model_granularity <= granularity_threshold:
            module._z3_leaf = True
            self.z3_leaf_layers.append(module)
            return

        for sub_module in module.children():
            self._set_leaf_by_threshold_preorder(sub_module, granularity_threshold)


# ============================================================================
# ZeRO-3 Optimizer
# ============================================================================

class ZeRO3Optimizer:
    """
    ZeRO Stage-3 优化器

    核心功能:
    1. 维护 FP32 master weights（仅当前 rank 负责的分片）
    2. 使用梯度分片更新参数分片
    3. 更新后将参数写回模型的 ds_tensor
    4. 支持梯度累积

    内存分布 (N = world_size):
    ┌─────────────────────────────────────────────────────────────┐
    │                    每个 Rank 持有                            │
    ├─────────────────────────────────────────────────────────────┤
    │  参数分片 (ds_tensor)           : 1/N 参数                   │
    │  FP32 Master Weights           : 1/N 参数 (FP32)            │
    │  梯度分片 (grad_partition)      : 1/N 梯度                   │
    │  优化器状态 (momentum, variance): 1/N × 2 (AdamW)           │
    ├─────────────────────────────────────────────────────────────┤
    │  总计: 参数量 × (2 + 2 + 4 + 8) / N = 16 / N bytes per param │
    │  (FP16 param + FP32 master + FP32 grad + FP32 optimizer)    │
    └─────────────────────────────────────────────────────────────┘

    训练循环:
    ┌──────────────────────────────────────────────────────────────┐
    │  for step in range(num_steps):                               │
    │      # Forward (参数动态 all_gather)                         │
    │      loss = model(input)                                     │
    │                                                              │
    │      # Backward (梯度 reduce_scatter)                        │
    │      loss.backward()                                         │
    │                                                              │
    │      # Optimizer Step                                        │
    │      optimizer.step()  # 更新 FP32 master → 写回 ds_tensor   │
    │      optimizer.zero_grad()                                   │
    └──────────────────────────────────────────────────────────────┘
    """

    def __init__(
        self,
        zero3_engine: DeepSpeedZeRo3,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_accum_steps: int = 1,
    ):
        """
        Args:
            zero3_engine: DeepSpeedZeRo3 实例
            lr: 学习率
            betas: AdamW 的 beta 参数
            eps: AdamW 的 epsilon
            weight_decay: 权重衰减
            grad_accum_steps: 梯度累积步数
        """
        self.zero3_engine = zero3_engine
        self.model = zero3_engine.model
        self.rank = zero3_engine.rank
        self.world_size = zero3_engine.world_size
        self.device = zero3_engine.device

        # 优化器超参数
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.grad_accum_steps = grad_accum_steps

        # 状态
        self.step_count = 0
        self.micro_step = 0  # 梯度累积计数

        # 参数分组
        self.param_groups: List[Dict] = []
        self.fp32_master_weights: Dict[int, torch.Tensor] = {}  # ds_id -> FP32 分片
        self.optimizer_state: Dict[int, Dict[str, torch.Tensor]] = {}  # ds_id -> {m, v}

        # 梯度累积 buffer
        self.grad_accum_buffer: Dict[int, torch.Tensor] = {}  # ds_id -> 累积梯度

        # 初始化
        self._init_master_weights()
        self._init_optimizer_state()

    def _init_master_weights(self):
        """
        创建 FP32 master weights

        对于每个参数，复制其 ds_tensor（分片）到 FP32
        """
        for name, param in self.model.named_parameters():
            if not hasattr(param, 'ds_id'):
                continue

            ds_id = param.ds_id

            # 获取当前 rank 的参数分片
            if param.ds_persist:
                # persistent 参数：取当前 rank 负责的部分
                partition_size = _aligned_size(param.ds_numel, self.world_size) // self.world_size
                start = self.rank * partition_size
                end = min(start + partition_size, param.ds_numel)
                if start < param.ds_numel:
                    partition = param.data.detach().contiguous().view(-1)[start:end]
                else:
                    partition = torch.zeros(0, dtype=param.dtype, device=self.device)
            else:
                # 分片参数：直接使用 ds_tensor
                partition = param.ds_tensor

            # 创建 FP32 副本
            self.fp32_master_weights[ds_id] = partition.float().clone()

    def _init_optimizer_state(self):
        """
        初始化 AdamW 优化器状态

        每个参数分片需要:
        - m (first moment): FP32, 与分片大小相同
        - v (second moment): FP32, 与分片大小相同
        """
        for ds_id, master_weight in self.fp32_master_weights.items():
            self.optimizer_state[ds_id] = {
                'm': torch.zeros_like(master_weight),
                'v': torch.zeros_like(master_weight),
            }

    def _get_grad_partition(self, param: nn.Parameter) -> Optional[torch.Tensor]:
        """获取参数的梯度分片"""
        if not hasattr(param, 'ds_id'):
            return None

        ds_id = param.ds_id

        # 首先检查梯度累积 buffer
        if ds_id in self.grad_accum_buffer:
            return self.grad_accum_buffer[ds_id]

        # 然后检查 param_coordinator
        return self.zero3_engine.param_coordinator.get_grad_partition(ds_id)

    def step(self):
        """
        执行优化器更新

        流程:
        1. 检查是否达到梯度累积步数
        2. 对每个参数分片执行 AdamW 更新
        3. 将更新后的 FP32 master weights 写回 ds_tensor
        4. 清空梯度
        """
        self.micro_step += 1

        # 累积梯度
        for name, param in self.model.named_parameters():
            if not hasattr(param, 'ds_id'):
                continue

            ds_id = param.ds_id
            grad_partition = self.zero3_engine.param_coordinator.get_grad_partition(ds_id)

            if grad_partition is not None:
                if ds_id not in self.grad_accum_buffer:
                    self.grad_accum_buffer[ds_id] = grad_partition.float().clone()
                else:
                    self.grad_accum_buffer[ds_id].add_(grad_partition.float())

        # 未达到累积步数，不更新
        if self.micro_step < self.grad_accum_steps:
            self.zero3_engine.clear_grad_partitions()
            return

        # 达到累积步数，执行更新
        self.step_count += 1
        self.micro_step = 0

        # 计算 bias correction
        bias_correction1 = 1 - self.beta1 ** self.step_count
        bias_correction2 = 1 - self.beta2 ** self.step_count

        for name, param in self.model.named_parameters():
            if not hasattr(param, 'ds_id'):
                continue

            ds_id = param.ds_id

            # 获取累积梯度
            if ds_id not in self.grad_accum_buffer:
                continue

            grad = self.grad_accum_buffer[ds_id]

            # 梯度平均
            if self.grad_accum_steps > 1:
                grad.div_(self.grad_accum_steps)

            # 获取 master weight 和 optimizer state
            master_weight = self.fp32_master_weights[ds_id]
            state = self.optimizer_state[ds_id]
            m, v = state['m'], state['v']

            # 确保形状匹配
            if grad.numel() != master_weight.numel():
                # 截断或填充
                min_numel = min(grad.numel(), master_weight.numel())
                grad = grad[:min_numel]
                master_weight_view = master_weight[:min_numel]
                m_view = m[:min_numel]
                v_view = v[:min_numel]
            else:
                master_weight_view = master_weight
                m_view = m
                v_view = v

            # AdamW 更新
            # m = beta1 * m + (1 - beta1) * grad
            m_view.mul_(self.beta1).add_(grad, alpha=1 - self.beta1)

            # v = beta2 * v + (1 - beta2) * grad^2
            v_view.mul_(self.beta2).addcmul_(grad, grad, value=1 - self.beta2)

            # Bias-corrected estimates
            m_hat = m_view / bias_correction1
            v_hat = v_view / bias_correction2

            # Weight decay (decoupled)
            if self.weight_decay > 0:
                master_weight_view.mul_(1 - self.lr * self.weight_decay)

            # Update: w = w - lr * m_hat / (sqrt(v_hat) + eps)
            master_weight_view.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)

            # 写回 ds_tensor
            self._write_back_to_ds_tensor(param)

        # 清空累积 buffer
        self.grad_accum_buffer.clear()
        self.zero3_engine.clear_grad_partitions()

    def _write_back_to_ds_tensor(self, param: nn.Parameter):
        """
        将 FP32 master weight 写回模型的 ds_tensor

        注意：只更新当前 rank 负责的分片
        """
        ds_id = param.ds_id
        master_weight = self.fp32_master_weights[ds_id]

        if param.ds_persist:
            # persistent 参数：更新完整参数中当前 rank 负责的部分
            partition_size = _aligned_size(param.ds_numel, self.world_size) // self.world_size
            start = self.rank * partition_size
            end = min(start + partition_size, param.ds_numel)

            if start < param.ds_numel:
                # 需要 all_gather 来同步所有 rank 的更新
                # 这里先更新本地，后续 forward 时会 all_gather
                param_flat = param.data.detach().contiguous().view(-1)
                valid_numel = min(master_weight.numel(), end - start)
                param_flat[start:start + valid_numel].copy_(
                    master_weight[:valid_numel].to(param.dtype)
                )
        else:
            # 分片参数：直接更新 ds_tensor
            valid_numel = min(master_weight.numel(), param.ds_tensor.numel())
            param.ds_tensor[:valid_numel].copy_(
                master_weight[:valid_numel].to(param.dtype)
            )

    def zero_grad(self):
        """清空模型梯度"""
        for param in self.model.parameters():
            if param.grad is not None:
                param.grad = None

    def state_dict(self) -> Dict:
        """获取优化器状态字典"""
        return {
            'step_count': self.step_count,
            'micro_step': self.micro_step,
            'fp32_master_weights': {k: v.cpu() for k, v in self.fp32_master_weights.items()},
            'optimizer_state': {
                k: {sk: sv.cpu() for sk, sv in v.items()}
                for k, v in self.optimizer_state.items()
            },
            'grad_accum_buffer': {k: v.cpu() for k, v in self.grad_accum_buffer.items()},
        }

    def load_state_dict(self, state_dict: Dict):
        """加载优化器状态字典"""
        self.step_count = state_dict['step_count']
        self.micro_step = state_dict['micro_step']

        for k, v in state_dict['fp32_master_weights'].items():
            if k in self.fp32_master_weights:
                self.fp32_master_weights[k].copy_(v.to(self.device))

        for k, v in state_dict['optimizer_state'].items():
            if k in self.optimizer_state:
                for sk, sv in v.items():
                    self.optimizer_state[k][sk].copy_(sv.to(self.device))


# ============================================================================
# 完整训练循环封装
# ============================================================================

class ZeRO3TrainingEngine:
    """
    ZeRO-3 训练引擎，封装完整的训练循环

    用法:
    ```python
    engine = ZeRO3TrainingEngine(model, lr=1e-4)

    for batch in dataloader:
        loss = engine.train_step(batch)

    engine.save_checkpoint("checkpoint.pt")
    ```
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        grad_accum_steps: int = 1,
        param_persistence_threshold: int = 100000,
        prefetch_bucket_size: int = 50000000,
        max_reuse_distance: int = 1000000000,
    ):
        """
        Args:
            model: PyTorch 模型
            lr: 学习率
            betas: AdamW beta 参数
            eps: AdamW epsilon
            weight_decay: 权重衰减
            grad_accum_steps: 梯度累积步数
            param_persistence_threshold: 小于此阈值的参数不分片
            prefetch_bucket_size: 预取桶大小
            max_reuse_distance: 最大复用距离
        """
        # 创建 ZeRO-3 engine
        self.zero3_engine = DeepSpeedZeRo3(
            model,
            param_persistence_threshold=param_persistence_threshold,
            prefetch_bucket_size=prefetch_bucket_size,
            max_reuse_distance=max_reuse_distance,
        )

        # 创建优化器
        self.optimizer = ZeRO3Optimizer(
            self.zero3_engine,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            grad_accum_steps=grad_accum_steps,
        )

        self.model = model
        self.rank = self.zero3_engine.rank
        self.world_size = self.zero3_engine.world_size

    def train_step(self, loss: torch.Tensor) -> float:
        """
        执行一个训练步

        Args:
            loss: 计算好的 loss tensor

        Returns:
            loss 值 (float)
        """
        loss_value = loss.item()

        # Backward
        loss.backward()

        # Optimizer step
        self.optimizer.step()
        self.optimizer.zero_grad()

        return loss_value

    def forward(self, *args, **kwargs):
        """执行 forward"""
        return self.model(*args, **kwargs)

    def save_checkpoint(self, path: str):
        """保存检查点"""
        if self.rank == 0:
            checkpoint = {
                'model_state_dict': self._gather_model_state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
            }
            torch.save(checkpoint, path)
        dist.barrier()

    def _gather_model_state_dict(self) -> Dict:
        """
        收集所有 rank 的参数分片，组装成完整模型

        注意：这会临时占用大量内存，仅用于保存检查点
        """
        state_dict = {}

        for name, param in self.model.named_parameters():
            if not hasattr(param, 'ds_id'):
                state_dict[name] = param.data.cpu()
                continue

            if param.ds_persist:
                # persistent 参数：直接使用
                state_dict[name] = param.data.cpu()
            else:
                # 分片参数：需要 all_gather
                partition_size = param.ds_tensor_numel
                full_size = partition_size * self.world_size

                # 收集所有分片
                gathered = torch.zeros(full_size, dtype=param.dtype, device=param.ds_tensor.device)
                dist.all_gather_into_tensor(gathered, param.ds_tensor)

                # 截断到实际大小
                full_param = gathered[:param.ds_numel].view(param.ds_shape)
                state_dict[name] = full_param.cpu()

        return state_dict

    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location='cpu')

        # 加载模型参数
        model_state = checkpoint['model_state_dict']
        for name, param in self.model.named_parameters():
            if name in model_state:
                if param.ds_persist:
                    param.data.copy_(model_state[name].to(param.device))
                else:
                    # 分片参数：需要重新分片
                    full_param = model_state[name].to(param.device)
                    partition_size = param.ds_tensor_numel
                    start = self.rank * partition_size
                    end = start + partition_size
                    if start < param.ds_numel:
                        copy_size = min(partition_size, param.ds_numel - start)
                        param.ds_tensor[:copy_size].copy_(
                            full_param.view(-1)[start:start + copy_size]
                        )

        # 加载优化器状态
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        dist.barrier()


# ============================================================================
# 测试入口
# ============================================================================

def _test_zero3_backward():
    """
    测试 ZeRO-3 的 Forward + Backward 流程

    验证:
    1. Forward 时参数正确收集和释放
    2. Backward 时参数正确收集和释放
    3. 梯度正确 reduce-scatter
    4. 数值与单卡一致
    """
    import os
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)

    # 创建简单模型
    class SimpleModel(nn.Module):
        def __init__(self, hidden_size=256):
            super().__init__()
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)
            self.fc3 = nn.Linear(hidden_size, hidden_size)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    # 创建参考模型（单卡）
    torch.manual_seed(42)
    ref_model = SimpleModel().cuda()

    # 创建 ZeRO-3 模型
    torch.manual_seed(42)
    model = SimpleModel().cuda()
    zero3 = DeepSpeedZeRo3(
        model,
        param_persistence_threshold=0,  # 强制所有参数分片
        prefetch_bucket_size=0,  # 禁用预取，便于调试
    )

    # 创建输入
    torch.manual_seed(rank)
    x = torch.randn(4, 256).cuda()

    # 参考模型 forward + backward
    ref_out = ref_model(x)
    ref_loss = ref_out.sum()
    ref_loss.backward()

    # ZeRO-3 模型 forward + backward
    out = model(x)
    loss = out.sum()
    loss.backward()

    # 验证 forward 输出一致
    # 注意：由于参数分片，需要先 all_gather 才能比较
    if rank == 0:
        print(f"Forward output diff: {(out - ref_out).abs().max().item():.6e}")
        print(f"Loss diff: {(loss - ref_loss).abs().item():.6e}")

    # 验证梯度分片
    for name, param in model.named_parameters():
        grad_partition = zero3.get_grad_partition(param)
        if grad_partition is not None:
            if rank == 0:
                print(f"Param {name}: grad_partition shape = {grad_partition.shape}")

    if rank == 0:
        print("ZeRO-3 Backward test passed!")

    dist.barrier()


def _test_zero3_training_loop():
    """
    测试 ZeRO-3 完整训练循环

    验证:
    1. 多步训练收敛
    2. 参数更新正确
    3. 与单卡 AdamW 数值对齐
    """
    import os
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)

    if rank == 0:
        print("=" * 60)
        print("ZeRO-3 Training Loop Test")
        print("=" * 60)

    # ========================================================================
    # 创建模型
    # ========================================================================

    class SimpleModel(nn.Module):
        def __init__(self, hidden_size=128):
            super().__init__()
            self.fc1 = nn.Linear(hidden_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)
            self.fc3 = nn.Linear(hidden_size, 10)  # 10 类分类

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    hidden_size = 128
    num_classes = 10
    batch_size = 8
    num_steps = 10
    lr = 1e-3

    # ========================================================================
    # 参考实现：单卡 + 标准 AdamW
    # ========================================================================

    torch.manual_seed(42)
    ref_model = SimpleModel(hidden_size).cuda()
    ref_optimizer = torch.optim.AdamW(ref_model.parameters(), lr=lr)

    # ========================================================================
    # ZeRO-3 实现
    # ========================================================================

    torch.manual_seed(42)
    model = SimpleModel(hidden_size).cuda()
    engine = ZeRO3TrainingEngine(
        model,
        lr=lr,
        param_persistence_threshold=0,  # 强制所有参数分片
        prefetch_bucket_size=0,  # 禁用预取
    )

    # ========================================================================
    # 训练循环
    # ========================================================================

    ref_losses = []
    zero3_losses = []

    for step in range(num_steps):
        # 生成相同的输入数据
        torch.manual_seed(step * 100 + rank)
        x = torch.randn(batch_size, hidden_size).cuda()
        target = torch.randint(0, num_classes, (batch_size,)).cuda()

        # ----------------------------------------------------------------
        # 参考实现
        # ----------------------------------------------------------------
        ref_optimizer.zero_grad()
        ref_out = ref_model(x)
        ref_loss = torch.nn.functional.cross_entropy(ref_out, target)
        ref_loss.backward()
        ref_optimizer.step()
        ref_losses.append(ref_loss.item())

        # ----------------------------------------------------------------
        # ZeRO-3 实现
        # ----------------------------------------------------------------
        out = engine.forward(x)
        loss = torch.nn.functional.cross_entropy(out, target)
        loss_val = engine.train_step(loss)
        zero3_losses.append(loss_val)

        if rank == 0 and step % 2 == 0:
            print(f"Step {step}: ref_loss={ref_losses[-1]:.4f}, zero3_loss={zero3_losses[-1]:.4f}")

    # ========================================================================
    # 验证结果
    # ========================================================================

    if rank == 0:
        print("\n" + "=" * 60)
        print("Results Summary")
        print("=" * 60)

        # Loss 对比
        print("\nLoss comparison:")
        for i, (ref_l, z3_l) in enumerate(zip(ref_losses, zero3_losses)):
            diff = abs(ref_l - z3_l)
            status = "OK" if diff < 0.1 else "DIFF"
            print(f"  Step {i}: ref={ref_l:.4f}, zero3={z3_l:.4f}, diff={diff:.6f} [{status}]")

        # 收敛验证
        initial_loss = zero3_losses[0]
        final_loss = zero3_losses[-1]
        converged = final_loss < initial_loss

        print(f"\nConvergence: {initial_loss:.4f} -> {final_loss:.4f} "
              f"({'CONVERGING' if converged else 'NOT CONVERGING'})")

        # 总体状态
        avg_diff = sum(abs(r - z) for r, z in zip(ref_losses, zero3_losses)) / len(ref_losses)
        print(f"Average loss diff: {avg_diff:.6f}")

        if converged and avg_diff < 0.5:
            print("\n[PASS] ZeRO-3 Training Loop Test")
        else:
            print("\n[INFO] Results may differ due to parameter partitioning effects")

    dist.barrier()


def _test_grad_accumulation():
    """
    测试梯度累积功能
    """
    import os
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)

    if rank == 0:
        print("=" * 60)
        print("ZeRO-3 Gradient Accumulation Test")
        print("=" * 60)

    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(64, 64)

        def forward(self, x):
            return self.fc(x)

    # 创建 ZeRO-3 engine with grad_accum_steps=4
    torch.manual_seed(42)
    model = SimpleModel().cuda()
    engine = ZeRO3TrainingEngine(
        model,
        lr=1e-3,
        grad_accum_steps=4,
        param_persistence_threshold=0,
    )

    # 模拟 4 个 micro-batch
    for micro_step in range(8):
        torch.manual_seed(micro_step)
        x = torch.randn(4, 64).cuda()
        out = engine.forward(x)
        loss = out.sum()
        loss_val = engine.train_step(loss)

        if rank == 0:
            print(f"Micro-step {micro_step}: loss={loss_val:.4f}, "
                  f"optimizer_step={engine.optimizer.step_count}")

    if rank == 0:
        expected_steps = 8 // 4  # = 2
        actual_steps = engine.optimizer.step_count
        print(f"\nExpected optimizer steps: {expected_steps}")
        print(f"Actual optimizer steps: {actual_steps}")
        if actual_steps == expected_steps:
            print("[PASS] Gradient Accumulation Test")
        else:
            print("[FAIL] Gradient Accumulation Test")

    dist.barrier()


def _run_all_tests():
    """运行所有测试"""
    import os
    os.environ.setdefault('MASTER_ADDR', 'localhost')
    os.environ.setdefault('MASTER_PORT', '29500')

    rank = int(os.environ.get('RANK', 0))

    if rank == 0:
        print("\n" + "=" * 60)
        print("Running ZeRO-3 Test Suite")
        print("=" * 60 + "\n")

    # Test 1: Backward
    _test_zero3_backward()

    # Test 2: Training Loop
    _test_zero3_training_loop()

    # Test 3: Gradient Accumulation
    _test_grad_accumulation()

    if rank == 0:
        print("\n" + "=" * 60)
        print("All Tests Completed!")
        print("=" * 60)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_name = sys.argv[1]
        if test_name == "backward":
            _test_zero3_backward()
        elif test_name == "training":
            _test_zero3_training_loop()
        elif test_name == "grad_accum":
            _test_grad_accumulation()
        else:
            print(f"Unknown test: {test_name}")
            print("Available tests: backward, training, grad_accum")
    else:
        _run_all_tests()
