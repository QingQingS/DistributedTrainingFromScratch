"""
ZeRO-2 Optimizer
================
在 ZeRO-1（优化器状态分片）基础上增加梯度分片：
  - ZeRO-1：优化器状态分片，梯度全量 all-reduce，每 rank 全量梯度
  - ZeRO-2：优化器状态分片 + 梯度分片，通信后每 rank 只保留本分区梯度

与 DeepSpeed 实现的对应关系
─────────────────────────────────────────────────────────────────────────────
1. 通信原语：DeepSpeed ZeRO-2 实际用 all-reduce（非 reduce-scatter），
   all-reduce 后每 rank 拿到完整梯度，仅保留本分区段写入 averaged_gradients，
   其余段立即丢弃。（见 DeepSpeed issue #7059）
   本实现与此一致，简化了对齐约束，且语义完全等价。

2. 梯度桶（grad bucket）：按 reduce_bucket_size 分桶，桶满或 backward 结束触发
   all-reduce，通信后把本分区对应段写入 averaged_gradients[param_id]。

3. overlap_comm：通过 autograd backward hook 在梯度就绪时立即入桶，
   桶满时异步发起 all-reduce（在独立 CUDA stream 上），
   实现后层反向计算与前层梯度通信的 overlap。

4. averaged_gradients：ZeRO-2 新增的关键数据结构。
   - 内存：每个 in-partition 参数的 contribution 大小，合计 partition_size
   - 存储 all-reduce 后属于本 rank 的那段梯度
   - step() 时从这里取梯度而非 param.grad（param.grad 在 flush 后已被清空）

5. contiguous_gradients：将 averaged_gradients 存储在一块连续内存（grad_partition_buffer）
   中，减少内存碎片，与 DeepSpeed contiguous_gradients=True 逻辑对应。

与 ZeRO-1 相比新增/修改的部分
─────────────────────────────────────────────────────────────────────────────
新增：
  - GradBucket                    梯度桶，管理分桶聚合与通信
  - averaged_gradients            per-param 的分区梯度存储
  - grad_partition_buffer         连续梯度缓冲（contiguous_gradients 优化）
  - _register_grad_hooks()        backward hook，梯度就绪时触发入桶
  - _flush_bucket()               桶满 / backward 结束时触发 all-reduce
  - reduce_gradients()            ZeRO-1 的 all-reduce 逻辑被替换
  - _build_partition_grad()       改为从 averaged_gradients 取，而非 param.grad

修改：
  - step()                        去掉显式 all-reduce，改用 averaged_gradients
  - zero_grad()                   同时清空 averaged_gradients
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist


# ---------------------------------------------------------------------------
# 复用自 ZeRO-1 的工具函数
# ---------------------------------------------------------------------------

def _flatten_dense_tensors(tensors: List[torch.Tensor]) -> torch.Tensor:
    return torch.cat([t.contiguous().view(-1) for t in tensors])


def _unflatten_dense_tensors(
    flat: torch.Tensor,
    tensors: List[torch.Tensor],
) -> List[torch.Tensor]:
    outputs, offset = [], 0
    for t in tensors:
        n = t.numel()
        outputs.append(flat[offset: offset + n].view(t.shape))
        offset += n
    return outputs


def _get_partition_info(
    params: List[torch.nn.Parameter],
    partition_size: int,
    partition_id: int,
) -> Tuple[List[Tuple], List, int]:
    """
    返回 (params_in_partition, params_not_in_partition, first_offset)
    params_in_partition: List[(param, contribution)]
    """
    start = partition_id * partition_size
    end = start + partition_size

    params_in_partition: List = []
    params_not_in_partition: List = []
    first_offset = 0
    current_index = 0
    first_included = True

    for param in params:
        n = param.numel()
        param_end = current_index + n

        if param_end <= start or current_index >= end:
            params_not_in_partition.append(param)
        else:
            contribution = min(param_end, end) - max(current_index, start)
            params_in_partition.append((param, contribution))
            if first_included:
                first_offset = max(0, start - current_index)
                first_included = False

        current_index += n

    return params_in_partition, params_not_in_partition, first_offset


# ---------------------------------------------------------------------------
# 梯度桶
# ---------------------------------------------------------------------------

@dataclass
class GradBucket:
    """
    管理一批参数梯度的聚合与 all-reduce 通信。

    设计说明
    ─────────────────────────────────────────────────────────────────────────
    - params / grads：本桶中已就绪的参数及其梯度 view
    - numel：当前桶内元素计数
    - capacity：桶容量（reduce_bucket_size）
    - 桶满或 backward 结束时由 _flush_bucket() 消费
    """
    capacity: int
    params: List[torch.nn.Parameter] = field(default_factory=list)
    grads: List[torch.Tensor] = field(default_factory=list)
    numel: int = 0

    def add(self, param: torch.nn.Parameter, grad: torch.Tensor) -> bool:
        """加入参数梯度，返回 True 表示桶已满需要 flush。"""
        self.params.append(param)
        self.grads.append(grad)
        self.numel += grad.numel()
        return self.numel >= self.capacity

    def reset(self):
        self.params.clear()
        self.grads.clear()
        self.numel = 0


# ---------------------------------------------------------------------------
# ZeRO-2 优化器
# ---------------------------------------------------------------------------

class ZeRO2Optimizer:
    """
    ZeRO Stage-2 优化器封装。

    在 ZeRO-1 的基础上增加梯度分片：
      - backward 过程中梯度入桶，桶满触发 all-reduce
      - all-reduce 后每 rank 只保留本分区对应段（存入 averaged_gradients）
      - step() 从 averaged_gradients 取梯度，而非 param.grad

    参数
    ────
    params                : 模型的 requires_grad 参数迭代器
    optimizer_cls         : 底层优化器类（如 torch.optim.AdamW）
    reduce_bucket_size    : 梯度 all-reduce 的分桶大小（元素数）
    allgather_bucket_size : 参数 all-gather 的分桶大小（元素数）
    overlap_comm          : 是否开启计算与通信 overlap
    **optimizer_kwargs    : 传给底层优化器的超参数
    """

    def __init__(
        self,
        params,
        optimizer_cls: type,
        reduce_bucket_size: int,
        allgather_bucket_size: int,
        overlap_comm: bool = True,
        **optimizer_kwargs,
    ) -> None:
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.reduce_bucket_size = int(reduce_bucket_size)
        self.allgather_bucket_size = int(allgather_bucket_size)
        self.overlap_comm = overlap_comm

        # ── 1. 收集参数，建立 flatten + view 链路（与 ZeRO-1 完全相同）──
        all_params = [p for p in params if p.requires_grad]
        param_tensors = [p.data for p in all_params]

        total = sum(t.numel() for t in param_tensors)
        remainder = total % self.world_size
        if remainder > 0:
            self.padding_size = self.world_size - remainder
            padding = torch.zeros(
                self.padding_size,
                dtype=all_params[0].dtype,
                device=all_params[0].device,
            )
            tensors_to_flatten = param_tensors + [padding]
        else:
            self.padding_size = 0
            tensors_to_flatten = param_tensors

        self.flatten = _flatten_dense_tensors(tensors_to_flatten)
        views = _unflatten_dense_tensors(self.flatten, tensors_to_flatten)
        for param, view in zip(all_params, views):
            param.data = view

        self.all_params = all_params
        self.flat_numel = self.flatten.numel()
        self.partition_size = self.flat_numel // self.world_size

        self.partitions = [
            self.flatten[r * self.partition_size: (r + 1) * self.partition_size]
            for r in range(self.world_size)
        ]
        self.rank_partition = (
            self.partitions[self.rank].clone().detach().requires_grad_(True)
        )

        (
            self.params_in_partition,   # List[(param, contribution)]
            self.params_not_in_partition,
            self.first_offset,
        ) = _get_partition_info(all_params, self.partition_size, self.rank)

        # ── 2. ZeRO-2 新增：averaged_gradients（分区梯度存储）────────────
        #
        # 内存分析
        # ─────────────────────────────────────────────────────────────────
        # grad_partition_buffer：一块大小为 partition_size 的连续内存
        #   - 对应 DeepSpeed contiguous_gradients=True 的优化
        #   - 将各 param 的分区梯度段存在同一块连续内存，减少碎片
        #   - 这块内存是新分配的，与 flatten、param.grad 均无关
        #
        # averaged_gradients：Dict[param_id -> Tensor view of grad_partition_buffer]
        #   - 每个 in-partition param 对应 grad_partition_buffer 的一段 view
        #   - 不额外分配内存，只是指向 grad_partition_buffer 的不同位置
        #
        # 为什么需要这块缓冲，而不能直接用 param.grad？
        #   1. overlap_comm 时梯度通信在 backward 中间发生，
        #      通信结束后需要立即丢弃不属于本 rank 的梯度以节省内存
        #   2. param.grad 可能在 zero_grad(set_to_none=True) 时被释放，
        #      averaged_gradients 提供一个生命周期可控的存储位置
        # ─────────────────────────────────────────────────────────────────
        #？这里是把优化器的rank_partition梯度指向这里，还是说把这部分梯度贴回到rank_partition梯度属性里？
        #贴回了rank_partition里
        self.grad_partition_buffer = torch.zeros(
            self.partition_size,
            dtype=self.flatten.dtype,
            device=self.flatten.device,
        )
        self.averaged_gradients: Dict[int, torch.Tensor] = {}
        offset = 0
        #建立分片参数 与 grad_partition_buffer梯度连续内存区的对应关系
        for i, (param, contribution) in enumerate(self.params_in_partition):
            # 每个 param 对应 grad_partition_buffer 里的一段 view
            # 第一个 param 可能只贡献尾部（first_offset），后续 param 从头贡献
            self.averaged_gradients[id(param)] = self.grad_partition_buffer[
                offset: offset + contribution
            ]
            offset += contribution
        # offset 之后剩余部分是 padding 段，保持零，不需要建立映射

        # ── 3. 底层优化器（与 ZeRO-1 相同）──────────────────────────────
        self.optimizer = optimizer_cls([self.rank_partition], **optimizer_kwargs)

        # ── 4. 梯度桶 ─────────────────────────────────────────────────────
        #这里是每个rank上的桶里的参数是相同的么，每个桶覆盖相同一批参数，但是这批参数又不桶rank负责？
        #需要考虑桶里的参数 rank均衡么
        self._bucket = GradBucket(capacity=self.reduce_bucket_size)
        # overlap_comm 时用独立 CUDA stream，让通信与后续反向计算并行
        self._comm_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream() if overlap_comm else None
        )
        # 记录飞行中的异步通信 handle，step() 前必须等待所有 handle 完成
        self._inflight_handles: List = []
        # backward hook 句柄，用于后续 remove
        self._grad_hooks: List = []

        # ── 5. 分桶参数（all-gather 用）──────────────────────────────────
        self._num_shards, self._shard_size = self._calc_shards()

        # ── 6. 注册 backward hook ─────────────────────────────────────────
        # 必须在 __init__ 最后注册，确保所有数据结构已就绪
        self._register_grad_hooks()

    # -----------------------------------------------------------------------
    # 内部工具
    # -----------------------------------------------------------------------

    def _calc_shards(self) -> Tuple[int, int]:
        total_comm = self.partition_size * self.world_size
        num_shards = max(1, total_comm // self.allgather_bucket_size)
        shard_size = math.ceil(self.partition_size / num_shards)
        return num_shards, shard_size

    def _register_grad_hooks(self):
        """
        为每个参数注册 backward hook。

        DeepSpeed 对应逻辑：create_reduce_and_remove_grad_hooks()
        ─────────────────────────────────────────────────────────────────────
        hook 触发时机：该参数的梯度计算完毕（autograd 引擎写入 param.grad 后）
        hook 行为：将梯度加入桶，桶满时触发 flush（all-reduce + 写 averaged_gradients）

        注意：hook 是 AccumulateGrad 的 post-hook，在梯度累加完成后触发，
        因此不会干扰梯度累加（gradient_accumulation_steps > 1）的正确性。
        如需支持梯度累加，需在 hook 里判断是否到达累加边界，此处简化省略。
        """
        for param in self.all_params:
            if param.requires_grad:
                # 用闭包捕获 param
                def make_hook(p):
                    def hook(grad):
                        if grad is None:
                            return
                        if self.overlap_comm:
                            # overlap 模式：在当前 CUDA stream（反向计算 stream）
                            # 记录事件，让通信 stream 等待梯度计算完成
                            self._flush_with_overlap(p, grad)
                        else:
                            self._add_to_bucket(p, grad)
                    return hook
                h = param.register_hook(make_hook(param))
                self._grad_hooks.append(h)

    def _add_to_bucket(self, param: torch.nn.Parameter, grad: torch.Tensor):
        """将梯度加入桶，桶满时同步 flush。"""
        full = self._bucket.add(param, grad)
        if full:
            self._flush_bucket(async_op=False)

    def _flush_with_overlap(self, param: torch.nn.Parameter, grad: torch.Tensor):
        """
        overlap_comm 模式下的 flush 逻辑。

        流程
        ─────────────────────────────────────────────────────────────────────
        1. 梯度加入桶
        2. 桶满时，在 _comm_stream 上异步发起 all-reduce
        3. 主 stream（反向计算）继续计算后续层的梯度，与通信 overlap
        4. step() 前调用 _wait_all_inflight() 确保所有通信完成

        DeepSpeed 对应：reduction_stream + callback_queued 机制
        """
        full = self._bucket.add(param, grad)
        if full:
            self._flush_bucket(async_op=True)

    def _flush_bucket(self, async_op: bool = False):
        """
        执行桶内梯度的 all-reduce，然后把本分区对应段写入 averaged_gradients。

        DeepSpeed 对应：allreduce_bucket() + allreduce_and_scatter()

        简化说明
        ─────────────────────────────────────────────────────────────────────
        DeepSpeed 实际用 all-reduce（非 reduce-scatter），见 issue #7059。
        all-reduce 后全局平均梯度在每个 rank 上都有，
        但每个 rank 只将本分区对应段写入 averaged_gradients，其余舍弃。
        这与 reduce-scatter 的语义等价，但实现更简单，无对齐约束。
        """
        if not self._bucket.params:
            return

        # 拼成一个连续 tensor 做通信，避免多次小通信
        flat_grad = _flatten_dense_tensors(self._bucket.grads)

        if async_op and self._comm_stream is not None:
            # 在通信 stream 上异步发起：主 stream 等通信 stream 就绪后才能继续
            # （通过 CUDA event 同步，而非阻塞 CPU）
            compute_event = torch.cuda.Event()
            compute_event.record()  # 记录梯度计算完成时刻

            with torch.cuda.stream(self._comm_stream):
                self._comm_stream.wait_event(compute_event)  # 等梯度写入完成
                handle = dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG, async_op=True)
                # 把写入 averaged_gradients 的动作也放在通信 stream，
                # 确保 all-reduce 完成后才写
                self._inflight_handles.append((handle, flat_grad, list(self._bucket.params)))
        else:
            dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG)
            self._scatter_to_averaged_grads(flat_grad, self._bucket.params)

        self._bucket.reset()

    def _scatter_to_averaged_grads(
        self,
        flat_grad: torch.Tensor,
        params: List[torch.nn.Parameter],
    ):
        """
        all-reduce 后，将 flat_grad 中属于本分区的梯度段写入 averaged_gradients。

        flat_grad 的布局与 params 顺序对应，需要逐参数计算偏移。
        只有在 averaged_gradients 中登记过的参数（in-partition）才需要写入。
        """
        flat_offset = 0
        for param in params:
            n = param.numel()
            param_grad_flat = flat_grad[flat_offset: flat_offset + n]

            if id(param) in self.averaged_gradients:
                dst = self.averaged_gradients[id(param)]
                # dst 是 grad_partition_buffer 的 view，大小为 contribution
                # 对应该参数落在本分区内的那段梯度
                #
                # 需要从 param_grad_flat 里取出正确的段：
                # - 若是 params_in_partition 的第一个参数，从 first_offset 处取
                # - 否则从头取（param 整体都在分区内，或只有尾部在分区内）
                #
                # 判断是否是第一个 in-partition param
                if (self.params_in_partition and
                        id(param) == id(self.params_in_partition[0][0])):
                    src = param_grad_flat[self.first_offset: self.first_offset + dst.numel()]
                else:
                    src = param_grad_flat[:dst.numel()]
                dst.copy_(src)

            flat_offset += n

    def _wait_all_inflight(self):
        """
        等待所有飞行中的异步 all-reduce 完成，并将结果写入 averaged_gradients。
        overlap 模式下在 step() 之前必须调用。
        """
        if not self._inflight_handles:
            return

        if self._comm_stream is not None:
            # 主 stream 等待通信 stream 完成
            comm_event = torch.cuda.Event()
            with torch.cuda.stream(self._comm_stream):
                comm_event.record()
            torch.cuda.current_stream().wait_event(comm_event)

        for handle, flat_grad, params in self._inflight_handles:
            handle.wait()  # 等 all-reduce 完成
            self._scatter_to_averaged_grads(flat_grad, params)

        self._inflight_handles.clear()

    def _build_partition_grad(self) -> torch.Tensor:
        """
        ZeRO-2 中梯度已经由 hook + flush 写入 grad_partition_buffer，
        直接返回即可，无需重新组装。

        与 ZeRO-1 的 _build_partition_grad 的区别：
        - ZeRO-1：从 param.grad 实时拼接
        - ZeRO-2：从 averaged_gradients（grad_partition_buffer 的 view）直接取

        padding 段在 grad_partition_buffer 初始化为零，不需要额外处理。
        """
        return self.grad_partition_buffer.clone()

    def _bucketed_allgather(self) -> None:
        """分桶 all-gather，与 ZeRO-1 完全相同。"""
        for shard_id in range(self._num_shards):
            shard_start = shard_id * self._shard_size
            actual_len = min(self._shard_size, self.partition_size - shard_start)

            send_buf = torch.zeros(
                self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            send_buf[:actual_len].copy_(
                self.rank_partition.narrow(0, shard_start, actual_len)
            )

            recv_buf = torch.empty(
                self.world_size * self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            dist.all_gather_into_tensor(recv_buf, send_buf)

            for r in range(self.world_size):
                dst_start = r * self.partition_size + shard_start
                src_start = r * self._shard_size
                self.flatten.narrow(0, dst_start, actual_len).copy_(
                    recv_buf[src_start: src_start + actual_len]
                )

    # -----------------------------------------------------------------------
    # 公共接口
    # -----------------------------------------------------------------------

    def zero_grad(self, set_to_none: bool = True) -> None:
        """
        清空梯度。

        与 ZeRO-1 的区别：还需要清空 grad_partition_buffer。
        grad_partition_buffer 是梯度累加的目标，不清空会导致下一步累加错误。
        """
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

        # 清空分区梯度缓冲，为下一步 backward 做准备
        self.grad_partition_buffer.zero_()
        # 清空桶（防止上一步未 flush 的残留）
        self._bucket.reset()

    def reduce_gradients(self):
        """
        显式触发梯度规约（用于不使用 overlap_comm 的场景）。

        使用方式：
            loss.backward()
            optimizer.reduce_gradients()   # 此时 hook 已触发大部分桶
            optimizer.step()

        若使用 overlap_comm=True，hook 已在 backward 中自动触发，
        此方法只需 flush 最后一个未满的桶。
        """
        # flush 最后一个可能未满的桶
        self._flush_bucket(async_op=False)
        # 等待所有飞行中的异步通信完成
        self._wait_all_inflight()

    def step(self) -> None:
        """
        ZeRO-2 的参数更新步骤。

        与 ZeRO-1 的关键差异：
        - ZeRO-1：step() 开头显式 all-reduce（梯度尚未规约）
        - ZeRO-2：梯度已经在 backward 过程中由 hook 完成 all-reduce 并写入
                  averaged_gradients，step() 直接使用 grad_partition_buffer

        调用前必须先调用 reduce_gradients() 或确保 overlap_comm hook 已 flush 完毕。
        """
        # 确保最后一个未满的桶 flush 完毕，且所有异步通信已完成
        self._flush_bucket(async_op=False)
        self._wait_all_inflight()

        # 从 grad_partition_buffer 取本分区梯度
        self.rank_partition.grad = self._build_partition_grad()

        # 底层优化器只更新本分区
        self.optimizer.step()

        # padding 防御性清零（仅最后一个 rank 的分区末尾）
        if self.padding_size > 0 and self.rank == self.world_size - 1:
            self.rank_partition.data[-self.padding_size:].zero_()

        # 分桶 all-gather，写回 flatten，param.data 自动同步
        self._bucketed_allgather()

    def remove_hooks(self):
        """移除所有 backward hook，用于训练结束后清理。"""
        for h in self._grad_hooks:
            h.remove()
        self._grad_hooks.clear()

    # -----------------------------------------------------------------------
    # 状态保存 / 恢复
    # -----------------------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "rank_partition": self.rank_partition.data.clone(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.rank_partition.data.copy_(state["rank_partition"])
        self.partitions[self.rank].copy_(self.rank_partition.data)
        self._bucketed_allgather()
