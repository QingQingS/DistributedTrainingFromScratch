"""进程组管理：封装 Tensor Parallel 所需的分布式上下文。"""

import os
import torch
import torch.distributed as dist


class ParallelContext:
    """
    管理多维并行的进程组。

    当前实现聚焦于 Tensor Parallelism (TP)。
    dp_size / pp_size / cp_size 预留给未来的
    数据并行、流水线并行和上下文并行。

    用法:
        # 在 torchrun 启动后调用
        ParallelContext.init_distributed()
        tp_ctx = ParallelContext(dp_size=1, pp_size=1, cp_size=1, tp_size=4)
    """

    _distributed_initialized = False

    @classmethod
    def init_distributed(
        cls,
        backend: str = "nccl",
    ):
        """初始化 torch.distributed（每个进程只调用一次）。"""
        if cls._distributed_initialized:
            return
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        cls._distributed_initialized = True

    def __init__(
        self,
        dp_size: int = 1,
        pp_size: int = 1,
        cp_size: int = 1,
        tp_size: int = 1,
    ):
        assert dist.is_initialized(), (
            "请先调用 ParallelContext.init_distributed()"
        )
        self.world_size = dist.get_world_size()
        self.global_rank = dist.get_rank()

        assert dp_size * pp_size * cp_size * tp_size == self.world_size, (
            f"dp({dp_size}) * pp({pp_size}) * cp({cp_size}) * tp({tp_size}) "
            f"= {dp_size * pp_size * cp_size * tp_size} != world_size({self.world_size})"
        )

        self.dp_size = dp_size
        self.pp_size = pp_size
        self.cp_size = cp_size
        self.tp_size = tp_size

        # ---- 创建 TP 进程组 ----
        # TP 是最内层维度：rank 0..tp_size-1 为第 0 组，tp_size..2*tp_size-1 为第 1 组 ...
        self._tp_group = None
        self._tp_rank = -1
        num_tp_groups = self.world_size // tp_size
        for i in range(num_tp_groups):
            ranks = list(range(i * tp_size, (i + 1) * tp_size))
            group = dist.new_group(ranks)
            if self.global_rank in ranks:
                self._tp_group = group
                self._tp_rank = ranks.index(self.global_rank)

    # ---------- public API ----------

    def get_tp_group(self) -> dist.ProcessGroup:
        return self._tp_group

    def get_tp_world_size(self) -> int:
        return self.tp_size

    def get_tp_rank(self) -> int:
        return self._tp_rank

    def __repr__(self) -> str:
        return (
            f"ParallelContext(global_rank={self.global_rank}, "
            f"tp_rank={self._tp_rank}, tp_size={self.tp_size}, "
            f"dp_size={self.dp_size}, pp_size={self.pp_size})"
        )
