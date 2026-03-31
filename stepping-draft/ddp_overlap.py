"""
=============================================================
§2.3.2  Overlap DDP —— 计算与通信重叠
=============================================================

问题回顾（Flat DDP 的瓶颈）
-------------------------------
Flat DDP 虽然把 N 次通信合并成了 1 次，但仍然是"串行"的：
  反向传播（全部完成）→ 通信 → 权重更新

实际上，反向传播是从最后一层（靠近 loss）到第一层（靠近 input）
逐层计算的。当第 L 层的梯度算完时，前面各层还在计算——
这段时间 GPU 可以同时发起对第 L 层梯度的通信！

改进思路
--------
利用 PyTorch 的 hook 机制：
  每当某个参数的梯度被累积完毕，立刻 **异步** 发起 All-Reduce，
  同时反向传播继续往前算其他参数的梯度。

这样：通信时间被"隐藏"在计算时间里，两者并行执行。

关键技术细节
-----------
1. register_post_accumulate_grad_hook(fn)
     在参数 p 的梯度 p.grad 被填充后，自动调用 fn(p)
     时机：每个参数只调用一次（在 .backward() 过程中）

2. async_op=True 的 all_reduce
     不等待通信完成就立刻返回，返回一个 Work 对象
     调用 work.wait() 才会真正等待完成

3. 为什么需要在 optimizer.step() 前 wait()？
     异步通信还没完成时，grad 中是旧数据。
     必须等所有通信完成，再用 grad 更新参数。

4. 内存说明
     async_op=True 时，通信操作直接在 param.grad 上原地进行。
     不需要额外分配内存。

时间线对比
----------
Naïve/Flat:
  [---前向---][层N梯度][层N-1梯度]...[层1梯度][---通信---][更新]

Overlap:
  [---前向---][层N梯度][层N-1梯度]...[层1梯度][更新]
                       [层N通信 ][层N-1通信]...[层1通信]
  通信与计算并行，总时间 ≈ max(计算时间, 通信时间)

运行方式：
    torchrun --nproc_per_node=2 ddp_overlap.py
=============================================================
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim as optim


# ─────────────────────────────────────────────
# 0. 进程组初始化
# ─────────────────────────────────────────────

def init_process_group():
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup():
    dist.destroy_process_group()


# ─────────────────────────────────────────────
# 1. 模型
# ─────────────────────────────────────────────

class ToyModel(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, output_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))


# ─────────────────────────────────────────────
# 2. Overlap DDP 包装器
# ─────────────────────────────────────────────

class OverlapDDP(nn.Module):
    """
    重叠计算与通信的 DDP 实现。

    核心思想：
      用 hook 机制，在每个参数梯度就绪时立刻发起异步通信，
      而不是等到所有梯度都算完才通信。

    实现流程：
      __init__: 为每个参数注册一个 hook
      backward: PyTorch 自动触发 hook，hook 发起异步 all_reduce
      optimizer.step() 前: 调用 finish_gradient_sync() 等待所有通信完成
    """

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module     = module
        self.world_size = dist.get_world_size()

        # ── 广播初始权重 ──────────────────────────────────────────
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)

        # ── 用于存储异步通信的句柄 ─────────────────────────────────
        # 每次 backward 期间，所有异步 all_reduce 的 Work 对象存在这里
        # 在 optimizer.step() 前，需要逐一 wait()
        self._handles: list = []

        # ── 注册 hook ────────────────────────────────────────────
        # 这是整个 OverlapDDP 的关键：
        # 给每个"可训练参数"注册一个回调函数，
        # 当该参数的梯度在 backward 中被计算完成后，自动调用这个回调。
        self._hooks = []
        for param in self.module.parameters():
            if param.requires_grad:
                hook_handle = param.register_post_accumulate_grad_hook(
                    self._make_hook(param)
                )
                self._hooks.append(hook_handle)
                # 保存 hook_handle 是为了将来可以用 hook_handle.remove()
                # 取消注册（清理资源时使用）

    def _make_hook(self, param: torch.Tensor):
        """
        为单个参数创建 hook 函数。

        为什么用工厂函数（_make_hook）而不是直接写 lambda？
        因为需要捕获每个参数自己的引用。
        如果直接用 lambda p: ... 在循环里，所有 lambda 会共享
        同一个 param 变量（Python 的闭包 late-binding 问题）。
        工厂函数通过参数传入，确保每个 hook 捕获正确的 param。

        参数：param —— 触发此 hook 的参数张量

        hook 的行为：
          1. 参数 p 的 .grad 已经被填充（由 PyTorch 自动完成）
          2. 立刻对 p.grad 发起异步 All-Reduce
          3. 把返回的 Work 对象存入 self._handles
          4. 立刻返回，不阻塞 —— backward 继续处理其他参数
        """
        def hook(p: torch.Tensor):
            # p 就是 param，此时 p.grad 已经填充了本进程的局部梯度

            # 发起异步 All-Reduce
            # async_op=True：不等待通信完成，立刻返回 Work 对象
            handle = dist.all_reduce(
                p.grad,
                op=dist.ReduceOp.SUM,
                async_op=True
            )
            # 注意：这里用 SUM，在 finish_gradient_sync() 中再除以 world_size
            # 也可以用 op=dist.ReduceOp.AVG，则不需要后续除法

            self._handles.append((handle, p))
            # 把 handle 和对应的 param 一起存储，
            # 之后 wait() 后还需要除以 world_size

        return hook

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def finish_gradient_sync(self):
        """
        等待所有异步通信完成，并完成梯度归一化。

        必须在 optimizer.step() 之前调用！
        否则参数更新时梯度还没同步完。

        为什么要先全部 wait()，再统一除以 world_size？
        因为 dist.all_reduce 是 SUM，结果需要除以进程数才是平均值。
        handle.wait() 只保证通信完成，执行后 p.grad 里是所有进程的梯度之和。
        """
        for handle, param in self._handles:
            # wait()：阻塞直到这次 all_reduce 在 GPU 上执行完毕
            # 此后 param.grad 里已经是全局梯度之和
            handle.wait()
            param.grad /= self.world_size

        # 清空列表，为下一次 backward 做准备
        self._handles.clear()

    def remove_hooks(self):
        """清理所有 hook，在训练结束后调用"""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ─────────────────────────────────────────────
# 3. 三种方案的全面对比
# ─────────────────────────────────────────────

class NaiveDDP(nn.Module):
    """精简版，仅用于对比"""
    def __init__(self, module):
        super().__init__()
        self.module = module
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self):
        ws = dist.get_world_size()
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= ws


class FlatDDP(nn.Module):
    """精简版，仅用于对比"""
    def __init__(self, module):
        super().__init__()
        self.module = module
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self):
        ws = dist.get_world_size()
        params = [p for p in self.module.parameters() if p.grad is not None]
        if not params:
            return
        grads = [p.grad for p in params]
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= ws
        for p, g in zip(params, torch._utils._unflatten_dense_tensors(flat, grads)):
            p.grad = g


def run_one_benchmark(label, base_model, ddp_model, optimizer, criterion,
                      device, num_steps=30, batch_size=32, is_overlap=False):
    """
    通用 benchmark 函数，适配三种 DDP 实现。

    is_overlap=True 时，使用 finish_gradient_sync() 替代 sync_gradients()
    """
    INPUT_DIM   = 64
    NUM_CLASSES = 10

    total_times = []
    comm_times  = []

    # 预热
    for _ in range(3):
        data   = torch.randn(batch_size, INPUT_DIM, device=device)
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)
        optimizer.zero_grad()
        criterion(base_model(data), labels).backward()
        if is_overlap:
            ddp_model.finish_gradient_sync()
        else:
            ddp_model.sync_gradients()
        optimizer.step()

    # 正式测量
    for _ in range(num_steps):
        data   = torch.randn(batch_size, INPUT_DIM, device=device)
        labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

        ev_total_start = torch.cuda.Event(enable_timing=True)
        ev_total_end   = torch.cuda.Event(enable_timing=True)
        ev_comm_start  = torch.cuda.Event(enable_timing=True)
        ev_comm_end    = torch.cuda.Event(enable_timing=True)

        ev_total_start.record()
        optimizer.zero_grad()
        loss = criterion(base_model(data), labels)

        if is_overlap:
            # Overlap 版本：hook 在 backward 内部自动触发，
            # 通信与 backward 同时进行
            # 我们只能测量"等待完成"的时间，无法独立测量通信时间
            # （因为通信已经被隐藏在 backward 里了）
            loss.backward()
            # 在 backward 的同时，hook 已经在异步发通信了

            ev_comm_start.record()
            ddp_model.finish_gradient_sync()  # 等待所有异步通信完成
            ev_comm_end.record()
        else:
            loss.backward()
            ev_comm_start.record()
            ddp_model.sync_gradients()
            ev_comm_end.record()

        optimizer.step()
        ev_total_end.record()

        torch.cuda.synchronize()
        total_times.append(ev_total_start.elapsed_time(ev_total_end))
        comm_times.append(ev_comm_start.elapsed_time(ev_comm_end))

    return {
        "avg_total": sum(total_times) / len(total_times),
        "avg_comm":  sum(comm_times)  / len(comm_times),
    }


def benchmark_all_three(rank, world_size, device, num_steps=30, batch_size=32):
    """
    对比三种实现的性能。

    对于 Overlap DDP，comm_time 测量的是 finish_gradient_sync() 的等待时间，
    也就是"通信完成但还没被 wait()" 的残余时间。
    在理想情况下（通信速度足够快），这个时间接近 0。
    """
    criterion = nn.CrossEntropyLoss()
    results   = {}

    configs = [
        ("Naïve DDP",   NaiveDDP,   False),
        ("Flat DDP",    FlatDDP,    False),
        ("Overlap DDP", OverlapDDP, True),
    ]

    for label, DDPClass, is_overlap in configs:
        torch.manual_seed(0)
        base  = ToyModel().to(device)
        ddp   = DDPClass(base)
        opt   = optim.SGD(base.parameters(), lr=0.01)

        r = run_one_benchmark(label, base, ddp, opt, criterion,
                              device, num_steps, batch_size, is_overlap)
        results[label] = r

        if is_overlap:
            ddp.remove_hooks()

    if rank == 0:
        print("\n" + "="*65)
        print(f"{'方案':<15} {'总时间(ms)':<15} {'通信等待(ms)':<15} {'通信占比'}")
        print("-"*65)
        for label, r in results.items():
            note = "（重叠后剩余）" if "Overlap" in label else ""
            print(f"{label:<15} {r['avg_total']:<15.2f} "
                  f"{r['avg_comm']:<15.2f} "
                  f"{r['avg_comm']/r['avg_total']*100:.1f}%  {note}")
        print("="*65)

        naive_total   = results["Naïve DDP"]["avg_total"]
        overlap_total = results["Overlap DDP"]["avg_total"]
        speedup = naive_total / overlap_total
        print(f"\n相对 Naïve DDP，Overlap DDP 加速比: {speedup:.2f}x")


# ─────────────────────────────────────────────
# 4. 验证 Overlap DDP 的正确性
# ─────────────────────────────────────────────

def verify_overlap_correctness(rank, world_size, device):
    """
    验证 OverlapDDP 与 NaiveDDP 的训练结果完全一致。
    等价性证明：
      两者都是对每个参数的梯度做全局平均，
      区别仅在通信时序（同步 vs 异步），数学上完全等价。
    """
    TOTAL   = 128
    STEPS   = 5
    IN_DIM  = 64
    CLASSES = 10
    LR      = 0.01

    torch.manual_seed(42)
    full_data   = torch.randn(TOTAL, IN_DIM)
    full_labels = torch.randint(0, CLASSES, (TOTAL,))
    criterion   = nn.CrossEntropyLoss()

    per_rank = TOTAL // world_size
    data     = full_data[rank*per_rank:(rank+1)*per_rank].to(device)
    labels   = full_labels[rank*per_rank:(rank+1)*per_rank].to(device)

    weights = {}
    for label, DDPClass, is_overlap in [
        ("naive",   NaiveDDP,   False),
        ("overlap", OverlapDDP, True),
    ]:
        torch.manual_seed(0)
        base = ToyModel().to(device)
        ddp  = DDPClass(base)
        opt  = optim.SGD(base.parameters(), lr=LR)

        for _ in range(STEPS):
            opt.zero_grad()
            loss = criterion(base(data), labels)
            loss.backward()
            if is_overlap:
                ddp.finish_gradient_sync()
            else:
                ddp.sync_gradients()
            opt.step()

        if is_overlap:
            ddp.remove_hooks()

        weights[label] = {k: v.clone() for k, v in base.state_dict().items()}

    if rank == 0:
        print("\n[Overlap vs Naïve 等价性验证]")
        all_pass = True
        for name in weights["naive"]:
            diff = (weights["naive"][name] - weights["overlap"][name]).abs().max().item()
            ok   = diff < 1e-5
            all_pass = all_pass and ok
            status = "✓" if ok else "✗"
            print(f"  {name:25s}  差值: {diff:.2e}  {status}")
        print(f"\n总体结论: {'全部通过 ✓' if all_pass else '存在差异 ✗'}")


# ─────────────────────────────────────────────
# 5. 主函数
# ─────────────────────────────────────────────

def main():
    rank, world_size, local_rank = init_process_group()
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        print(f"启动 Overlap DDP，world_size={world_size}")
        print("\n== 验证 Overlap DDP 正确性 ==")

    verify_overlap_correctness(rank, world_size, device)

    if rank == 0:
        print("\n== 三种方案性能对比 ==")

    benchmark_all_three(rank, world_size, device)
    cleanup()


if __name__ == "__main__":
    main()
