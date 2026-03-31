"""
=============================================================
§2.3.2  Bucketed Overlap DDP —— 梯度分桶 + 异步重叠
=============================================================

问题回顾：前两种改进方案的局限
---------------------------------

Flat DDP（合并后一次通信）：
  ✓ 只有 1 次通信调用
  ✗ 必须等所有梯度算完才能通信，无法与计算重叠

Overlap DDP（逐参数异步）：
  ✓ 通信与计算重叠
  ✗ 通信调用数量 = 参数张量数量，每次都有启动开销
  ✗ 每次通信的数据量可能很小（如 bias 只有几十个元素），效率低

本实现的改进：Bucketing（分桶）
--------------------------------
思路：把参数按大小分组（bucket），同一个 bucket 内的参数
梯度全部就绪后，再合并做一次 All-Reduce。

优点：
  ✓ 与计算重叠：一个 bucket 满了就立刻通信，不等全部参数
  ✓ 每次通信数据量适中：避免过多小通信的启动开销
  ✓ 可通过 bucket_size_mb 调节通信粒度（超参数）

时间线示意（假设 3 个 bucket）：
  backward: [bucket3计算][bucket2计算][bucket1计算]
  通信:              [bucket3通信][bucket2通信][bucket1通信]
  通信与计算完全重叠 ↑

分桶策略
--------
按 model.parameters() 的逆序分配参数到 bucket。
原因：backward 从最后一层往第一层计算，
所以最后定义的参数最先拿到梯度（逆序 = 梯度就绪顺序）。

bucket 填充规则：
  - 按逆序遍历参数
  - 当前 bucket 剩余空间足够 → 加入当前 bucket
  - 空间不足 → 关闭当前 bucket，开新 bucket
  - 每个 bucket 至少有 1 个参数（即使单个参数超过 bucket_size_mb）

运行方式：
    torchrun --nproc_per_node=2 ddp_bucketed.py
=============================================================
"""

import os
import math
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.optim as optim


# ─────────────────────────────────────────────────────────────
# 辅助：初始化 / 清理
# ─────────────────────────────────────────────────────────────

def init_process_group():
    dist.init_process_group(backend="nccl")
    rank       = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def cleanup():
    dist.destroy_process_group()


# ─────────────────────────────────────────────────────────────
# Bucket：存储一组参数，等它们的梯度都就绪后一起通信
# ─────────────────────────────────────────────────────────────

class Bucket:
    """
    一个 bucket 存储一组参数。
    当 bucket 内所有参数的梯度都就绪后，触发一次异步 All-Reduce。

    关键字段：
      params         : 属于这个 bucket 的参数列表
      pending_count  : 还有多少参数的梯度尚未就绪
      handle         : 异步 All-Reduce 的 Work 对象（通信完成后才有值）
      flat_grad      : 所有参数梯度拼成的大张量（All-Reduce 的目标）
    """

    def __init__(self, params: list, world_size: int):
        self.params       = params        # 这个 bucket 的参数列表
        self.world_size   = world_size
        self.pending_count = len(params)  # 初始化：每个参数都"未就绪"
        self.handle       = None          # 通信句柄，None 表示尚未发起通信
        self.flat_grad    = None          # 拼接后的梯度张量

        # 预先计算这个 bucket 的总元素数（用于调试/显示）
        self.total_elements = sum(p.numel() for p in params)

    def mark_grad_ready(self) -> bool:
        """
        通知 bucket：又有一个参数的梯度就绪了。
        返回 True 表示这个 bucket 的所有参数梯度都已就绪，可以发起通信。
        返回 False 表示还在等待其他参数。

        每次某个参数的 hook 被触发时调用此方法。
        """
        self.pending_count -= 1
        return self.pending_count == 0  # 全部就绪

    def launch_allreduce(self):
        """
        把本 bucket 内所有参数的梯度拼成一个大张量，
        发起异步 All-Reduce。

        流程：
          1. 把每个参数的 .grad 拼成 flat_grad
          2. 发起异步 all_reduce（SUM）
          3. 存储 handle 供 wait() 使用
        """
        # 收集所有参数的梯度（有些参数可能没有 grad，用零张量占位）
        grads = []
        for p in self.params:
            if p.grad is not None:
                grads.append(p.grad)
            else:
                # 某些参数没有参与计算（如冻结参数），用零代替
                # 确保所有进程的 flat_grad 形状一致（通信必须）
                grads.append(torch.zeros_like(p.data))

        # _flatten_dense_tensors：把 [tensor(a,b), tensor(c), ...] 压成 1D tensor
        self.flat_grad = torch._utils._flatten_dense_tensors(grads)

        # 异步 All-Reduce（SUM）：不等待完成，立刻返回 Work 对象
        self.handle = dist.all_reduce(
            self.flat_grad,
            op=dist.ReduceOp.SUM,
            async_op=True
        )

    def wait_and_writeback(self):
        """
        等待异步 All-Reduce 完成，然后把结果写回各参数的 .grad。

        步骤：
          1. handle.wait()：阻塞直到 All-Reduce 在 GPU 上完成
          2. flat_grad / world_size：把 SUM 转为 AVG
          3. _unflatten_dense_tensors：把 1D 大张量拆回原形状
          4. 逐一写回 param.grad
        """
        if self.handle is None:
            # 这个 bucket 没有发起过通信（全部是冻结参数），跳过
            return

        self.handle.wait()                          # 等待通信完成
        self.flat_grad.div_(self.world_size)        # SUM → AVG

        # 拆分回原来的各个梯度张量
        grads_ref = [p.grad if p.grad is not None
                     else torch.zeros_like(p.data)
                     for p in self.params]
        synced_grads = torch._utils._unflatten_dense_tensors(
            self.flat_grad, grads_ref
        )

        # 写回每个参数的 .grad
        for p, g in zip(self.params, synced_grads):
            if p.grad is not None:   # 冻结参数不写回
                p.grad = g

    def reset(self):
        """为下一次 backward 重置状态"""
        self.pending_count = len(self.params)
        self.handle        = None
        self.flat_grad     = None


# ─────────────────────────────────────────────────────────────
# BucketedDDP：主类
# ─────────────────────────────────────────────────────────────

class BucketedDDP(nn.Module):
    """
    Bucketed + Overlapped DDP 实现。

    公开接口：
      __init__(module, bucket_size_mb)
      forward(*inputs, **kwargs)
      finish_gradient_synchronization()
    """

    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0):
        """
        参数：
          module         : 要并行化的 PyTorch 模型
          bucket_size_mb : 每个 bucket 的大小上限（单位：MB）
                           默认 25 MB，PyTorch 官方 DDP 默认值是 25 MB

        初始化步骤：
          1. 广播 rank 0 的参数给所有进程
          2. 按逆序把参数分配到 bucket
          3. 为每个参数注册 hook
        """
        super().__init__()
        self.module      = module
        self.world_size  = dist.get_world_size()

        # 每个元素 4 字节（float32），转换为元素数量
        # bucket_size_mb * 1024^2 / 4 = 最多容纳多少个 float32 元素
        self.bucket_size_elements = int(bucket_size_mb * 1024 * 1024 / 4)

        # ── 步骤 1：广播初始参数 ────────────────────────────────
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)

        # ── 步骤 2：构建 bucket ─────────────────────────────────
        # 按 model.parameters() 的逆序分配，因为 backward 从最后一层开始计算
        self.buckets: list[Bucket] = self._build_buckets()

        # 建立 param → bucket 的映射，供 hook 快速查找
        self.param_to_bucket: dict = {}
        for bucket in self.buckets:
            for p in bucket.params:
                self.param_to_bucket[p] = bucket

        # ── 步骤 3：注册 hook ───────────────────────────────────
        self._hooks = []
        for param in self.module.parameters():
            if param.requires_grad:
                handle = param.register_post_accumulate_grad_hook(
                    self._make_hook(param)
                )
                self._hooks.append(handle)

        # 打印 bucket 信息（方便理解）
        if dist.get_rank() == 0:
            self._print_bucket_info()

    def _build_buckets(self) -> list:
        """
        按逆序将参数分配到 bucket。

        算法：
          current_bucket_params = []
          current_bucket_size   = 0

          for each param in reversed(list(parameters)):
              if current_bucket_size + param.numel() > bucket_size_elements
                 and current_bucket_params is not empty:
                  → 当前 bucket 满了，关闭它，开新 bucket
              将 param 加入当前 bucket
              更新 current_bucket_size

          关闭最后一个 bucket（可能未满）

        注意：
          - 即使单个参数超过 bucket_size_mb，它也会独占一个 bucket
          - 逆序分配意味着 buckets[0] 是最后定义的参数（backward 最先计算）
        """
        buckets      = []
        cur_params   = []
        cur_elements = 0

        # reversed(list(parameters()))：从最后一层参数开始
        all_params = list(self.module.parameters())

        for param in reversed(all_params):
            param_elements = param.numel()

            # 判断当前 bucket 是否已满
            # 注意：如果 cur_params 为空，无论多大都加进去（避免空 bucket）
            if cur_elements + param_elements > self.bucket_size_elements \
               and len(cur_params) > 0:
                # 当前 bucket 已满，保存并开新 bucket
                buckets.append(Bucket(cur_params, self.world_size))
                cur_params   = []
                cur_elements = 0

            cur_params.append(param)
            cur_elements += param_elements

        # 处理最后一个（可能未满的）bucket
        if cur_params:
            buckets.append(Bucket(cur_params, self.world_size))

        return buckets

    def _make_hook(self, param: torch.Tensor):
        """
        为单个参数创建 hook。

        hook 逻辑：
          1. 找到 param 所在的 bucket
          2. 通知 bucket：这个参数的梯度就绪了
          3. 如果 bucket 所有参数都就绪 → 立刻发起异步 All-Reduce
          4. 返回（不阻塞，backward 继续往前计算）
        """
        def hook(p: torch.Tensor):
            bucket = self.param_to_bucket[p]
            all_ready = bucket.mark_grad_ready()

            if all_ready:
                # 这个 bucket 内所有参数的梯度都算好了，可以通信了
                bucket.launch_allreduce()
                # 注意：launch_allreduce 是异步的，会立刻返回
                # backward 继续计算下一个 bucket 的梯度

        return hook

    def forward(self, *inputs, **kwargs):
        """前向传播，委托给被包装的模块"""
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        """
        等待所有 bucket 的异步 All-Reduce 完成，并把结果写回 .grad。

        必须在 optimizer.step() 之前调用。

        遍历顺序：按 bucket 顺序（即逆参数顺序）逐个等待。
        在理想情况下（通信足够快），每个 bucket 在我们 wait 时
        已经通信完毕，wait() 几乎不耗时。
        """
        for bucket in self.buckets:
            bucket.wait_and_writeback()

        # 为下一次 backward 重置所有 bucket 的状态
        for bucket in self.buckets:
            bucket.reset()

    def remove_hooks(self):
        """清理所有注册的 hook（训练结束时调用）"""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _print_bucket_info(self):
        """打印 bucket 划分信息，方便调试理解"""
        print(f"\n[BucketedDDP] bucket_size={self.bucket_size_elements * 4 / 1024**2:.1f} MB")
        print(f"[BucketedDDP] 共 {len(self.buckets)} 个 bucket：")
        for i, b in enumerate(self.buckets):
            size_mb = b.total_elements * 4 / 1024**2
            names   = [name for name, p in self.module.named_parameters()
                       if any(p is bp for bp in b.params)]
            print(f"  Bucket {i}: {len(b.params)} 个参数，"
                  f"{b.total_elements} 元素，{size_mb:.3f} MB")
            for n in names:
                print(f"    - {n}")
        print()


# ─────────────────────────────────────────────────────────────
# 测试模型（比 ToyModel 有更多参数张量，更能体现分桶效果）
# ─────────────────────────────────────────────────────────────

class SmallTransformerBlock(nn.Module):
    """
    简化的 Transformer Block，有多个线性层，适合演示分桶。
    包含：LayerNorm、多头注意力的 Q/K/V/O 投影、FFN 的两个线性层。
    """
    def __init__(self, d_model=256, n_heads=4, ffn_dim=512):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # 模拟 MHA（简化：用独立线性层代替）
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)

        # FFN
        self.ffn1 = nn.Linear(d_model, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, d_model)
        self.act  = nn.GELU()

    def forward(self, x):
        # 简化：不做真正的注意力，只走线性层
        normed = self.norm1(x)
        q = self.wq(normed)
        k = self.wk(normed)
        v = self.wv(normed)
        attn_out = self.wo(q + k + v)       # 极简"注意力"
        x = x + attn_out

        normed2  = self.norm2(x)
        ffn_out  = self.ffn2(self.act(self.ffn1(normed2)))
        x = x + ffn_out
        return x


class SmallLM(nn.Module):
    """堆叠几个 Transformer Block 的小语言模型"""
    def __init__(self, vocab=1000, d_model=256, n_layers=3, ffn_dim=512):
        super().__init__()
        self.embed  = nn.Embedding(vocab, d_model)
        self.blocks = nn.Sequential(*[
            SmallTransformerBlock(d_model, ffn_dim=ffn_dim)
            for _ in range(n_layers)
        ])
        self.head   = nn.Linear(d_model, vocab)

    def forward(self, x):
        x = self.embed(x)
        x = self.blocks(x)
        return self.head(x)


# ─────────────────────────────────────────────────────────────
# 验证正确性
# ─────────────────────────────────────────────────────────────

class NaiveDDP(nn.Module):
    """用于正确性对比的参考实现"""
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.ws     = dist.get_world_size()
        for p in self.module.parameters():
            dist.broadcast(p.data, src=0)

    def forward(self, *a, **kw):
        return self.module(*a, **kw)

    def sync_gradients(self):
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= self.ws


def verify_correctness(rank, world_size, device):
    """
    验证：BucketedDDP 与 NaiveDDP 训练结果完全一致。

    策略：相同初始权重、相同数据、相同步数，最终权重应一致。
    """
    TOTAL   = 64
    SEQ_LEN = 16
    VOCAB   = 100
    D_MODEL = 64
    STEPS   = 4
    LR      = 0.01

    torch.manual_seed(42)
    full_data = torch.randint(0, VOCAB, (TOTAL, SEQ_LEN))

    criterion = nn.CrossEntropyLoss()
    per_rank  = TOTAL // world_size
    data      = full_data[rank*per_rank:(rank+1)*per_rank].to(device)

    weights = {}
    for label, use_bucketed in [("naive", False), ("bucketed", True)]:
        torch.manual_seed(0)

        if use_bucketed:
            base = SmallLM(vocab=VOCAB, d_model=D_MODEL, n_layers=2).to(device)
            # 用很小的 bucket_size_mb，确保有多个 bucket（测试更全面）
            ddp  = BucketedDDP(base, bucket_size_mb=0.05)
        else:
            base = SmallLM(vocab=VOCAB, d_model=D_MODEL, n_layers=2).to(device)
            ddp  = NaiveDDP(base)

        opt = optim.SGD(base.parameters(), lr=LR)

        for _ in range(STEPS):
            opt.zero_grad()
            logits = base(data)                      # (B, T, V)
            loss   = criterion(
                logits.view(-1, VOCAB), data.view(-1)
            )
            loss.backward()

            if use_bucketed:
                ddp.finish_gradient_synchronization()
            else:
                ddp.sync_gradients()

            opt.step()

        if use_bucketed:
            ddp.remove_hooks()

        weights[label] = {k: v.clone() for k, v in base.state_dict().items()}

    if rank == 0:
        print("\n[BucketedDDP 正确性验证]")
        all_pass = True
        for name in weights["naive"]:
            diff = (weights["naive"][name] - weights["bucketed"][name]).abs().max().item()
            ok   = diff < 1e-4
            all_pass = all_pass and ok
            status = "✓" if ok else "✗"
            print(f"  {name:40s}  最大差值: {diff:.2e}  {status}")
        print(f"\n  总结: {'全部通过 ✓' if all_pass else '存在差异，请检查 ✗'}\n")


# ─────────────────────────────────────────────────────────────
# 性能基准：不同 bucket_size_mb 的影响
# ─────────────────────────────────────────────────────────────

def benchmark_bucket_sizes(rank, world_size, device,
                           num_steps=20, batch_size=8, seq_len=32):
    """
    测量不同 bucket_size_mb 下的训练速度。

    理论上：
      - bucket_size_mb 太小 → bucket 数量多 → 通信调用次数多，开销大
      - bucket_size_mb 太大 → 相当于 Flat DDP，无法充分重叠
      - 存在最优点（通常在 10~100 MB 之间，取决于模型和网络）

    通信时间的测量：
      对于 Bucketed DDP，通信已经与 backward 重叠，
      finish_gradient_synchronization() 的耗时是"剩余等待时间"，
      即通信还没完成时的额外等待。理想情况下接近 0。
    """
    VOCAB   = 1000
    D_MODEL = 256

    criterion = nn.CrossEntropyLoss()

    # 测试不同 bucket 大小，以及对比 Naïve DDP
    configs = [
        ("Naïve DDP",    None),    # None 表示用 NaiveDDP
        ("Bucket 0.1MB", 0.1),
        ("Bucket 1MB",   1.0),
        ("Bucket 5MB",   5.0),
        ("Bucket 25MB",  25.0),    # PyTorch 默认值
        ("Bucket ∞MB",   9999.0),  # 超大 bucket ≈ Flat DDP
    ]

    results = {}

    for label, bucket_mb in configs:
        torch.manual_seed(0)
        base = SmallLM(vocab=VOCAB, d_model=D_MODEL, n_layers=3).to(device)

        if bucket_mb is None:
            ddp         = NaiveDDP(base)
            is_bucketed = False
        else:
            ddp         = BucketedDDP(base, bucket_size_mb=bucket_mb)
            is_bucketed = True

        opt = optim.SGD(base.parameters(), lr=0.01)

        total_times = []
        sync_times  = []

        # 预热
        for _ in range(3):
            data   = torch.randint(0, VOCAB, (batch_size, seq_len), device=device)
            opt.zero_grad()
            logits = base(data)
            loss   = criterion(logits.view(-1, VOCAB), data.view(-1))
            loss.backward()
            if is_bucketed:
                ddp.finish_gradient_synchronization()
            else:
                ddp.sync_gradients()
            opt.step()

        # 正式测量
        for _ in range(num_steps):
            data = torch.randint(0, VOCAB, (batch_size, seq_len), device=device)

            ev_total_s = torch.cuda.Event(enable_timing=True)
            ev_total_e = torch.cuda.Event(enable_timing=True)
            ev_sync_s  = torch.cuda.Event(enable_timing=True)
            ev_sync_e  = torch.cuda.Event(enable_timing=True)

            ev_total_s.record()
            opt.zero_grad()
            logits = base(data)
            loss   = criterion(logits.view(-1, VOCAB), data.view(-1))
            loss.backward()

            ev_sync_s.record()
            if is_bucketed:
                ddp.finish_gradient_synchronization()
            else:
                ddp.sync_gradients()
            ev_sync_e.record()

            opt.step()
            ev_total_e.record()

            torch.cuda.synchronize()
            total_times.append(ev_total_s.elapsed_time(ev_total_e))
            sync_times.append(ev_sync_s.elapsed_time(ev_sync_e))

        results[label] = {
            "avg_total": sum(total_times) / len(total_times),
            "avg_sync":  sum(sync_times)  / len(sync_times),
        }

        if is_bucketed:
            ddp.remove_hooks()

    if rank == 0:
        print("\n" + "="*70)
        print(f"{'配置':<18} {'总时间(ms)':<14} {'同步等待(ms)':<15} "
              f"{'同步占比':<12} {'相对 Naïve 加速'}")
        print("-"*70)
        naive_total = results["Naïve DDP"]["avg_total"]
        for label, r in results.items():
            speedup = naive_total / r["avg_total"]
            print(f"{label:<18} {r['avg_total']:<14.2f} {r['avg_sync']:<15.2f} "
                  f"{r['avg_sync']/r['avg_total']*100:<12.1f}%"
                  f"{speedup:.2f}x")
        print("="*70)
        print("\n说明：'同步等待' 对 Bucketed DDP 是 finish_gradient_synchronization() 耗时，")
        print("      即通信已重叠后的剩余等待时间（越小越好）。")


# ─────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────

def main():
    rank, world_size, local_rank = init_process_group()
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        print("=" * 60)
        print("  Bucketed Overlap DDP 演示")
        print("=" * 60)

    # 1. 正确性验证
    if rank == 0:
        print("\n── 步骤 1：正确性验证 ──")
    verify_correctness(rank, world_size, device)

    # 2. 不同 bucket 大小的性能对比
    if rank == 0:
        print("── 步骤 2：不同 bucket_size_mb 的性能对比 ──")
    benchmark_bucket_sizes(rank, world_size, device)

    cleanup()


if __name__ == "__main__":
    main()


#----------------------------
import torch
import torch.distributed as dist
from typing import List

class Bucket:
    def __init__(self, params: List[torch.nn.Parameter]):
        self.params = params
        self.count = len(params)
        self.handle = None
        
        # 1. 计算总大小并创建扁平化的 Buffer
        total_size = sum(p.numel() for p in params)
        self.buffer = torch.zeros(total_size, dtype=params[0].dtype, device=params[0].device)
        
        # 2. 将参数的 .grad 重定向到 Buffer 的切片上 (View)
        offset = 0
        for p in params:
            p.grad = self.buffer[offset : offset + p.numel()].view(p.shape)
            offset += p.numel()

    def reset(self):
        """每一轮迭代开始前重置计数器"""
        self.count = len(self.params)
        self.handle = None
        self.buffer.zero_()

class BucketReducer:
    def __init__(self, model, bucket_size_mb=25):
        self.model = model
        self.buckets = []
        self._build_buckets(bucket_size_mb)
        self._register_hooks()

    def _build_buckets(self, bucket_size_mb):
        """根据顺序和大小划分参数到桶里"""
        current_bucket_params = []
        current_size_bytes = 0
        max_bytes = bucket_size_mb * 1024 * 1024

        # 逆序遍历参数（因为反向传播是从后往前的）
        for p in reversed(list(self.model.parameters())):
            if not p.requires_grad:
                continue
            
            p_bytes = p.numel() * p.element_size()
            current_bucket_params.append(p)
            current_size_bytes += p_bytes

            if current_size_bytes >= max_bytes:
                self.buckets.append(Bucket(current_bucket_params))
                current_bucket_params = []
                current_size_bytes = 0
        
        if current_bucket_params:
            self.buckets.append(Bucket(current_bucket_params))

    def _register_hooks(self):
        """为每个参数注册 Hook"""
        for bucket in self.buckets:
            # 必须使用闭包捕获当前的 bucket
            def create_hook(b):
                def hook(*unused):
                    b.count -= 1
                    if b.count == 0:
                        # 整个桶的参数梯度都准备好了，发起异步通信
                        b.handle = dist.all_reduce(b.buffer, op=dist.ReduceOp.AVG, async_op=True)
                return hook
            
            for p in bucket.params:
                p.register_post_accumulate_grad_hook(create_hook(bucket))

    def synchronize(self):
        """在 optimizer.step() 之前调用，确保所有桶都传完了"""
        for b in self.buckets:
            if b.handle is not None:
                b.handle.wait()
            b.reset() # 为下一轮做准备

# --- 使用示例 ---
# reducer = BucketReducer(model, bucket_size_mb=25)
# loss.backward()
# reducer.synchronize()  # 这里的 wait 是必须的
# optimizer.step()
#---------------------------------------------