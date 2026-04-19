"""
Tensor Parallelism 数值正确性验证框架
=====================================

启动方式 (以 2 卡为例):
    torchrun --nproc_per_node=2 test_tp_verify.py
    torchrun --nproc_per_node=4 test_tp_verify.py

核心思路:
    1. 在 rank-0 上用标准 PyTorch 单卡组件计算 forward / backward 作为 ground truth
    2. 将完整权重按 TP 规则切分后广播到各 rank
    3. 各 rank 用 TP 模块计算 forward / backward
    4. 比较 TP 结果与 ground truth 的数值误差

依赖: torch >= 2.0, NCCL backend, N 张 GPU (N = tp_size)
"""

import os
import sys
import math
import traceback
from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# ── 项目内模块 ──
from common.process_group import ParallelContext
from common.utils import get_partition_range, divide
from core.tensor_parallel import (
    VocabParallelEmbedding,
    ColumnParallelLinear,
    ColumnParallelLinearFunction,
    RowParallelLinear,
    LMHead,
    VocabParallelCrossEntropyFunction,
    vocab_parallel_cross_entropy,
)


# =====================================================================
# 工具函数
# =====================================================================

def rank0_print(*args, **kwargs):
    if dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


def broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """从 src rank 广播 tensor 到所有 rank。"""
    if dist.get_rank() != src:
        tensor = torch.empty_like(tensor)
    dist.broadcast(tensor, src=src)
    return tensor


def seed_everything(seed: int = 42):
    """确保所有 rank 使用相同随机种子生成 ground truth 数据。"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_close(
    name: str,
    tp_tensor: torch.Tensor,
    ref_tensor: torch.Tensor,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> bool:
    """比较两个 tensor 并打印诊断信息。"""
    if tp_tensor is None and ref_tensor is None:
        rank0_print(f"    {name}: both None — SKIP")
        return True
    if tp_tensor is None or ref_tensor is None:
        rank0_print(f"    {name}: one is None — FAIL")
        return False

    tp_flat = tp_tensor.float().detach()
    ref_flat = ref_tensor.float().detach()

    if tp_flat.shape != ref_flat.shape:
        rank0_print(
            f"    {name}: shape mismatch tp={tp_flat.shape} ref={ref_flat.shape} — FAIL"
        )
        return False

    abs_diff = (tp_flat - ref_flat).abs()
    max_diff = abs_diff.max().item()
    mean_diff = abs_diff.mean().item()
    passed = torch.allclose(tp_flat, ref_flat, atol=atol, rtol=rtol)

    status = "PASS" if passed else "FAIL"
    rank0_print(
        f"    {name}: max_diff={max_diff:.2e}  mean_diff={mean_diff:.2e} — {status}"
    )
    return passed


# =====================================================================
# 测试结果收集
# =====================================================================

@dataclass
class TestResult:
    name: str
    passed: bool
    error: str = ""


@dataclass
class TestSuite:
    results: List[TestResult] = field(default_factory=list)

    def add(self, name: str, passed: bool, error: str = ""):
        self.results.append(TestResult(name, passed, error))

    def summary(self):
        rank0_print("\n" + "=" * 64)
        rank0_print("  测试汇总")
        rank0_print("=" * 64)
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        for r in self.results:
            icon = "✓" if r.passed else "✗"
            rank0_print(f"  {icon}  {r.name}")
            if r.error:
                rank0_print(f"       {r.error}")
        rank0_print(f"\n  {passed}/{total} 通过")
        rank0_print("=" * 64)
        return passed == total


# =====================================================================
# Test 1: VocabParallelEmbedding
# =====================================================================

def test_vocab_parallel_embedding(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 VocabParallelEmbedding forward/backward 与单卡 nn.Embedding 一致。"""
    test_name = "VocabParallelEmbedding"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()
    tp_group = tp_ctx.get_tp_group()

    vocab_size = 128
    embed_dim = 32
    batch, seq = 4, 8

    try:
        # ---- ground truth (rank 0 构建) ----
        seed_everything(42)
        full_weight = torch.randn(vocab_size, embed_dim, device="cuda")
        input_ids = torch.randint(0, vocab_size, (batch, seq), device="cuda")

        # 广播保证一致
        full_weight = broadcast_tensor(full_weight)
        input_ids = broadcast_tensor(input_ids)

        # 单卡 baseline
        ref_embed = nn.Embedding(vocab_size, embed_dim, device="cuda")
        ref_embed.weight.data.copy_(full_weight)
        ref_out = ref_embed(input_ids)
        ref_out.sum().backward()
        ref_grad_weight = ref_embed.weight.grad.clone()

        # ---- TP 模块 ----
        start, end = get_partition_range(vocab_size, tp_rank, tp_size)

        def init_from_full(w):
            w.data.copy_(full_weight[start:end, :])

        tp_embed = VocabParallelEmbedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            init_method=init_from_full,
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )

        tp_out = tp_embed(input_ids)
        tp_out.sum().backward()
        tp_grad_weight = tp_embed.weight.grad.clone()

        # ---- 比较 forward ----
        ok_fwd = check_close(f"{test_name} forward", tp_out, ref_out)

        # ---- 比较 backward (仅比对本 rank 的分片) ----
        ok_bwd = check_close(
            f"{test_name} grad_weight[{start}:{end}]",
            tp_grad_weight,
            ref_grad_weight[start:end, :],
        )

        suite.add(test_name, ok_fwd and ok_bwd)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 2: VocabParallelEmbedding — 重复 token id
# =====================================================================

def test_vocab_embedding_duplicate_ids(tp_ctx: ParallelContext, suite: TestSuite):
    """验证同一 token id 重复出现时梯度累加正确。"""
    test_name = "VocabParallelEmbedding (duplicate ids)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    vocab_size = 64
    embed_dim = 16
    device = "cuda"

    try:
        seed_everything(123)
        full_weight = torch.randn(vocab_size, embed_dim, device=device)
        full_weight = broadcast_tensor(full_weight)

        # 构造含大量重复 id 的输入
        input_ids = torch.tensor(
            [[0, 0, 3, 3, 3, 7, 7, 0],
             [1, 1, 1, 5, 5, 5, 2, 2]],
            device=device,
        )
        input_ids = broadcast_tensor(input_ids)

        # baseline
        ref_embed = nn.Embedding(vocab_size, embed_dim, device=device)
        ref_embed.weight.data.copy_(full_weight)
        ref_out = ref_embed(input_ids)
        ref_out.sum().backward()
        ref_grad = ref_embed.weight.grad.clone()

        # TP
        start, end = get_partition_range(vocab_size, tp_rank, tp_size)

        def init_fn(w):
            w.data.copy_(full_weight[start:end, :])

        tp_embed = VocabParallelEmbedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            init_method=init_fn,
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )
        tp_out = tp_embed(input_ids)
        tp_out.sum().backward()

        ok_fwd = check_close(f"{test_name} forward", tp_out, ref_out)
        ok_bwd = check_close(
            f"{test_name} grad_weight",
            tp_embed.weight.grad,
            ref_grad[start:end, :],
        )
        suite.add(test_name, ok_fwd and ok_bwd)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 3: ColumnParallelLinear
# =====================================================================

def test_column_parallel_linear(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 ColumnParallelLinear forward/backward 与单卡 nn.Linear 一致。"""
    test_name = "ColumnParallelLinear"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()
    tp_group = tp_ctx.get_tp_group()

    in_features = 64
    out_features = 32  # 必须能被 tp_size 整除
    batch, seq = 4, 8
    device = "cuda"

    try:
        seed_everything(77)
        full_weight = torch.randn(out_features, in_features, device=device)
        full_bias = torch.randn(out_features, device=device)
        x = torch.randn(batch, seq, in_features, device=device, requires_grad=True)

        full_weight = broadcast_tensor(full_weight)
        full_bias = broadcast_tensor(full_bias)
        x_data = broadcast_tensor(x.data.clone())

        # ---- baseline ----
        x_ref = x_data.clone().requires_grad_(True)
        ref_linear = nn.Linear(in_features, out_features, device=device)
        ref_linear.weight.data.copy_(full_weight)
        ref_linear.bias.data.copy_(full_bias)
        ref_out = ref_linear(x_ref)
        ref_out.sum().backward()

        # ---- TP ----
        out_per_tp = divide(out_features, tp_size)
        w_start = tp_rank * out_per_tp
        w_end = w_start + out_per_tp

        def init_weight(w):
            w.data.copy_(full_weight[w_start:w_end, :])

        tp_linear = ColumnParallelLinear(
            input_size=in_features,
            output_size=out_features,
            params_dtype=torch.float32,
            init_method=init_weight,
            tp_ctx=tp_ctx,
            gather_output=True,   # gather 后应与完整输出一致
        )
        # 手动设置 bias
        tp_linear.bias.data.copy_(full_bias[w_start:w_end])

        x_tp = x_data.clone().requires_grad_(True)
        tp_out = tp_linear(x_tp)
        tp_out.sum().backward()

        # ---- 比较 ----
        ok_fwd = check_close(f"{test_name} forward (gathered)", tp_out, ref_out)
        ok_grad_input = check_close(
            f"{test_name} grad_input", x_tp.grad, x_ref.grad
        )
        ok_grad_weight = check_close(
            f"{test_name} grad_weight",
            tp_linear.weight.grad,
            ref_linear.weight.grad[w_start:w_end, :],
        )
        ok_grad_bias = check_close(
            f"{test_name} grad_bias",
            tp_linear.bias.grad,
            ref_linear.bias.grad[w_start:w_end],
        )

        suite.add(test_name, ok_fwd and ok_grad_input and ok_grad_weight and ok_grad_bias)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 4: ColumnParallelLinear (gather_output=False)
# =====================================================================

def test_column_parallel_linear_no_gather(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 gather_output=False 时，输出是正确的分片。"""
    test_name = "ColumnParallelLinear (no gather)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    in_features = 64
    out_features = 32
    batch, seq = 4, 8
    device = "cuda"

    try:
        seed_everything(88)
        full_weight = torch.randn(out_features, in_features, device=device)
        full_bias = torch.randn(out_features, device=device)
        x_data = torch.randn(batch, seq, in_features, device=device)

        full_weight = broadcast_tensor(full_weight)
        full_bias = broadcast_tensor(full_bias)
        x_data = broadcast_tensor(x_data)

        # baseline: 完整线性层
        ref_linear = nn.Linear(in_features, out_features, device=device)
        ref_linear.weight.data.copy_(full_weight)
        ref_linear.bias.data.copy_(full_bias)
        ref_out = ref_linear(x_data)  # (b, s, out_features)

        # TP
        out_per_tp = divide(out_features, tp_size)
        w_start = tp_rank * out_per_tp
        w_end = w_start + out_per_tp

        def init_weight(w):
            w.data.copy_(full_weight[w_start:w_end, :])

        tp_linear = ColumnParallelLinear(
            input_size=in_features,
            output_size=out_features,
            params_dtype=torch.float32,
            init_method=init_weight,
            tp_ctx=tp_ctx,
            gather_output=False,
        )
        tp_linear.bias.data.copy_(full_bias[w_start:w_end])

        tp_out = tp_linear(x_data)  # (b, s, out_features/tp)

        # 不 gather 时，输出应等于 ref_out 的对应切片
        ref_out_shard = ref_out[..., w_start:w_end]

        ok = check_close(f"{test_name} output shard", tp_out, ref_out_shard)
        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 5: RowParallelLinear (input_is_parallel=True)
# =====================================================================

def test_row_parallel_linear_parallel_input(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 RowParallelLinear (input_is_parallel=True) 的正确性。"""
    test_name = "RowParallelLinear (parallel input)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    in_features = 64
    out_features = 32
    batch, seq = 4, 8
    device = "cuda"

    try:
        seed_everything(99)
        full_weight = torch.randn(out_features, in_features, device=device)
        full_bias = torch.randn(out_features, device=device)
        x_full = torch.randn(batch, seq, in_features, device=device)

        full_weight = broadcast_tensor(full_weight)
        full_bias = broadcast_tensor(full_bias)
        x_full = broadcast_tensor(x_full)

        # baseline
        x_ref = x_full.clone().requires_grad_(True)
        ref_linear = nn.Linear(in_features, out_features, device=device)
        ref_linear.weight.data.copy_(full_weight)
        ref_linear.bias.data.copy_(full_bias)
        ref_out = ref_linear(x_ref)
        ref_out.sum().backward()

        # TP: 行并行，权重按列（输入维度）切分
        in_per_tp = divide(in_features, tp_size)
        col_start = tp_rank * in_per_tp
        col_end = col_start + in_per_tp

        def init_weight(w):
            w.data.copy_(full_weight[:, col_start:col_end])

        tp_linear = RowParallelLinear(
            input_size=in_features,
            output_size=out_features,
            init_method=init_weight,
            input_is_parallel=True,
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )
        tp_linear.bias.data.copy_(full_bias)

        # input_is_parallel=True: 喂入已切好的输入
        x_shard = x_full[..., col_start:col_end].clone().requires_grad_(True)
        tp_out = tp_linear(x_shard)
        tp_out.sum().backward()

        # 比较 forward
        ok_fwd = check_close(f"{test_name} forward", tp_out, ref_out)

        # 比较 grad_input (应是切分的梯度)
        ref_grad_shard = x_ref.grad[..., col_start:col_end]
        ok_grad_input = check_close(
            f"{test_name} grad_input shard", x_shard.grad, ref_grad_shard
        )

        # 比较 grad_weight
        ok_grad_weight = check_close(
            f"{test_name} grad_weight",
            tp_linear.weight.grad,
            ref_linear.weight.grad[:, col_start:col_end],
        )

        suite.add(test_name, ok_fwd and ok_grad_input and ok_grad_weight)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 6: RowParallelLinear (input_is_parallel=False)
# =====================================================================

def test_row_parallel_linear_full_input(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 RowParallelLinear (input_is_parallel=False) 的正确性。"""
    test_name = "RowParallelLinear (full input)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    in_features = 64
    out_features = 32
    batch, seq = 4, 8
    device = "cuda"

    try:
        seed_everything(100)
        full_weight = torch.randn(out_features, in_features, device=device)
        full_bias = torch.randn(out_features, device=device)
        x_full = torch.randn(batch, seq, in_features, device=device)

        full_weight = broadcast_tensor(full_weight)
        full_bias = broadcast_tensor(full_bias)
        x_full = broadcast_tensor(x_full)

        # baseline
        x_ref = x_full.clone().requires_grad_(True)
        ref_linear = nn.Linear(in_features, out_features, device=device)
        ref_linear.weight.data.copy_(full_weight)
        ref_linear.bias.data.copy_(full_bias)
        ref_out = ref_linear(x_ref)
        ref_out.sum().backward()

        # TP
        in_per_tp = divide(in_features, tp_size)
        col_start = tp_rank * in_per_tp
        col_end = col_start + in_per_tp

        def init_weight(w):
            w.data.copy_(full_weight[:, col_start:col_end])

        tp_linear = RowParallelLinear(
            input_size=in_features,
            output_size=out_features,
            init_method=init_weight,
            input_is_parallel=False,  # 输入是完整的
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )
        tp_linear.bias.data.copy_(full_bias)

        x_tp = x_full.clone().requires_grad_(True)
        tp_out = tp_linear(x_tp)
        tp_out.sum().backward()

        ok_fwd = check_close(f"{test_name} forward", tp_out, ref_out)
        ok_grad_input = check_close(
            f"{test_name} grad_input (full)", x_tp.grad, x_ref.grad
        )
        ok_grad_weight = check_close(
            f"{test_name} grad_weight",
            tp_linear.weight.grad,
            ref_linear.weight.grad[:, col_start:col_end],
        )

        suite.add(test_name, ok_fwd and ok_grad_input and ok_grad_weight)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 7: Column→Row Pipeline (Attention / FFN 模式)
# =====================================================================

def test_column_row_pipeline(tp_ctx: ParallelContext, suite: TestSuite):
    """
    验证典型的 Column→Row 串联：
      h' = RowLinear( GeLU( ColumnLinear(h) ) )
    模拟 Transformer FFN 的 TP 切分方式。
    """
    test_name = "Column→Row Pipeline (FFN)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    hidden = 64
    ffn_hidden = 128  # 4x expansion
    batch, seq = 2, 4
    device = "cuda"

    try:
        seed_everything(200)
        w1_full = torch.randn(ffn_hidden, hidden, device=device)
        b1_full = torch.randn(ffn_hidden, device=device)
        w2_full = torch.randn(hidden, ffn_hidden, device=device)
        b2_full = torch.randn(hidden, device=device)
        x_data = torch.randn(batch, seq, hidden, device=device)

        w1_full = broadcast_tensor(w1_full)
        b1_full = broadcast_tensor(b1_full)
        w2_full = broadcast_tensor(w2_full)
        b2_full = broadcast_tensor(b2_full)
        x_data = broadcast_tensor(x_data)

        # ---- baseline ----
        x_ref = x_data.clone().requires_grad_(True)
        fc1_ref = nn.Linear(hidden, ffn_hidden, device=device)
        fc2_ref = nn.Linear(ffn_hidden, hidden, device=device)
        fc1_ref.weight.data.copy_(w1_full)
        fc1_ref.bias.data.copy_(b1_full)
        fc2_ref.weight.data.copy_(w2_full)
        fc2_ref.bias.data.copy_(b2_full)

        ref_out = fc2_ref(F.gelu(fc1_ref(x_ref)))
        ref_out.sum().backward()

        # ---- TP ----
        col_per_tp = divide(ffn_hidden, tp_size)
        col_start = tp_rank * col_per_tp
        col_end = col_start + col_per_tp

        def init_col(w):
            w.data.copy_(w1_full[col_start:col_end, :])

        tp_fc1 = ColumnParallelLinear(
            input_size=hidden,
            output_size=ffn_hidden,
            params_dtype=torch.float32,
            init_method=init_col,
            tp_ctx=tp_ctx,
            gather_output=False,  # 输出保持切分，直接喂给 RowParallel
        )
        tp_fc1.bias.data.copy_(b1_full[col_start:col_end])

        def init_row(w):
            w.data.copy_(w2_full[:, col_start:col_end])

        tp_fc2 = RowParallelLinear(
            input_size=ffn_hidden,
            output_size=hidden,
            init_method=init_row,
            input_is_parallel=True,  # 接收列并行的切分输出
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )
        tp_fc2.bias.data.copy_(b2_full)

        x_tp = x_data.clone().requires_grad_(True)
        h = tp_fc1(x_tp)           # (b, s, ffn/tp) — 切分的
        h = F.gelu(h)              # element-wise，不影响切分
        tp_out = tp_fc2(h)         # (b, s, hidden)  — all-reduce 后完整输出

        tp_out.sum().backward()

        ok_fwd = check_close(f"{test_name} forward", tp_out, ref_out)
        ok_grad = check_close(f"{test_name} grad_input", x_tp.grad, x_ref.grad)

        suite.add(test_name, ok_fwd and ok_grad)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 8: LMHead (tied embedding weights)
# =====================================================================

def test_lm_head(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 LMHead（权重绑定）的 forward/backward。"""
    test_name = "LMHead (tied weights)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    vocab_size = 128
    hidden = 32
    batch, seq = 2, 4
    device = "cuda"

    try:
        seed_everything(300)
        full_weight = torch.randn(vocab_size, hidden, device=device)
        x_data = torch.randn(batch, seq, hidden, device=device)

        full_weight = broadcast_tensor(full_weight)
        x_data = broadcast_tensor(x_data)

        # baseline: 普通 Linear (无 bias), weight = embedding weight
        x_ref = x_data.clone().requires_grad_(True)
        ref_out = F.linear(x_ref, full_weight)  # (b, s, vocab)
        ref_out.sum().backward()

        # TP
        start, end = get_partition_range(vocab_size, tp_rank, tp_size)

        def init_fn(w):
            w.data.copy_(full_weight[start:end, :])

        tp_embed = VocabParallelEmbedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden,
            init_method=init_fn,
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )

        lm_head = LMHead(vocabparallel=tp_embed, tp_ctx=tp_ctx)

        x_tp = x_data.clone().requires_grad_(True)
        tp_out = lm_head(x_tp)  # (b, s, vocab_per_tp)

        # LMHead 输出是分片的 logits，需要 gather 比较
        tp_out_gathered = torch.zeros(batch, seq, vocab_size, device=device)
        # 手动 all-gather
        all_outs = [torch.zeros_like(tp_out) for _ in range(tp_size)]
        dist.all_gather(all_outs, tp_out.contiguous(), group=tp_ctx.get_tp_group())
        tp_out_full = torch.cat(all_outs, dim=-1)

        tp_out.sum().backward()

        ok_fwd = check_close(f"{test_name} forward (gathered)", tp_out_full, ref_out)
        ok_grad_input = check_close(f"{test_name} grad_input", x_tp.grad, x_ref.grad)

        suite.add(test_name, ok_fwd and ok_grad_input)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 9: VocabParallelCrossEntropy
# =====================================================================

def test_vocab_parallel_cross_entropy(tp_ctx: ParallelContext, suite: TestSuite):
    """验证分布式交叉熵与单卡 F.cross_entropy 一致。"""
    test_name = "VocabParallelCrossEntropy"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()
    tp_group = tp_ctx.get_tp_group()

    vocab_size = 128
    batch, seq = 4, 8
    device = "cuda"

    try:
        seed_everything(400)
        full_logits = torch.randn(batch, seq, vocab_size, device=device)
        targets = torch.randint(0, vocab_size, (batch, seq), device=device)

        full_logits = broadcast_tensor(full_logits)
        targets = broadcast_tensor(targets)

        # ---- baseline ----
        logits_ref = full_logits.clone().requires_grad_(True)
        ref_loss = F.cross_entropy(
            logits_ref.view(-1, vocab_size),
            targets.view(-1),
            reduction="none",
        ).view(batch, seq)
        ref_loss.sum().backward()

        # ---- TP ----
        start, end = get_partition_range(vocab_size, tp_rank, tp_size)
        logits_shard = full_logits[..., start:end].clone().requires_grad_(True)

        tp_loss = vocab_parallel_cross_entropy(
            logits_shard, targets, vocab_size, tp_ctx
        )
        tp_loss.sum().backward()

        ok_loss = check_close(f"{test_name} loss", tp_loss, ref_loss, atol=1e-4, rtol=1e-3)

        # 比较 logits 梯度（仅本分片）
        ok_grad = check_close(
            f"{test_name} grad_logits shard",
            logits_shard.grad,
            logits_ref.grad[..., start:end],
            atol=1e-4,
            rtol=1e-3,
        )

        suite.add(test_name, ok_loss and ok_grad)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 10: VocabParallelCrossEntropy — 边界 target 全在同一 rank
# =====================================================================

def test_cross_entropy_edge_case(tp_ctx: ParallelContext, suite: TestSuite):
    """target 全部落在单个 rank 的分片内，验证其他 rank 梯度归零。"""
    test_name = "VocabParallelCrossEntropy (edge: targets in one shard)"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    vocab_size = 64
    batch, seq = 2, 4
    device = "cuda"

    try:
        seed_everything(500)
        full_logits = torch.randn(batch, seq, vocab_size, device=device)
        full_logits = broadcast_tensor(full_logits)

        # target 全部落在 rank 0 的分片内
        start_0, end_0 = get_partition_range(vocab_size, 0, tp_size)
        targets = torch.randint(start_0, end_0, (batch, seq), device=device)
        targets = broadcast_tensor(targets)

        # baseline
        logits_ref = full_logits.clone().requires_grad_(True)
        ref_loss = F.cross_entropy(
            logits_ref.view(-1, vocab_size),
            targets.view(-1),
            reduction="none",
        ).view(batch, seq)
        ref_loss.sum().backward()

        # TP
        start, end = get_partition_range(vocab_size, tp_rank, tp_size)
        logits_shard = full_logits[..., start:end].clone().requires_grad_(True)

        tp_loss = vocab_parallel_cross_entropy(
            logits_shard, targets, vocab_size, tp_ctx
        )
        tp_loss.sum().backward()

        ok_loss = check_close(f"{test_name} loss", tp_loss, ref_loss, atol=1e-4, rtol=1e-3)
        ok_grad = check_close(
            f"{test_name} grad_logits",
            logits_shard.grad,
            logits_ref.grad[..., start:end],
            atol=1e-4,
            rtol=1e-3,
        )

        suite.add(test_name, ok_loss and ok_grad)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# Test 11: End-to-End (Embedding → LMHead → CrossEntropy)
# =====================================================================

def test_end_to_end(tp_ctx: ParallelContext, suite: TestSuite):
    """端到端验证：Embedding → 线性变换 → LMHead → CrossEntropy"""
    test_name = "End-to-End Pipeline"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()

    vocab_size = 128
    hidden = 32
    batch, seq = 2, 6
    device = "cuda"

    try:
        seed_everything(600)
        emb_weight = torch.randn(vocab_size, hidden, device=device)
        proj_weight = torch.randn(hidden, hidden, device=device)
        proj_bias = torch.randn(hidden, device=device)
        input_ids = torch.randint(0, vocab_size, (batch, seq), device=device)
        targets = torch.randint(0, vocab_size, (batch, seq), device=device)

        emb_weight = broadcast_tensor(emb_weight)
        proj_weight = broadcast_tensor(proj_weight)
        proj_bias = broadcast_tensor(proj_bias)
        input_ids = broadcast_tensor(input_ids)
        targets = broadcast_tensor(targets)

        # ---- baseline ----
        ref_emb = nn.Embedding(vocab_size, hidden, device=device)
        ref_emb.weight.data.copy_(emb_weight)
        ref_proj = nn.Linear(hidden, hidden, device=device)
        ref_proj.weight.data.copy_(proj_weight)
        ref_proj.bias.data.copy_(proj_bias)

        h = ref_emb(input_ids)
        h = ref_proj(h)
        logits = F.linear(h, ref_emb.weight)  # tied weights
        ref_loss = F.cross_entropy(
            logits.view(-1, vocab_size), targets.view(-1), reduction="none"
        ).view(batch, seq)
        ref_loss_scalar = ref_loss.sum()
        ref_loss_scalar.backward()
        ref_emb_grad = ref_emb.weight.grad.clone()

        # ---- TP ----
        v_start, v_end = get_partition_range(vocab_size, tp_rank, tp_size)

        def init_emb(w):
            w.data.copy_(emb_weight[v_start:v_end, :])

        tp_emb = VocabParallelEmbedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden,
            init_method=init_emb,
            tp_ctx=tp_ctx,
            params_dtype=torch.float32,
        )

        # 中间的 projection 用普通 Linear（不做 TP）模拟简单场景
        tp_proj = nn.Linear(hidden, hidden, device=device)
        tp_proj.weight.data.copy_(proj_weight)
        tp_proj.bias.data.copy_(proj_bias)

        lm_head = LMHead(vocabparallel=tp_emb, tp_ctx=tp_ctx)

        h_tp = tp_emb(input_ids)
        h_tp = tp_proj(h_tp)
        logits_shard = lm_head(h_tp)  # (b, s, vocab/tp)

        tp_loss = vocab_parallel_cross_entropy(
            logits_shard, targets, vocab_size, tp_ctx
        )
        tp_loss.sum().backward()

        ok_loss = check_close(f"{test_name} loss", tp_loss, ref_loss, atol=1e-4, rtol=1e-3)
        ok_emb_grad = check_close(
            f"{test_name} emb grad_weight",
            tp_emb.weight.grad,
            ref_emb_grad[v_start:v_end, :],
            atol=1e-3,
            rtol=1e-2,
        )

        suite.add(test_name, ok_loss and ok_emb_grad)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# 主入口
# =====================================================================

def main():
    # 初始化分布式
    ParallelContext.init_distributed(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tp_size = world_size  # 所有 GPU 都用于 TP

    rank0_print(f"启动验证框架: {world_size} GPUs, tp_size={tp_size}")
    rank0_print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")

    tp_ctx = ParallelContext(dp_size=1, pp_size=1, cp_size=1, tp_size=tp_size)
    rank0_print(f"Rank {rank}: {tp_ctx}")

    suite = TestSuite()

    # ---- 运行所有测试 ----
    test_vocab_parallel_embedding(tp_ctx, suite)
    test_vocab_embedding_duplicate_ids(tp_ctx, suite)
    test_column_parallel_linear(tp_ctx, suite)
    test_column_parallel_linear_no_gather(tp_ctx, suite)
    test_row_parallel_linear_parallel_input(tp_ctx, suite)
    test_row_parallel_linear_full_input(tp_ctx, suite)
    test_column_row_pipeline(tp_ctx, suite)
    test_lm_head(tp_ctx, suite)
    test_vocab_parallel_cross_entropy(tp_ctx, suite)
    test_cross_entropy_edge_case(tp_ctx, suite)
    test_end_to_end(tp_ctx, suite)

    dist.barrier()
    all_pass = suite.summary()

    dist.destroy_process_group()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
