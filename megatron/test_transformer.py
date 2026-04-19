"""
Transformer 集成验证
====================

验证 TP GPTModel 的 forward/backward 与单卡实现的数值一致性。

启动:
    torchrun --nproc_per_node=2 test_transformer.py
    torchrun --nproc_per_node=4 test_transformer.py

验证策略:
  1. 在 rank-0 构建一个完整的单卡 GPT 模型
  2. 将权重按 TP 规则切分并广播到各 rank
  3. 在单卡模型上跑 forward/backward 得到 ground truth
  4. 在 TP 模型上跑 forward/backward
  5. 比较 loss / 隐状态 / 梯度
"""

import sys
import math
import traceback
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from common.process_group import ParallelContext
from common.utils import divide, get_partition_range
from model.config import ModelConfig
from model.norms import RMSNorm
from model.rope import RotaryEmbedding, apply_rotary_pos_emb
from model.transformer import GPTModel
from tensor_parallel import vocab_parallel_cross_entropy


# =====================================================================
# 工具
# =====================================================================

def rank0_print(*args, **kwargs):
    if dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


def broadcast_tensor(t, src=0):
    if dist.get_rank() != src:
        t = torch.empty_like(t)
    dist.broadcast(t, src=src)
    return t


def seed_everything(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_close(name, tp_val, ref_val, atol=1e-4, rtol=1e-3):
    if tp_val is None and ref_val is None:
        return True
    if tp_val is None or ref_val is None:
        rank0_print(f"    {name}: one is None — FAIL")
        return False
    tp_f = tp_val.float().detach()
    ref_f = ref_val.float().detach()
    if tp_f.shape != ref_f.shape:
        rank0_print(f"    {name}: shape mismatch {tp_f.shape} vs {ref_f.shape} — FAIL")
        return False
    diff = (tp_f - ref_f).abs()
    max_d = diff.max().item()
    mean_d = diff.mean().item()
    ok = torch.allclose(tp_f, ref_f, atol=atol, rtol=rtol)
    status = "PASS" if ok else "FAIL"
    rank0_print(f"    {name}: max_diff={max_d:.2e}  mean_diff={mean_d:.2e} — {status}")
    return ok


@dataclass
class TestResult:
    name: str
    passed: bool
    error: str = ""

@dataclass
class TestSuite:
    results: List[TestResult] = field(default_factory=list)
    def add(self, name, passed, error=""):
        self.results.append(TestResult(name, passed, error))
    def summary(self):
        rank0_print(f"\n{'='*64}")
        rank0_print("  Transformer 集成测试汇总")
        rank0_print(f"{'='*64}")
        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)
        for r in self.results:
            icon = "✓" if r.passed else "✗"
            rank0_print(f"  {icon}  {r.name}")
            if r.error:
                rank0_print(f"       {r.error}")
        rank0_print(f"\n  {passed}/{total} 通过")
        rank0_print(f"{'='*64}")
        return passed == total


# =====================================================================
# 单卡参考模型 (不使用 TP)
# =====================================================================

class RefAttention(nn.Module):
    """单卡 Multi-Head Attention (参考实现)。"""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, device="cuda")
        self.k_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False, device="cuda")
        self.v_proj = nn.Linear(config.hidden_size, config.num_kv_heads * config.head_dim, bias=False, device="cuda")
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False, device="cuda")
        self.num_kv_heads = config.num_kv_heads
        self.num_kv_groups = config.num_kv_groups
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.max_seq_len)

    def forward(self, x, attention_mask=None):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rotary_emb(S, device=x.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=(attention_mask is None))
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(attn_out)


class RefFFN(nn.Module):
    """单卡 SwiGLU FFN (参考实现)。"""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False, device="cuda")
        self.up_proj = nn.Linear(config.hidden_size, config.ffn_hidden_size, bias=False, device="cuda")
        self.down_proj = nn.Linear(config.ffn_hidden_size, config.hidden_size, bias=False, device="cuda")

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RefTransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.self_attn = RefAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn = RefFFN(config)

    def forward(self, x, attention_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), attention_mask)
        x = x + self.ffn(self.post_attention_layernorm(x))
        return x


class RefGPTModel(nn.Module):
    """单卡完整 GPT 模型 (参考实现)。"""
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size, device="cuda")
        self.layers = nn.ModuleList([RefTransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        # tied lm_head
        self.lm_head_weight = self.embedding.weight  # tied

    def forward(self, input_ids, labels=None):
        h = self.embedding(input_ids)
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        logits = F.linear(h, self.lm_head_weight)
        result = {"logits": logits}
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                reduction="mean",
            )
            result["loss"] = loss
        return result


# =====================================================================
# 权重同步: 从 RefModel 到 TPModel
# =====================================================================

def sync_weights_ref_to_tp(ref_model: RefGPTModel, tp_model: GPTModel,
                           config: ModelConfig, tp_ctx: ParallelContext):
    """将单卡参考模型的权重按 TP 规则切分后加载到 TP 模型中。

    这是验证框架的核心: 确保两个模型的初始权重完全一致。
    """
    tp_rank = tp_ctx.get_tp_rank()
    tp_size = tp_ctx.get_tp_world_size()

    # ── Embedding ──
    v_start, v_end = get_partition_range(config.vocab_size, tp_rank, tp_size)
    full_emb = broadcast_tensor(ref_model.embedding.weight.data.clone())
    tp_model.embedding.weight.data.copy_(full_emb[v_start:v_end])

    # ── 每一层 ──
    heads_per_tp = divide(config.num_attention_heads, tp_size)
    kv_heads_per_tp = divide(config.num_kv_heads, tp_size)
    q_dim_per_tp = heads_per_tp * config.head_dim
    kv_dim_per_tp = kv_heads_per_tp * config.head_dim
    ffn_per_tp = divide(config.ffn_hidden_size, tp_size)

    for i in range(config.num_layers):
        ref_layer = ref_model.layers[i]
        tp_layer = tp_model.layers[i]

        # -- LayerNorms (完整复制) --
        ln1_w = broadcast_tensor(ref_layer.input_layernorm.weight.data.clone())
        tp_layer.input_layernorm.weight.data.copy_(ln1_w)
        ln2_w = broadcast_tensor(ref_layer.post_attention_layernorm.weight.data.clone())
        tp_layer.post_attention_layernorm.weight.data.copy_(ln2_w)

        # -- Q proj (列并行: 按 head 切输出维度) --
        q_full = broadcast_tensor(ref_layer.self_attn.q_proj.weight.data.clone())
        q_start = tp_rank * q_dim_per_tp
        q_end = q_start + q_dim_per_tp
        tp_layer.self_attn.q_proj.weight.data.copy_(q_full[q_start:q_end, :])

        # -- K proj --
        k_full = broadcast_tensor(ref_layer.self_attn.k_proj.weight.data.clone())
        kv_start = tp_rank * kv_dim_per_tp
        kv_end = kv_start + kv_dim_per_tp
        tp_layer.self_attn.k_proj.weight.data.copy_(k_full[kv_start:kv_end, :])

        # -- V proj --
        v_full = broadcast_tensor(ref_layer.self_attn.v_proj.weight.data.clone())
        tp_layer.self_attn.v_proj.weight.data.copy_(v_full[kv_start:kv_end, :])

        # -- O proj (行并行: 按输入维度切 dim=1) --
        o_full = broadcast_tensor(ref_layer.self_attn.o_proj.weight.data.clone())
        tp_layer.self_attn.o_proj.weight.data.copy_(o_full[:, q_start:q_end])

        # -- FFN gate_proj (列并行) --
        gate_full = broadcast_tensor(ref_layer.ffn.gate_proj.weight.data.clone())
        ffn_start = tp_rank * ffn_per_tp
        ffn_end = ffn_start + ffn_per_tp
        tp_layer.ffn.gate_proj.weight.data.copy_(gate_full[ffn_start:ffn_end, :])

        # -- FFN up_proj (列并行) --
        up_full = broadcast_tensor(ref_layer.ffn.up_proj.weight.data.clone())
        tp_layer.ffn.up_proj.weight.data.copy_(up_full[ffn_start:ffn_end, :])

        # -- FFN down_proj (行并行) --
        down_full = broadcast_tensor(ref_layer.ffn.down_proj.weight.data.clone())
        tp_layer.ffn.down_proj.weight.data.copy_(down_full[:, ffn_start:ffn_end])

    # ── Final Norm ──
    fn_w = broadcast_tensor(ref_model.final_norm.weight.data.clone())
    tp_model.final_norm.weight.data.copy_(fn_w)

    # LMHead 权重已通过 embedding 绑定


# =====================================================================
# 测试用例
# =====================================================================

def test_single_layer_forward(tp_ctx: ParallelContext, suite: TestSuite):
    """验证单层 TransformerBlock 的 forward 输出。"""
    test_name = "Single Layer Forward"
    rank0_print(f"\n[TEST] {test_name}")

    config = ModelConfig.debug_small()
    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()
    config.validate_tp(tp_size)

    B, S = 2, 16

    try:
        seed_everything(42)
        # 构建参考模型 (单层)
        config_1layer = ModelConfig.debug_small()
        config_1layer.num_layers = 1
        ref_model = RefGPTModel(config_1layer)

        # 构建 TP 模型
        tp_model = GPTModel(config_1layer, tp_ctx)

        # 同步权重
        sync_weights_ref_to_tp(ref_model, tp_model, config_1layer, tp_ctx)

        # 输入
        input_ids = torch.randint(0, config_1layer.vocab_size, (B, S), device="cuda")
        input_ids = broadcast_tensor(input_ids)

        # forward
        ref_model.eval()
        tp_model.eval()

        with torch.no_grad():
            ref_out = ref_model(input_ids)
            tp_out = tp_model(input_ids)

        # TP logits 是分片的，需要 gather
        all_logits = [torch.zeros_like(tp_out["logits"]) for _ in range(tp_size)]
        dist.all_gather(all_logits, tp_out["logits"].contiguous(), group=tp_ctx.get_tp_group())
        tp_logits_full = torch.cat(all_logits, dim=-1)

        ok = check_close(f"{test_name} logits", tp_logits_full, ref_out["logits"], atol=1e-3, rtol=1e-2)
        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


def test_full_model_loss(tp_ctx: ParallelContext, suite: TestSuite):
    """验证完整模型的 loss 一致性。"""
    test_name = "Full Model Loss"
    rank0_print(f"\n[TEST] {test_name}")

    config = ModelConfig.debug_small()
    tp_size = tp_ctx.get_tp_world_size()
    config.validate_tp(tp_size)

    B, S = 2, 32

    try:
        seed_everything(100)
        ref_model = RefGPTModel(config)
        tp_model = GPTModel(config, tp_ctx)
        sync_weights_ref_to_tp(ref_model, tp_model, config, tp_ctx)

        input_ids = torch.randint(0, config.vocab_size, (B, S), device="cuda")
        labels = input_ids.clone()
        input_ids = broadcast_tensor(input_ids)
        labels = broadcast_tensor(labels)

        ref_model.eval()
        tp_model.eval()

        with torch.no_grad():
            ref_out = ref_model(input_ids, labels=labels)
            tp_out = tp_model(input_ids, labels=labels)

        ok = check_close(f"{test_name} loss", tp_out["loss"].unsqueeze(0), ref_out["loss"].unsqueeze(0),
                         atol=1e-3, rtol=1e-2)
        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


def test_backward_grad_consistency(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 backward 梯度一致性。"""
    test_name = "Backward Gradient Consistency"
    rank0_print(f"\n[TEST] {test_name}")

    config = ModelConfig.debug_small()
    tp_size = tp_ctx.get_tp_world_size()
    tp_rank = tp_ctx.get_tp_rank()
    config.validate_tp(tp_size)

    B, S = 2, 16

    try:
        seed_everything(200)
        ref_model = RefGPTModel(config)
        tp_model = GPTModel(config, tp_ctx)
        sync_weights_ref_to_tp(ref_model, tp_model, config, tp_ctx)

        input_ids = torch.randint(0, config.vocab_size, (B, S), device="cuda")
        labels = input_ids.clone()
        input_ids = broadcast_tensor(input_ids)
        labels = broadcast_tensor(labels)

        # ref backward
        ref_model.train()
        ref_out = ref_model(input_ids, labels=labels)
        ref_out["loss"].backward()

        # tp backward
        tp_model.train()
        tp_out = tp_model(input_ids, labels=labels)
        tp_out["loss"].backward()

        all_ok = True

        # 检查每一层的 LayerNorm 梯度 (replicated, 应完全一致)
        for i in range(config.num_layers):
            ref_ln_grad = broadcast_tensor(
                ref_model.layers[i].input_layernorm.weight.grad.clone()
            )
            tp_ln_grad = tp_model.layers[i].input_layernorm.weight.grad

            ok = check_close(f"layer_{i} input_ln grad", tp_ln_grad, ref_ln_grad,
                             atol=1e-3, rtol=1e-2)
            all_ok = all_ok and ok

        # 检查 embedding 梯度 (TP 分片)
        v_start, v_end = get_partition_range(config.vocab_size, tp_rank, tp_size)
        ref_emb_grad = broadcast_tensor(ref_model.embedding.weight.grad.clone())
        ok = check_close(
            "embedding grad",
            tp_model.embedding.weight.grad,
            ref_emb_grad[v_start:v_end],
            atol=1e-3, rtol=1e-2,
        )
        all_ok = all_ok and ok

        # 检查第一层 Q proj 梯度 (TP 分片)
        q_full_grad = broadcast_tensor(ref_model.layers[0].self_attn.q_proj.weight.grad.clone())
        heads_per_tp = divide(config.num_attention_heads, tp_size)
        q_start = tp_rank * heads_per_tp * config.head_dim
        q_end = q_start + heads_per_tp * config.head_dim
        ok = check_close(
            "layer_0 q_proj grad",
            tp_model.layers[0].self_attn.q_proj.weight.grad,
            q_full_grad[q_start:q_end, :],
            atol=1e-3, rtol=1e-2,
        )
        all_ok = all_ok and ok

        # 检查第一层 FFN gate_proj 梯度
        gate_full_grad = broadcast_tensor(ref_model.layers[0].ffn.gate_proj.weight.grad.clone())
        ffn_per_tp = divide(config.ffn_hidden_size, tp_size)
        ffn_start = tp_rank * ffn_per_tp
        ffn_end = ffn_start + ffn_per_tp
        ok = check_close(
            "layer_0 gate_proj grad",
            tp_model.layers[0].ffn.gate_proj.weight.grad,
            gate_full_grad[ffn_start:ffn_end, :],
            atol=1e-3, rtol=1e-2,
        )
        all_ok = all_ok and ok

        suite.add(test_name, all_ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


def test_training_step(tp_ctx: ParallelContext, suite: TestSuite):
    """验证完整的训练步: forward → loss → backward → optimizer step。"""
    test_name = "Full Training Step"
    rank0_print(f"\n[TEST] {test_name}")

    config = ModelConfig.debug_small()
    tp_size = tp_ctx.get_tp_world_size()
    config.validate_tp(tp_size)

    B, S = 2, 16

    try:
        seed_everything(300)
        tp_model = GPTModel(config, tp_ctx)
        optimizer = torch.optim.AdamW(tp_model.parameters(), lr=1e-3)

        input_ids = torch.randint(0, config.vocab_size, (B, S), device="cuda")
        input_ids = broadcast_tensor(input_ids)
        labels = input_ids.clone()

        tp_model.train()

        # Step 1
        outputs_1 = tp_model(input_ids, labels=labels)
        loss_1 = outputs_1["loss"]
        loss_1.backward()
        optimizer.step()
        optimizer.zero_grad()

        # Step 2 (loss 应该变化)
        outputs_2 = tp_model(input_ids, labels=labels)
        loss_2 = outputs_2["loss"]

        rank0_print(f"    loss_step1={loss_1.item():.4f}  loss_step2={loss_2.item():.4f}")

        # 验证 loss 是有限数且两步不完全相同 (参数已更新)
        ok = (
            torch.isfinite(loss_1) and
            torch.isfinite(loss_2) and
            abs(loss_1.item() - loss_2.item()) > 1e-6
        )
        status = "PASS" if ok else "FAIL"
        rank0_print(f"    训练步可行性: {status}")

        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


def test_gqa_model(tp_ctx: ParallelContext, suite: TestSuite):
    """验证 GQA 模式 (num_kv_heads < num_attention_heads)。"""
    test_name = "GQA Model"
    rank0_print(f"\n[TEST] {test_name}")

    tp_size = tp_ctx.get_tp_world_size()

    # GQA 配置: 4 个 Q head, 2 个 KV head → group_size=2
    # 需要 num_kv_heads >= tp_size
    if tp_size > 2:
        rank0_print(f"    SKIP: tp_size={tp_size} > num_kv_heads=2")
        suite.add(test_name, True, "skipped (tp_size > num_kv_heads)")
        return

    config = ModelConfig(
        vocab_size=256,
        hidden_size=64,
        num_layers=1,
        num_attention_heads=4,
        num_kv_heads=2,       # GQA
        ffn_hidden_size=128,
        max_seq_len=64,
    )
    config.validate_tp(tp_size)
    tp_rank = tp_ctx.get_tp_rank()

    B, S = 2, 16

    try:
        seed_everything(400)
        ref_model = RefGPTModel(config)
        tp_model = GPTModel(config, tp_ctx)
        sync_weights_ref_to_tp(ref_model, tp_model, config, tp_ctx)

        input_ids = torch.randint(0, config.vocab_size, (B, S), device="cuda")
        labels = input_ids.clone()
        input_ids = broadcast_tensor(input_ids)
        labels = broadcast_tensor(labels)

        ref_model.eval()
        tp_model.eval()

        with torch.no_grad():
            ref_out = ref_model(input_ids, labels=labels)
            tp_out = tp_model(input_ids, labels=labels)

        ok = check_close(f"{test_name} loss",
                         tp_out["loss"].unsqueeze(0),
                         ref_out["loss"].unsqueeze(0),
                         atol=1e-3, rtol=1e-2)
        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


def test_multi_step_convergence(tp_ctx: ParallelContext, suite: TestSuite):
    """验证多步训练 loss 单调下降趋势。"""
    test_name = "Multi-Step Convergence"
    rank0_print(f"\n[TEST] {test_name}")

    config = ModelConfig.debug_small()
    tp_size = tp_ctx.get_tp_world_size()
    config.validate_tp(tp_size)

    B, S = 4, 32
    num_steps = 20

    try:
        seed_everything(500)
        tp_model = GPTModel(config, tp_ctx)
        optimizer = torch.optim.AdamW(tp_model.parameters(), lr=1e-3)

        # 固定训练数据 (过拟合测试)
        input_ids = torch.randint(0, config.vocab_size, (B, S), device="cuda")
        input_ids = broadcast_tensor(input_ids)
        labels = input_ids.clone()

        tp_model.train()
        losses = []

        for step in range(num_steps):
            optimizer.zero_grad()
            out = tp_model(input_ids, labels=labels)
            loss = out["loss"]
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        rank0_print(f"    loss trajectory: {losses[0]:.3f} → {losses[-1]:.3f}")

        # 验证 loss 整体下降
        ok = losses[-1] < losses[0] * 0.95  # 至少下降 5%
        status = "PASS" if ok else "FAIL"
        rank0_print(f"    收敛性: {status}")

        suite.add(test_name, ok)

    except Exception as e:
        suite.add(test_name, False, str(e))
        rank0_print(f"    ERROR: {e}")
        traceback.print_exc()


# =====================================================================
# 主入口
# =====================================================================

def main():
    ParallelContext.init_distributed(backend="nccl")
    world_size = dist.get_world_size()
    tp_ctx = ParallelContext(dp_size=1, pp_size=1, cp_size=1, tp_size=world_size)

    rank0_print(f"\nTransformer 集成验证: {world_size} GPUs")
    rank0_print(f"PyTorch {torch.__version__}")

    suite = TestSuite()

    test_single_layer_forward(tp_ctx, suite)
    test_full_model_loss(tp_ctx, suite)
    test_backward_grad_consistency(tp_ctx, suite)
    test_training_step(tp_ctx, suite)
    test_gqa_model(tp_ctx, suite)
    test_multi_step_convergence(tp_ctx, suite)

    dist.barrier()
    all_pass = suite.summary()

    dist.destroy_process_group()
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
