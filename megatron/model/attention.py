"""
Tensor Parallel Multi-Head Attention
=====================================

支持:
  - Multi-Head Attention (MHA): num_kv_heads == num_attention_heads
  - Grouped Query Attention (GQA): num_kv_heads < num_attention_heads

TP 切分策略 (Megatron 风格):
  ┌──────────────────────────────────────────────────────┐
  │  输入 h (每个 rank 上相同)                              │
  │      │                                                │
  │  ColumnParallel    ColumnParallel    ColumnParallel   │
  │   Q_proj (h→h)     K_proj (h→kv)    V_proj (h→kv)   │
  │      │                  │                │            │
  │  各 rank 仅持有 num_heads/tp 个 Q head                  │
  │  各 rank 仅持有 num_kv_heads/tp 个 KV head              │
  │      │                  │                │            │
  │      └──── Attention (本地计算) ──────────┘            │
  │                    │                                  │
  │             RowParallel O_proj (h→h)                  │
  │          (input_is_parallel=True, all-reduce)         │
  │                    │                                  │
  │              输出 h (每个 rank 上相同)                   │
  └──────────────────────────────────────────────────────┘

通信开销: 仅 O_proj 的 all-reduce (1 次)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig
from model.rope import RotaryEmbedding, apply_rotary_pos_emb
from common.process_group import ParallelContext
from common.utils import divide
from tensor_parallel import ColumnParallelLinear, RowParallelLinear


class TPAttention(nn.Module):
    """Tensor Parallel Multi-Head / Grouped-Query Attention。"""

    def __init__(self, config: ModelConfig, tp_ctx: ParallelContext, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = config.num_kv_groups  # Q_heads / KV_heads

        tp_size = tp_ctx.get_tp_world_size()
        self.num_heads_per_tp = divide(self.num_heads, tp_size)
        self.num_kv_heads_per_tp = divide(self.num_kv_heads, tp_size)

        self.q_size = self.num_heads * self.head_dim        # = hidden_size
        self.kv_size = self.num_kv_heads * self.head_dim    # ≤ hidden_size (GQA)

        self.scaling = 1.0 / math.sqrt(self.head_dim)

        # ── Q / K / V 投影 (列并行: 按 head 切分输出) ──
        self.q_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.q_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )
        self.k_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.kv_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )
        self.v_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.kv_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )

        # ── 输出投影 (行并行: 接收切分输入, all-reduce 输出) ──
        self.o_proj = RowParallelLinear(
            input_size=self.q_size,
            output_size=self.hidden_size,
            tp_ctx=tp_ctx,
            input_is_parallel=True,
            params_dtype=config.params_dtype,
            use_bias=False,
        )

        # ── RoPE ──
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
        )

        self.attn_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor,       # (B, S, H)
        attention_mask: torch.Tensor = None,  # (B, 1, S, S) 或 None
    ) -> torch.Tensor:
        B, S, _ = hidden_states.shape

        # ── 投影 ──
        q = self.q_proj(hidden_states)  # (B, S, num_heads_per_tp * head_dim)
        k = self.k_proj(hidden_states)  # (B, S, num_kv_heads_per_tp * head_dim)
        v = self.v_proj(hidden_states)  # (B, S, num_kv_heads_per_tp * head_dim)

        # ── reshape 为 (B, num_heads_local, S, head_dim) ──
        q = q.view(B, S, self.num_heads_per_tp, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_kv_heads_per_tp, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads_per_tp, self.head_dim).transpose(1, 2)

        # ── RoPE ──
        cos, sin = self.rotary_emb(S, device=hidden_states.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # ── GQA: 扩展 KV heads 以匹配 Q heads ──
        if self.num_kv_groups > 1:
            # (B, kv_heads_per_tp, S, D) → (B, q_heads_per_tp, S, D)
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # ── Scaled Dot-Product Attention ──
        # 使用 PyTorch 2.0+ 的 SDPA (自动选择 FlashAttention / Memory-Efficient)
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=self.config.dropout if self.training else 0.0,
            is_causal=(attention_mask is None),  # 无显式 mask 时使用 causal
        )
        # attn_output: (B, num_heads_per_tp, S, head_dim)

        # ── 合并 heads ──
        attn_output = attn_output.transpose(1, 2).contiguous()  # (B, S, heads_per_tp, D)
        attn_output = attn_output.view(B, S, self.num_heads_per_tp * self.head_dim)

        # ── 输出投影 (all-reduce) ──
        output = self.o_proj(attn_output)  # (B, S, H)
        return output
