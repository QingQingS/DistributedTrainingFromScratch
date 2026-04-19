"""
Tensor Parallel Feed-Forward Network (SwiGLU)
==============================================

LLaMA 风格的 SwiGLU FFN:
    FFN(x) = down_proj( silu(gate_proj(x)) ⊙ up_proj(x) )

TP 切分策略:
  ┌──────────────────────────────────────────────────┐
  │  输入 h (每个 rank 上相同)                          │
  │      ├───────────────┐                             │
  │  ColumnParallel   ColumnParallel                  │
  │   gate_proj        up_proj                        │
  │   (h→ffn)          (h→ffn)                        │
  │      │                 │                           │
  │   SiLU(·)             │                           │
  │      │                 │                           │
  │      └─── element-wise multiply ──┘               │
  │                 │                                  │
  │          RowParallel down_proj                     │
  │          (ffn→h, all-reduce)                      │
  │                 │                                  │
  │          输出 h (每个 rank 上相同)                   │
  └──────────────────────────────────────────────────┘

通信开销: 仅 down_proj 的 all-reduce (1 次)

注意: gate_proj 和 up_proj 可以合并为一个 ColumnParallelLinear
      (output_size = 2 * ffn_hidden)，然后 split，节省一次 kernel launch。
      这里为了清晰分开实现，实际生产中建议合并。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import ModelConfig
from common.process_group import ParallelContext
from tensor_parallel import ColumnParallelLinear, RowParallelLinear


class TPSwiGLUFFN(nn.Module):
    """Tensor Parallel SwiGLU Feed-Forward Network。"""

    def __init__(self, config: ModelConfig, tp_ctx: ParallelContext):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.ffn_hidden_size = config.ffn_hidden_size

        # ── Gate 投影 (列并行) ──
        self.gate_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.ffn_hidden_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )

        # ── Up 投影 (列并行) ──
        self.up_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=self.ffn_hidden_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )

        # ── Down 投影 (行并行: 接收切分输入, all-reduce 输出) ──
        self.down_proj = RowParallelLinear(
            input_size=self.ffn_hidden_size,
            output_size=self.hidden_size,
            tp_ctx=tp_ctx,
            input_is_parallel=True,
            params_dtype=config.params_dtype,
            use_bias=False,
        )

        # 激活函数
        if config.ffn_act == "silu":
            self.act_fn = F.silu
        elif config.ffn_act == "gelu":
            self.act_fn = F.gelu
        else:
            raise ValueError(f"Unsupported activation: {config.ffn_act}")

        self.ffn_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, S, hidden_size) — 每个 rank 上相同

        Returns:
            (B, S, hidden_size) — 每个 rank 上相同 (经过 all-reduce)
        """
        # gate 和 up 各自独立做列并行投影
        gate = self.act_fn(self.gate_proj(x))  # (B, S, ffn_hidden/tp)
        up = self.up_proj(x)                   # (B, S, ffn_hidden/tp)

        # element-wise 乘法 (在切分维度上，各 rank 独立)
        hidden = gate * up                     # (B, S, ffn_hidden/tp)

        # 行并行投影 + all-reduce
        output = self.down_proj(hidden)        # (B, S, hidden_size)
        output = self.ffn_dropout(output)

        return output


class TPMergedSwiGLUFFN(nn.Module):
    """优化版本: gate_proj 和 up_proj 合并为单个 ColumnParallelLinear。

    合并后 output_size = 2 * ffn_hidden_size，
    减少一次 kernel launch 和一次 backward all-reduce。
    """

    def __init__(self, config: ModelConfig, tp_ctx: ParallelContext):
        super().__init__()

        self.hidden_size = config.hidden_size
        self.ffn_hidden_size = config.ffn_hidden_size

        # 合并的 gate+up 投影
        self.gate_up_proj = ColumnParallelLinear(
            input_size=self.hidden_size,
            output_size=2 * self.ffn_hidden_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
            gather_output=False,
            use_bias=False,
        )

        self.down_proj = RowParallelLinear(
            input_size=self.ffn_hidden_size,
            output_size=self.hidden_size,
            tp_ctx=tp_ctx,
            input_is_parallel=True,
            params_dtype=config.params_dtype,
            use_bias=False,
        )

        if config.ffn_act == "silu":
            self.act_fn = F.silu
        elif config.ffn_act == "gelu":
            self.act_fn = F.gelu
        else:
            raise ValueError(f"Unsupported activation: {config.ffn_act}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up_proj(x)         # (B, S, 2 * ffn_hidden/tp)
        gate, up = gate_up.chunk(2, dim=-1)    # 各 (B, S, ffn_hidden/tp)
        hidden = self.act_fn(gate) * up
        return self.down_proj(hidden)
