"""
Tensor Parallel GPT Model
==========================

LLaMA 风格 decoder-only Transformer，完整集成 TP 切分。

整体架构:
  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │  input_ids ──→ VocabParallelEmbedding ──→ h                 │
  │                                                              │
  │  for each layer:                                             │
  │    ┌─────────────────────────────────────────────┐           │
  │    │  h_norm = RMSNorm(h)                        │           │
  │    │  h = h + TPAttention(h_norm)    ← 1× AR     │           │
  │    │  h_norm = RMSNorm(h)                        │           │
  │    │  h = h + TPSwiGLUFFN(h_norm)    ← 1× AR     │           │
  │    └─────────────────────────────────────────────┘           │
  │                                                              │
  │  h = RMSNorm(h)                                             │
  │  logits = LMHead(h)  ← 分片 logits (vocab/tp)               │
  │                                                              │
  │  loss = VocabParallelCrossEntropy(logits, targets)           │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘

每个 Transformer 层恰好 2 次 all-reduce:
  - Attention 输出投影 (RowParallel)
  - FFN 下投影 (RowParallel)

AR = All-Reduce
"""

import torch
import torch.nn as nn
from typing import Optional

from model.config import ModelConfig
from model.norms import RMSNorm
from model.attention import TPAttention
from model.ffn import TPSwiGLUFFN, TPMergedSwiGLUFFN
from common.process_group import ParallelContext
from tensor_parallel import (
    VocabParallelEmbedding,
    LMHead,
    vocab_parallel_cross_entropy,
)


class TransformerBlock(nn.Module):
    """单个 Transformer 层: Pre-Norm + Attention + FFN。

    数据流:
        h → RMSNorm → TPAttention → +residual → RMSNorm → TPFFN → +residual → h'
    """

    def __init__(
        self,
        config: ModelConfig,
        tp_ctx: ParallelContext,
        layer_idx: int = 0,
        use_merged_ffn: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx

        # ── Pre-Norm for Attention ──
        self.input_layernorm = RMSNorm(
            config.hidden_size, eps=config.norm_eps, params_dtype=config.params_dtype
        )

        # ── Tensor Parallel Attention ──
        self.self_attn = TPAttention(config, tp_ctx, layer_idx=layer_idx)

        # ── Pre-Norm for FFN ──
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.norm_eps, params_dtype=config.params_dtype
        )

        # ── Tensor Parallel FFN ──
        if use_merged_ffn:
            self.ffn = TPMergedSwiGLUFFN(config, tp_ctx)
        else:
            self.ffn = TPSwiGLUFFN(config, tp_ctx)

        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # ── Attention Block ──
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask=attention_mask)
        hidden_states = self.dropout(hidden_states)
        hidden_states = residual + hidden_states

        # ── FFN Block ──
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.ffn(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class GPTModel(nn.Module):
    """
    完整的 GPT / LLaMA 风格模型，集成 Tensor Parallelism。

    参数分布:
      - VocabParallelEmbedding: 词表按 vocab 维切分
      - 每层 Attention:
          Q/K/V → ColumnParallel (按 head 切分)
          O     → RowParallel    (all-reduce)
      - 每层 FFN:
          gate/up → ColumnParallel (按 ffn_hidden 切分)
          down    → RowParallel    (all-reduce)
      - RMSNorm: 不切分, 每个 rank 完整副本
      - LMHead: 与 Embedding 权重绑定, 列并行投影
    """

    def __init__(
        self,
        config: ModelConfig,
        tp_ctx: ParallelContext,
        use_merged_ffn: bool = False,
    ):
        super().__init__()
        self.config = config
        self.tp_ctx = tp_ctx

        # 校验 TP 约束
        config.validate_tp(tp_ctx.get_tp_world_size())

        # ── 词嵌入 (词表并行) ──
        self.embedding = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tp_ctx=tp_ctx,
            params_dtype=config.params_dtype,
        )

        # ── Transformer 层 ──
        self.layers = nn.ModuleList([
            TransformerBlock(
                config=config,
                tp_ctx=tp_ctx,
                layer_idx=i,
                use_merged_ffn=use_merged_ffn,
            )
            for i in range(config.num_layers)
        ])

        # ── 最终归一化 ──
        self.final_norm = RMSNorm(
            config.hidden_size, eps=config.norm_eps, params_dtype=config.params_dtype
        )

        # ── LM Head (权重绑定) ──
        if config.tie_word_embeddings:
            self.lm_head = LMHead(
                vocabparallel=self.embedding,
                tp_ctx=tp_ctx,
            )
        else:
            # 独立的输出投影, 也做列并行
            from tensor_parallel import ColumnParallelLinear
            self.lm_head = ColumnParallelLinear(
                input_size=config.hidden_size,
                output_size=config.vocab_size,
                tp_ctx=tp_ctx,
                params_dtype=config.params_dtype,
                gather_output=False,
                use_bias=False,
            )

        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

        # 初始化后打印模型信息
        self._print_model_info()

    def _print_model_info(self):
        """打印模型参数统计（仅 rank 0）。"""
        import torch.distributed as dist
        if dist.get_rank() == 0:
            total_params = sum(p.numel() for p in self.parameters())
            tp_size = self.tp_ctx.get_tp_world_size()
            # 粗略估算全局参数量（TP 切分的参数 × tp_size + 未切分的参数）
            tp_params = 0
            replicated_params = 0
            for name, p in self.named_parameters():
                if hasattr(p, "tensor_model_parallel") and p.tensor_model_parallel:
                    tp_params += p.numel()
                else:
                    replicated_params += p.numel()

            estimated_global = tp_params * tp_size + replicated_params
            print(f"{'='*60}")
            print(f"  GPTModel 参数统计")
            print(f"  TP size: {tp_size}")
            print(f"  本 rank 参数量: {total_params:,}")
            print(f"    TP 切分参数: {tp_params:,}")
            print(f"    复制参数: {replicated_params:,}")
            print(f"  估算全局参数量: {estimated_global:,}")
            print(f"{'='*60}", flush=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            input_ids: (B, S) — token ids
            attention_mask: (B, 1, S, S) 或 None (默认 causal)
            labels: (B, S) — 目标 token ids (用于计算 loss)

        Returns:
            dict with:
              - 'logits': (B, S, vocab_per_tp) — 分片 logits
              - 'loss': scalar — 仅在 labels 不为 None 时返回
        """
        # ── Embedding ──
        hidden_states = self.embedding(input_ids)  # (B, S, H)
        hidden_states = self.dropout(hidden_states)

        # ── Transformer Layers ──
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask=attention_mask)

        # ── Final Norm ──
        hidden_states = self.final_norm(hidden_states)  # (B, S, H)

        # ── LM Head ──
        logits = self.lm_head(hidden_states)  # (B, S, vocab/tp)

        result = {"logits": logits}

        # ── Loss ──
        if labels is not None:
            # 语言模型的标准做法: 用 logits[:-1] 预测 labels[1:]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            # 使用词表并行交叉熵
            loss_per_token = vocab_parallel_cross_entropy(
                shift_logits, shift_labels,
                self.config.vocab_size, self.tp_ctx,
            )
            # 平均 loss (忽略 padding, 这里简单取全局平均)
            loss = loss_per_token.mean()
            result["loss"] = loss

        return result

    def get_num_params(self, non_embedding: bool = False) -> int:
        """统计本 rank 的参数量。"""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embedding.weight.numel()
        return n_params
