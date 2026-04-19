"""
模型配置
========
LLaMA 风格 decoder-only Transformer 的超参数定义。

设计说明:
  - 默认值为小规模 debug 配置（约 45M 参数）
  - 所有需要被 tp_size 整除的维度在 build 时校验
  - 提供几个预设配置的工厂方法
"""

from dataclasses import dataclass
import torch


@dataclass
class ModelConfig:
    # ── 词表与嵌入 ──
    vocab_size: int = 32000
    hidden_size: int = 256
    max_seq_len: int = 512

    # ── Transformer 层 ──
    num_layers: int = 4
    num_attention_heads: int = 8         # Q 头数
    num_kv_heads: int = 8               # KV 头数 (= num_attention_heads → MHA; < → GQA)

    # ── FFN ──
    ffn_hidden_size: int = 512          # SwiGLU 中间维度（通常 ≈ 8/3 * hidden_size 对齐到 256）
    ffn_act: str = "silu"               # 激活函数: silu / gelu

    # ── 正则 ──
    dropout: float = 0.0
    norm_eps: float = 1e-5

    # ── 精度 ──
    params_dtype: torch.dtype = torch.float32

    # ── 权重绑定 ──
    tie_word_embeddings: bool = True     # embedding 与 lm_head 共享权重

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        """每个 KV head 服务多少个 Q head (GQA)。"""
        return self.num_attention_heads // self.num_kv_heads

    def validate_tp(self, tp_size: int):
        """校验所有 TP 相关的整除约束。"""
        assert self.hidden_size % tp_size == 0, (
            f"hidden_size({self.hidden_size}) must be divisible by tp_size({tp_size})"
        )
        assert self.num_attention_heads % tp_size == 0, (
            f"num_attention_heads({self.num_attention_heads}) must be divisible by tp_size({tp_size})"
        )
        assert self.num_kv_heads % tp_size == 0, (
            f"num_kv_heads({self.num_kv_heads}) must be divisible by tp_size({tp_size})"
        )
        assert self.ffn_hidden_size % tp_size == 0, (
            f"ffn_hidden_size({self.ffn_hidden_size}) must be divisible by tp_size({tp_size})"
        )

    # ── 预设工厂方法 ──

    @classmethod
    def debug_small(cls) -> "ModelConfig":
        """极小配置，用于快速调试（~1.6M 参数）。"""
        return cls(
            vocab_size=1024,
            hidden_size=64,
            num_layers=2,
            num_attention_heads=4,
            num_kv_heads=4,
            ffn_hidden_size=128,
            max_seq_len=128,
        )

    @classmethod
    def small_45m(cls) -> "ModelConfig":
        """45M 参数配置。"""
        return cls(
            vocab_size=32000,
            hidden_size=256,
            num_layers=4,
            num_attention_heads=8,
            num_kv_heads=8,
            ffn_hidden_size=512,
            max_seq_len=512,
        )

    @classmethod
    def medium_350m(cls) -> "ModelConfig":
        """350M 参数配置。"""
        return cls(
            vocab_size=32000,
            hidden_size=1024,
            num_layers=24,
            num_attention_heads=16,
            num_kv_heads=16,
            ffn_hidden_size=2816,
            max_seq_len=2048,
        )
