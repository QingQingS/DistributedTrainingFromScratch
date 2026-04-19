"""
Rotary Position Embedding (RoPE)
================================
实现旋转位置编码，LLaMA / GPT-NeoX 风格。

RoPE 不参与 TP 切分 — 它只依赖 head_dim 和位置索引，
每个 rank 上独立计算即可（因为各 rank 处理不同的 head，
但 head_dim 和 position 是一样的）。
"""

import torch
import torch.nn as nn
import math


class RotaryEmbedding(nn.Module):
    """预计算 RoPE 的 cos/sin 缓存，支持动态扩展序列长度。"""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        base: float = 10000.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.base = base
        self.max_seq_len = max_seq_len

        # 预计算频率
        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # 预计算 cos/sin 缓存
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        self.max_seq_len = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)  # (seq_len, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
        cos_cached = emb.cos()
        sin_cached = emb.sin()
        self.register_buffer("cos_cached", cos_cached, persistent=False)
        self.register_buffer("sin_cached", sin_cached, persistent=False)

    def forward(self, seq_len: int, device: torch.device):
        """返回 (cos, sin), 每个 shape = (seq_len, head_dim)"""
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:seq_len].to(device),
            self.sin_cached[:seq_len].to(device),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将最后一维的前半和后半交叉取负。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
):
    """对 Q 和 K 应用 RoPE。

    Args:
        q: (B, num_heads_local, S, head_dim)
        k: (B, num_kv_heads_local, S, head_dim)
        cos: (S, head_dim)
        sin: (S, head_dim)

    Returns:
        (q_rotated, k_rotated), shape 不变。
    """
    # 扩展 cos/sin 到 (1, 1, S, head_dim) 以便广播
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, S, D)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q_rotated = q * cos + _rotate_half(q) * sin
    k_rotated = k * cos + _rotate_half(k) * sin
    return q_rotated, k_rotated
