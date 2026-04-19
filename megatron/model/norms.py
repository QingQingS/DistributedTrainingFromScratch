"""
RMSNorm
=======
LLaMA / Gemma 风格的 RMS 归一化。

不参与 TP 切分 — 每个 rank 持有完整的 gamma 参数，
因为输入（隐状态）在 TP rank 间是相同的（复制的）。
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization.

    RMSNorm(x) = x / RMS(x) * gamma
    其中 RMS(x) = sqrt( mean(x^2) + eps )
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        params_dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(
            torch.ones(hidden_size, device=torch.cuda.current_device(), dtype=params_dtype)
        )

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # 在 float32 下计算 RMS 以保持数值精度
        orig_dtype = x.dtype
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * rms).to(orig_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._norm(x) * self.weight
