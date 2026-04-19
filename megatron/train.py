"""
Tensor Parallel 训练脚本
========================

启动:
    torchrun --nproc_per_node=2 train.py
    torchrun --nproc_per_node=4 train.py --config medium

功能:
  - 模拟训练: 随机数据 + 完整 forward/backward
  - 梯度裁剪 (TP-aware)
  - 学习率 warmup + cosine decay
  - 训练日志打印

注意: 这里使用随机数据进行演示。实际训练请替换为真实的 DataLoader。
"""

import os
import sys
import time
import math
import argparse
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.distributed as dist

from common.process_group import ParallelContext
from model.config import ModelConfig
from model.transformer import GPTModel


# =====================================================================
# 工具函数
# =====================================================================

def rank0_print(*args, **kwargs):
    if dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


@contextmanager
def timer(name: str):
    """简单的计时器上下文管理器。"""
    start = time.time()
    yield
    elapsed = time.time() - start
    rank0_print(f"  [{name}] {elapsed:.3f}s")


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Warmup + Cosine Decay 学习率调度。"""
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def clip_grad_norm_tp(model: nn.Module, max_norm: float, tp_group) -> float:
    """TP-aware 梯度裁剪。

    TP 切分参数的梯度在各 rank 上不同（各自只有一个分片），
    但 replicated 参数的梯度在各 rank 上相同。
    计算全局梯度范数时需要将 TP 参数的范数平方跨 rank 求和。
    """
    tp_grad_norm_sq = torch.tensor(0.0, device="cuda")
    replicated_grad_norm_sq = torch.tensor(0.0, device="cuda")

    for param in model.parameters():
        if param.grad is None:
            continue
        grad_norm_sq = param.grad.float().pow(2).sum()
        if hasattr(param, "tensor_model_parallel") and param.tensor_model_parallel:
            tp_grad_norm_sq += grad_norm_sq
        else:
            replicated_grad_norm_sq += grad_norm_sq

    # TP 参数的范数需要跨 rank 求和
    dist.all_reduce(tp_grad_norm_sq, group=tp_group)

    total_norm = (tp_grad_norm_sq + replicated_grad_norm_sq).sqrt().item()

    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + 1e-6)
        for param in model.parameters():
            if param.grad is not None:
                param.grad.mul_(clip_coef)

    return total_norm


class RandomDataLoader:
    """随机数据生成器，模拟训练数据。"""

    def __init__(self, vocab_size: int, seq_len: int, batch_size: int, num_batches: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.num_batches = num_batches

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            input_ids = torch.randint(
                0, self.vocab_size, (self.batch_size, self.seq_len),
                device="cuda",
            )
            # labels = input_ids (自回归: 预测下一个 token)
            yield input_ids, input_ids


# =====================================================================
# 训练配置
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="TP Training")
    parser.add_argument("--config", type=str, default="small",
                        choices=["debug", "small", "medium"],
                        help="Model config preset")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "bfloat16"])
    parser.add_argument("--merged_ffn", action="store_true",
                        help="Use merged gate+up FFN")
    return parser.parse_args()


# =====================================================================
# 主训练循环
# =====================================================================

def main():
    args = parse_args()

    # ── 初始化分布式 ──
    ParallelContext.init_distributed(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    tp_size = world_size

    rank0_print(f"\n{'='*60}")
    rank0_print(f"  Tensor Parallel Training")
    rank0_print(f"  GPUs: {world_size}, TP size: {tp_size}")
    rank0_print(f"  Config: {args.config}")
    rank0_print(f"{'='*60}\n")

    tp_ctx = ParallelContext(dp_size=1, pp_size=1, cp_size=1, tp_size=tp_size)

    # ── 模型配置 ──
    if args.config == "debug":
        config = ModelConfig.debug_small()
    elif args.config == "small":
        config = ModelConfig.small_45m()
    elif args.config == "medium":
        config = ModelConfig.medium_350m()
    else:
        config = ModelConfig()

    # 覆盖序列长度
    config.max_seq_len = args.seq_len

    # 精度
    if args.dtype == "bfloat16":
        config.params_dtype = torch.bfloat16

    rank0_print(f"Model Config: {config}\n")

    # ── 构建模型 ──
    with timer("Model init"):
        model = GPTModel(
            config=config,
            tp_ctx=tp_ctx,
            use_merged_ffn=args.merged_ffn,
        )

    # ── 优化器 ──
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.max_lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    # ── 数据 ──
    dataloader = RandomDataLoader(
        vocab_size=config.vocab_size,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_batches=args.max_steps * args.grad_accum_steps,
    )

    # ── 训练 ──
    rank0_print(f"\n开始训练: {args.max_steps} steps, "
                f"batch_size={args.batch_size}, seq_len={args.seq_len}, "
                f"grad_accum={args.grad_accum_steps}\n")

    model.train()
    step = 0
    running_loss = 0.0
    tokens_processed = 0
    start_time = time.time()

    data_iter = iter(dataloader)

    for step in range(1, args.max_steps + 1):
        # 学习率调度
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad()

        # 梯度累积
        accum_loss = 0.0
        for micro_step in range(args.grad_accum_steps):
            input_ids, labels = next(data_iter)

            # 确保所有 rank 使用相同的输入
            dist.broadcast(input_ids, src=0)
            dist.broadcast(labels, src=0)

            # forward
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"] / args.grad_accum_steps

            # backward
            loss.backward()
            accum_loss += loss.item()

        # 梯度裁剪
        grad_norm = clip_grad_norm_tp(model, args.max_grad_norm, tp_ctx.get_tp_group())

        # 更新权重
        optimizer.step()

        # 统计
        running_loss += accum_loss
        tokens_per_step = args.batch_size * args.seq_len * args.grad_accum_steps
        tokens_processed += tokens_per_step

        # 日志
        if step % args.log_interval == 0:
            avg_loss = running_loss / args.log_interval
            elapsed = time.time() - start_time
            tokens_per_sec = tokens_processed / elapsed
            gpu_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)

            rank0_print(
                f"step {step:5d}/{args.max_steps} | "
                f"loss {avg_loss:.4f} | "
                f"lr {lr:.2e} | "
                f"grad_norm {grad_norm:.3f} | "
                f"tokens/s {tokens_per_sec:.0f} | "
                f"GPU mem {gpu_mem:.2f} GB"
            )
            running_loss = 0.0

    # ── 完成 ──
    total_time = time.time() - start_time
    rank0_print(f"\n训练完成: {args.max_steps} steps in {total_time:.1f}s")
    rank0_print(f"平均吞吐: {tokens_processed / total_time:.0f} tokens/s")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
