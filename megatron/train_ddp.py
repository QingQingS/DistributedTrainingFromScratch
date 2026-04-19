"""
PyTorch 原生 DDP 训练脚本（同参数量对比）
=========================================

目的:
  - 使用与 TP 训练相同的 GPTModel 配置
  - 将 tp_size 固定为 1（不做张量并行切分）
  - 使用 torch.nn.parallel.DistributedDataParallel 做数据并行
  - 作为 TP 训练脚本 train.py 的对照实验

启动示例:
    torchrun --standalone --nproc_per_node=4 train_ddp.py --config small --max_steps 100
    torchrun --standalone --nproc_per_node=4 train_ddp.py --config debug --max_steps 50 --dtype bfloat16
"""

import os
import sys
import time
import math
import argparse
from contextlib import contextmanager, nullcontext

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import ProfilerActivity

# 确保可以导入 core/tensor_parallel.py（与现有项目结构兼容）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CORE_DIR = os.path.join(SCRIPT_DIR, "core")
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)

from common.process_group import ParallelContext
from model.config import ModelConfig
from model.transformer import GPTModel


def rank0_print(*args, **kwargs):
    if dist.get_rank() == 0:
        print(*args, **kwargs, flush=True)


@contextmanager
def timer(name: str):
    start = time.time()
    yield
    elapsed = time.time() - start
    rank0_print(f"  [{name}] {elapsed:.3f}s")


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def parse_args():
    parser = argparse.ArgumentParser(description="Native DDP Training (TP-size=1 baseline)")
    parser.add_argument("--config", type=str, default="small", choices=["debug", "small", "medium"])
    parser.add_argument("--batch_size", type=int, default=4, help="Per-rank batch size")
    parser.add_argument("--seq_len", type=int, default=128)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--warmup_steps", type=int, default=10)
    parser.add_argument("--max_lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--grad_accum_steps", type=int, default=1)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--merged_ffn", action="store_true", help="Use merged gate+up FFN")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--profile", action="store_true",
                        help="Enable torch.profiler and export trace")
    parser.add_argument("--profile_dir", type=str, default="./profiler_traces",
                        help="Directory to store profiler trace files")
    parser.add_argument("--profile_wait", type=int, default=1,
                        help="Profiler schedule wait steps")
    parser.add_argument("--profile_warmup", type=int, default=1,
                        help="Profiler schedule warmup steps")
    parser.add_argument("--profile_active", type=int, default=3,
                        help="Profiler schedule active steps")
    parser.add_argument("--profile_repeat", type=int, default=1,
                        help="Profiler schedule repeat times")
    parser.add_argument("--profile_with_stack", action="store_true",
                        help="Collect Python stack (higher overhead)")
    return parser.parse_args()


def build_profiler(args, rank: int, tag: str):
    if not args.profile:
        return None

    os.makedirs(args.profile_dir, exist_ok=True)
    worker_name = f"{tag}_rank{rank}"
    prof = torch.profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(
            wait=args.profile_wait,
            warmup=args.profile_warmup,
            active=args.profile_active,
            repeat=args.profile_repeat,
        ),
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            args.profile_dir, worker_name=worker_name
        ),
        record_shapes=True,
        profile_memory=True,
        with_stack=args.profile_with_stack,
    )
    return prof


def _build_config(name: str) -> ModelConfig:
    if name == "debug":
        return ModelConfig.debug_small()
    if name == "small":
        return ModelConfig.small_45m()
    if name == "medium":
        return ModelConfig.medium_350m()
    return ModelConfig()


def _make_random_batch(
    *,
    step: int,
    micro_step: int,
    rank: int,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    base_seed: int,
):
    # 每个 rank、每个 step 生成不同随机批次，符合 DDP 数据并行语义
    seed = base_seed + rank * 1000003 + step * 97 + micro_step
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    input_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, seq_len),
        device=device,
        generator=g,
    )
    labels = input_ids
    return input_ids, labels


def main():
    args = parse_args()

    ParallelContext.init_distributed(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)

    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    # DDP 基线: TP size 固定为 1，world_size 全部用于 DP
    tp_ctx = ParallelContext(dp_size=world_size, pp_size=1, cp_size=1, tp_size=1)

    config = _build_config(args.config)
    config.max_seq_len = args.seq_len
    if args.dtype == "bfloat16":
        config.params_dtype = torch.bfloat16

    rank0_print(f"\n{'='*70}")
    rank0_print("  Native PyTorch DDP Baseline")
    rank0_print(f"  world_size={world_size}, tp_size=1, dp_size={world_size}")
    rank0_print(f"  config={args.config}, dtype={args.dtype}")
    rank0_print(f"{'='*70}\n")

    with timer("Model init"):
        model = GPTModel(config=config, tp_ctx=tp_ctx, use_merged_ffn=args.merged_ffn).to(device)

    local_param_count = sum(p.numel() for p in model.parameters())
    rank0_print(
        f"DDP 参数统计: per-rank={local_param_count:,} (global unique params 与 per-rank 相同, 仅做副本同步)"
    )

    ddp_model = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
    )

    optimizer = torch.optim.AdamW(
        ddp_model.parameters(),
        lr=args.max_lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    ddp_model.train()
    profiler = build_profiler(args, rank, tag="ddp_train")
    profiler_ctx = profiler if profiler is not None else nullcontext()
    running_loss = 0.0
    global_tokens = 0
    start_time = time.time()

    rank0_print(
        f"开始训练: steps={args.max_steps}, per-rank batch={args.batch_size}, "
        f"global batch={args.batch_size * world_size}, seq_len={args.seq_len}, "
        f"grad_accum={args.grad_accum_steps}\n"
    )

    with profiler_ctx:
        for step in range(1, args.max_steps + 1):
            lr = get_lr(step, args.warmup_steps, args.max_steps, args.max_lr, args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            accum_loss_local = 0.0
            for micro_step in range(args.grad_accum_steps):
                input_ids, labels = _make_random_batch(
                    step=step,
                    micro_step=micro_step,
                    rank=rank,
                    vocab_size=config.vocab_size,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    device=device,
                    base_seed=args.seed,
                )

                outputs = ddp_model(input_ids=input_ids, labels=labels)
                loss = outputs["loss"] / args.grad_accum_steps
                loss.backward()
                accum_loss_local += loss.detach().float().item()

            grad_norm = nn.utils.clip_grad_norm_(ddp_model.parameters(), args.max_grad_norm)
            optimizer.step()

            # 统计全局平均 loss
            loss_tensor = torch.tensor(accum_loss_local, device=device)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            accum_loss_global = (loss_tensor / world_size).item()

            running_loss += accum_loss_global

            tokens_this_step = args.batch_size * args.seq_len * args.grad_accum_steps
            global_tokens += tokens_this_step * world_size

            if step % args.log_interval == 0:
                avg_loss = running_loss / args.log_interval
                elapsed = max(time.time() - start_time, 1e-6)
                tok_per_sec = global_tokens / elapsed

                mem_gb = torch.tensor(
                    torch.cuda.max_memory_allocated(device=device) / (1024 ** 3), device=device
                )
                dist.all_reduce(mem_gb, op=dist.ReduceOp.MAX)

                grad_norm_val = float(grad_norm)
                grad_norm_t = torch.tensor(grad_norm_val, device=device)
                dist.all_reduce(grad_norm_t, op=dist.ReduceOp.SUM)
                grad_norm_avg = (grad_norm_t / world_size).item()

                rank0_print(
                    f"step {step:5d}/{args.max_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"lr {lr:.2e} | "
                    f"grad_norm(avg) {grad_norm_avg:.3f} | "
                    f"tokens/s(global) {tok_per_sec:.0f} | "
                    f"max_mem {mem_gb.item():.2f} GB"
                )
                running_loss = 0.0

            if profiler is not None:
                profiler.step()

    total_time = max(time.time() - start_time, 1e-6)
    rank0_print(f"\nDDP 训练完成: {args.max_steps} steps in {total_time:.1f}s")
    rank0_print(f"平均吞吐: {global_tokens / total_time:.0f} tokens/s (global)")
    if args.profile:
        rank0_print(f"Profiler traces exported to: {args.profile_dir}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
