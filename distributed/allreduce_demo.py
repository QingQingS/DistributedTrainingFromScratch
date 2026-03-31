import os
import time
import argparse
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import csv
import json
from datetime import datetime
'''
# gloo
python allreduce_demo.py --backend gloo --world_size 4 --output_dir ./results

# nccl（torchrun）
torchrun --nproc_per_node=4 allreduce_demo.py --backend nccl --world_size 4
'''

def save_results_csv(results, filepath):
    """将结果保存为 CSV 文件，多进程追加写入时自动加文件锁避免竞争"""
    file_exists = os.path.exists(filepath)
    with open(filepath, "a", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["timestamp", "rank", "size_mb", "avg_time_s", "throughput_mb_s"]
        )
        if not file_exists or os.path.getsize(filepath) == 0:
            writer.writeheader()
        writer.writerows(results)
 
 
def save_results_json(results, filepath):
    """将结果保存为 JSON 文件，多进程追加写入时合并已有数据"""
    existing = []
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        with open(filepath, "r") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    existing.extend(results)
    with open(filepath, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)
 
def setup(rank, world_size, backend, master_addr, master_port):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = master_port
    dist.init_process_group(
        backend=backend, 
        rank=rank, 
        world_size=world_size
        )

def cleanup():
    dist.destroy_process_group()

def run(rank, world_size, backend, iters=10, warmup=3):
    
    if backend == 'nccl':
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        sizes_mb = [1, 10, 100, 1024]
    else:
        device = torch.device("cpu")
        sizes_mb = [1, 10]
    
    
    results = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for size_mb in sizes_mb:
        size_bytes = size_mb * 1024 * 1024
        numel = size_bytes // 4 #float32 = 4 bytes

        tensor = torch.randint(0, 10, (numel,), dtype=torch.float32, device=device)
        # warmup
        for _ in range(warmup):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if backend == "nccl":
            torch.cuda.synchronize()
        dist.barrier() # 确保所有卡都结束了 warmup，站在同一起跑线
        # timing
        start = time.time()
        for _ in range(iters):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        if backend == "nccl":
            torch.cuda.synchronize()
        end = time.time()

        avg_time = (end - start) / iters
        throughput = size_mb / avg_time  # MB/s

        # results.append((rank, size_mb, avg_time, throughput))
        results.append(
            {
                "timestamp": timestamp,          
                "size_mb": size_mb,
                "rank": rank,
                "avg_time_s": round(avg_time, 6),
                "throughput_mb_s": round(throughput, 4),
            }
        )
        print((size_mb, rank, avg_time, throughput))
    return results


def distributed_demo(rank, world_size, backend, master_addr, master_port, output_dir):
    setup(rank, world_size, backend, master_addr, master_port)

    rank_results = run(rank, world_size, backend)  

    all_ranks_results = [None] * world_size
    dist.all_gather_object(all_ranks_results, rank_results)

    if rank == 0:
        # 将 [ [Rank0_res], [Rank1_res], ... ] 打平为单层 List
        flattened_results = [item for sublist in all_ranks_results for item in sublist]
        
        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "benchmark_results.csv")
        # json_path = os.path.join(output_dir, "benchmark_results.json")
        
        # 统一写入
        save_results_csv(flattened_results, csv_path)
        # save_results_json(flattened_results, json_path)
        
        print(f"--- 所有 Rank 数据已由 Rank 0 统一汇总并写入 ---")
        print(f"总记录条数: {len(flattened_results)}")

    cleanup()
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master_addr", type=str, default='localhost')
    parser.add_argument("--master_port", type=str, default='29500')
    parser.add_argument("--backend", type=str, required=True, choices=["gloo", "nccl"])
    parser.add_argument("--world_size", type=int, required=True)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./benchmark_output",
        help="结果文件保存目录，默认 ./benchmark_output",
    )
    args = parser.parse_args()

    if args.backend=='gloo':
        mp.spawn(fn=distributed_demo, args=(args.world_size, args.backend, args.master_addr, args.master_port, args.output_dir), nprocs=args.world_size, join=True)
    else:
        #nccl 配合 torchrun 使用，RANK 由环境变量注入
        rank = int(os.environ['RANK'])
        world_size = int(os.environ.get('WORLD_SIZE', args.world_size)) # 优先用环境里的
        distributed_demo(rank, world_size, args.backend, args.master_addr, args.master_port, args.output_dir)

if __name__ == "__main__":
    main()
    

    