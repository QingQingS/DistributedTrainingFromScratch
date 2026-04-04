# Distributed Training From Scratch

从零实现分布式并行训练框架，深入理解 DDP、ZeRO、FSDP等核心技术原理。

> 本项目以学习和理解原理为目标，手动实现分布式训练的核心组件，逐步覆盖 DDP、ZeRO Stage 1/2/3 等技术。

## 项目进度

- [x] AllReduce 通信基准测试
- [x] DDP 计算通信重叠
- [x] DDP 分桶优化
- [x] ZeRO Stage-1（优化器状态分片）
- [x] ZeRO Stage-2（梯度 + 优化器分片，双桶异步）
- [x] ZeRO Stage-2 梯度累积
- [x] ZeRO Stage-3 Forward 同步版
- [x] ZeRO Stage-3 Forward 预取优化
- [x] ZeRO Stage-3 Forward 外部参数
- [ ] ZeRO Stage-3 Backward（开发中）
- [ ] 混合精度训练
- [ ] FSDP
- [ ] 张量并行 TP / 序列并行 SP

## 技术演进路线

```
allreduce_demo.py          基础通信原语
        ↓
ddp_overlap.py             计算通信重叠（单参数）
        ↓
ddp_bucket.py              分桶优化（减少通信次数）
        ↓
zero1_optimizer.py         优化器状态分片
        ↓
zero2_optimizer_2bucket.py 梯度+优化器分片 + 双桶异步
        ↓
zero2_optimizer_accumulation.py  + 梯度累积
        ↓
zero3_forward_sync.py      参数+梯度+优化器全分片（同步）
        ↓
zero3_forward_prefetch.py  + 参数预取优化
        ↓
zero3_forward_external.py  + 外部参数支持
```

## 项目结构

```
DistributedTrainingFromScratch/
├── distributed/                    # 核心实现
│   ├── allreduce_demo.py          # AllReduce 基准测试
│   ├── ddp_overlap.py             # DDP 计算通信重叠
│   ├── ddp_bucket.py              # DDP 分桶优化
│   ├── zero1_optimizer.py         # ZeRO-1 优化器
│   ├── zero2_optimizer_2bucket.py # ZeRO-2 双桶异步
│   ├── zero2_optimizer_accumulation.py # ZeRO-2 梯度累积
│   ├── zero3_forward_sync.py      # ZeRO-3 同步版
│   ├── zero3_forward_prefetch.py  # ZeRO-3 预取版
│   └── zero3_forward_external.py  # ZeRO-3 外部参数
├── requirements.txt
├── LICENSE
└── README.md
```

## 快速开始

### 环境要求

- Python >= 3.8
- PyTorch >= 2.0.0
- CUDA（使用 NCCL 后端时需要）

### 安装

```bash
git clone https://github.com/YOUR_USERNAME/DistributedTrainingFromScratch.git
cd DistributedTrainingFromScratch
pip install -r requirements.txt
```

### 运行示例

```bash
# AllReduce 基准测试 (CPU/gloo)
cd distributed
python allreduce_demo.py --backend gloo --world_size 4

# AllReduce 基准测试 (GPU/nccl)
torchrun --nproc_per_node=4 allreduce_demo.py --backend nccl --world_size 4
```

---

## 模块详解

### 1. allreduce_demo.py - AllReduce 通信基准测试

AllReduce 通信原语的性能基准测试工具，支持 gloo 和 nccl 后端。

| 技术点 | 说明 |
|--------|------|
| 分布式进程组初始化 | `dist.init_process_group()` 支持 gloo/nccl |
| AllReduce 操作 | `dist.all_reduce(tensor, op=dist.ReduceOp.SUM)` |
| 多进程启动 | gloo 用 `mp.spawn()`，nccl 配合 `torchrun` |
| Warmup 预热 | 消除首次运行的冷启动影响 |
| 同步屏障 | `dist.barrier()` 确保进程同步 |

---

### 2. ddp_overlap.py - DDP 计算通信重叠

每完成一个参数梯度计算就触发异步 AllReduce，实现计算与通信并行。

| 技术点 | 说明 |
|--------|------|
| 梯度 Hook | `register_post_accumulate_grad_hook()` |
| 异步 AllReduce | `dist.all_reduce(grad, async_op=True)` |
| Handle 管理 | step() 前统一 `wait()` |

```
backward → 参数梯度完成 → hook触发 → 异步all_reduce
                ↓
        继续其他参数backward（计算通信并行）
```

---

### 3. ddp_bucket.py - DDP 分桶优化

引入分桶机制减少通信次数，使用共享 buffer 实现零拷贝。

| 技术点 | 说明 |
|--------|------|
| Bucket 分桶 | 按参数大小分桶（默认 25MB） |
| 共享 Buffer | 参数梯度指向 buffer 对应位置 |
| 逆序分桶 | 按反向传播顺序，确保桶内梯度同时就绪 |
| ReduceOp.AVG | 直接平均，避免后续除法 |

---

### 4. zero1_optimizer.py - ZeRO-1 优化器状态分片

每个 rank 只维护 1/N 优化器状态，通过 all_gather 同步参数。

```
原始参数: [param1][param2][param3][padding]
              ↓ flatten + partition
Rank0:    [===========]
Rank1:                 [===========]
```

| 技术点 | 说明 |
|--------|------|
| 参数 Flatten | 展平为一维连续内存 |
| Padding 对齐 | 补零使元素数被 world_size 整除 |
| 分桶 AllGather | 分批传输避免 OOM |

---

### 5. zero2_optimizer_2bucket.py - ZeRO-2 双桶异步

梯度 + 优化器状态分片，双桶实现 backward 与通信流水线并行。

```
          ┌────────────────────────────────┐
          │       BucketManager           │
          │  buffer[0]     buffer[1]      │
          │     ↑              ↑          │
          │  active_idx 交替切换          │
          └────────────────────────────────┘
```

| 技术点 | 说明 |
|--------|------|
| 双桶 Buffer | 一个写入时另一个通信 |
| In-place 梯度 | 写入 buffer 后原 grad 置 None |
| 异步 + Scatter | all_reduce 完成后写回 grad_buffer |

---

### 6. zero2_optimizer_accumulation.py - ZeRO-2 梯度累积

多个 micro_step 累积后再更新参数。

```
micro_step 1-2: backward → all_reduce → add到buffer → return
micro_step 3:   backward → all_reduce → add → div → step → allgather
```

---

### 7. zero3_forward_sync.py - ZeRO-3 同步版

参数 + 梯度 + 优化器全分片，forward 时动态 all_gather。

| 技术点 | 说明 |
|--------|------|
| 参数状态 | AVAILABLE / NOT_AVAILABLE / INFLIGHT |
| 动态收集 | forward 前 all_gather，forward 后释放 |
| Persistent 参数 | 小参数不分片，避免频繁通信 |
| 模块粒度融合 | 小模块合并为一个调度单元 |

---

### 8. zero3_forward_prefetch.py - ZeRO-3 预取优化

通过 trace 记录和 next_use 距离预测实现参数预取。

| 技术点 | 说明 |
|--------|------|
| Trace 记录 | 首次 forward 记录执行顺序 |
| Next Use 距离 | 计算参数下次使用的 step_id |
| Prefetch | 当前模块 forward 时预取后续参数 |
| Reuse Distance | 参数复用距离内不释放 |

---

### 9. zero3_forward_external.py - ZeRO-3 外部参数

处理跨模块共享的外部参数（如 tied embeddings），实现参数在模块间的动态注册与收集。

```
Forward 输出检测:
  module.forward() → output 包含 zero_param
        ↓
  检查是否已注册到后续模块
        ↓
  否 → register_external_parameter(next_module, param)
        ↓
  gather_external_param() 确保参数可用
```

| 技术点 | 说明 |
|--------|------|
| 外部参数注册 | `register_external_parameter()` 将参数绑定到非原属模块 |
| 模块调用栈 | `FWD_MODULE_STACK` 追踪 forward 嵌套层级 |
| 输出参数检测 | `_post_forward_module_hook` 检测输出中的 zero_param |
| 动态 Gather | `gather_external_param()` 按需收集外部参数 |
| 参数遍历扩展 | `_iter_params_for_module` 同时遍历直接参数和外部参数 |

---

## 待完善功能

| 功能 | 状态 |
|------|------|
| 混合精度训练（FP16/BF16） | 待实现 |
| Backward 阶段参数预取 | 待实现 |
| ZeRO-3 完整版（含梯度/优化器） | 待实现 |
| Graph-aware 调度 | 待实现 |
| 单元测试 | 待实现 |

## 参考资料

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)

## License

MIT License
