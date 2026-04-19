# TinyDeepSpeed

从零实现分布式并行训练框架，深入理解 DDP、ZeRO、Megatron 的核心原理。

## 项目目标

通过手写核心组件，深入理解大模型分布式训练的底层原理：

- **DDP** (Distributed Data Parallel): 数据并行基础
- **ZeRO** (Zero Redundancy Optimizer): 内存优化技术
- **Megatron-style TP** (Tensor Parallelism): 张量并行

## 项目结构

```
TinyDeepSpeed/
├── zero/                              # ZeRO 优化器系列实现
│   ├── allreduce_demo.py             # AllReduce 通信基准测试
│   ├── ddp_overlap.py                # DDP 计算通信重叠
│   ├── ddp_bucket.py                 # DDP 分桶优化
│   ├── zero1_optimizer.py            # ZeRO-1: 优化器状态分片
│   ├── zero2_optimizer_2bucket.py    # ZeRO-2: 双桶异步
│   ├── zero2_optimizer_accumulation.py # ZeRO-2: 梯度累积
│   ├── zero3_forward_sync.py         # ZeRO-3: Forward 同步版
│   ├── zero3_forward_prefetch.py     # ZeRO-3: Forward 预取优化
│   ├── zero3_forward_external.py     # ZeRO-3: 外部参数支持
│   └── zero3_backward.py             # ZeRO-3: 完整实现 (Forward + Backward + Optimizer)
│
├── megatron/                          # Megatron 风格张量并行
│   ├── common/
│   │   ├── process_group.py          # TP 进程组管理
│   │   └── utils.py                  # 工具函数
│   ├── core/
│   │   └── tensor_parallel.py        # TP 核心原语
│   ├── model/
│   │   ├── config.py                 # 模型配置
│   │   ├── norms.py                  # RMSNorm
│   │   ├── rope.py                   # Rotary Position Embedding
│   │   ├── attention.py              # TP Multi-Head Attention
│   │   ├── ffn.py                    # TP SwiGLU FFN
│   │   └── transformer.py            # GPT Model
│   ├── train.py                      # TP 训练脚本
│   ├── train_ddp.py                  # DDP 基准训练
│   ├── test_tp_verify.py             # TP 数值验证 (11 单元测试)
│   └── test_transformer.py           # 集成验证 (6 集成测试)
│
└── docs/                              # 技术文档
    ├── zero.md                       # ZeRO 技术详解
    └── megatron.md                   # Megatron TP 详解
```

## 技术演进路线

```
基础通信 ──────────────────────────────────────────────────────────────────►

allreduce_demo.py     基础 AllReduce 通信原语
        │
        ▼
ddp_overlap.py        计算通信重叠 (单参数)
        │
        ▼
ddp_bucket.py         分桶优化 (减少通信次数)
        │
        ▼
zero1_optimizer.py    优化器状态分片 (1/N 优化器内存)
        │
        ▼
zero2_optimizer.py    梯度 + 优化器分片 (双桶异步 + 梯度累积)
        │
        ▼
zero3_forward_*.py    参数 + 梯度 + 优化器全分片 (同步 → 预取 → 外部参数)
        │
        ▼
zero3_backward.py     完整 ZeRO-3 (Forward + Backward + Optimizer)

张量并行 ──────────────────────────────────────────────────────────────────►

tensor_parallel.py    TP 核心原语 (Column/Row Parallel Linear)
        │
        ▼
attention.py + ffn.py TP Attention + TP SwiGLU FFN
        │
        ▼
transformer.py        完整 GPT Model (RoPE + GQA + Weight Tying)
```

## 快速开始

### 环境要求

```bash
Python >= 3.8
PyTorch >= 2.0
CUDA >= 11.0
```

### 运行 ZeRO 示例

```bash
# ZeRO-3 完整训练循环测试
torchrun --nproc_per_node=2 zero/zero3_backward.py

# 运行单个测试
torchrun --nproc_per_node=2 zero/zero3_backward.py backward   # 仅 backward
torchrun --nproc_per_node=2 zero/zero3_backward.py training   # 训练循环
torchrun --nproc_per_node=2 zero/zero3_backward.py grad_accum # 梯度累积
```

### 运行 Megatron TP 示例

```bash
# TP 数值验证测试 (11 个单元测试)
torchrun --nproc_per_node=2 megatron/test_tp_verify.py

# TP 集成测试 (6 个集成测试)
torchrun --nproc_per_node=2 megatron/test_transformer.py

# TP 训练
torchrun --nproc_per_node=2 megatron/train.py
```

## 核心技术原理

### ZeRO 内存优化

| Stage | 分片内容 | 内存节省 |
|-------|---------|---------|
| ZeRO-1 | 优化器状态 | ~4x |
| ZeRO-2 | 优化器状态 + 梯度 | ~8x |
| ZeRO-3 | 优化器状态 + 梯度 + 参数 | ~N x (N = world_size) |

**ZeRO-3 执行流程**:

```
Forward:
  pre_forward  → all_gather 参数
  forward()    → 计算
  post_forward → partition 参数 (释放内存)

Backward:
  pre_backward  → all_gather 参数
  backward()    → 计算梯度
  post_backward → reduce_scatter 梯度 + partition 参数

Optimizer:
  step() → 使用梯度分片更新 FP32 master weights → 写回 ds_tensor
```

### Megatron 张量并行

**通信模式 (每 Transformer 层)**:

```
Input h (replicated)
    │
    ├── Q/K/V_proj ── ColumnParallel ──→ Q/K/V_local
    │                    (no comm)
    │
    Attention (local, no comm)
    │
    O_proj ── RowParallel ── all-reduce #1 ──→ h'
    │
    + residual → RMSNorm
    │
    ├── gate_proj ── ColumnParallel ──→ SiLU ──┐
    └── up_proj ── ColumnParallel ──────────────×  (SwiGLU)
                                               │
                               down_proj ── RowParallel
                               all-reduce #2 ──→ h''
```

**核心原语**:

| 原语 | 前向通信 | 后向通信 |
|------|---------|---------|
| ColumnParallelLinear | 无 | all-reduce (输入梯度) |
| RowParallelLinear | all-reduce (输出) | 无 |
| VocabParallelEmbedding | all-reduce | 无 |
| VocabParallelCrossEntropy | all-reduce (MAX + SUM) | 无 |

## 测试验证

### ZeRO-3 测试

- Forward/Backward 参数收集与释放
- 梯度 reduce-scatter 正确性
- 多步训练收敛验证
- 梯度累积功能

### Megatron TP 测试 (17/17 通过)

**单元测试 (11 个)**:

| 测试项 | 前向最大差 | 后向最大差 |
|--------|-----------|-----------|
| VocabParallelEmbedding | 0.00e+00 | 0.00e+00 |
| ColumnParallelLinear | 0.00e+00 | 2.38e-06 |
| RowParallelLinear | 7.63e-06 | 0.00e+00 |
| Column→Row Pipeline | 3.05e-05 | 2.29e-05 |
| LMHead (tied weights) | 0.00e+00 | 3.81e-06 |
| VocabParallelCrossEntropy | 4.77e-07 | 1.49e-08 |
| 端到端管道 | 1.18e-07 | 3.81e-06 |

**集成测试 (6 个)**:

| 测试项 | 关键指标 |
|--------|---------|
| 单层 Forward | logits max_diff = 1.53e-05 |
| 完整模型 Loss | loss max_diff = 3.81e-06 |
| Backward 梯度一致性 | 所有层梯度 < 4e-08 |
| 完整训练步 | loss 7.03 → 6.65 |
| GQA 模式 | loss max_diff = 3.81e-06 |
| 多步收敛 | loss 7.06 → 4.52 (↓36%) |

## 代码统计

| 模块 | 行数 | 文件数 |
|------|------|--------|
| ZeRO | ~3,500 | 10 |
| Megatron | ~3,000 | 12 |
| 文档 | ~500 | 2 |
| **总计** | **~7,000** | 24 |

## 已实现功能

- [x] AllReduce 通信基准测试
- [x] DDP 计算通信重叠
- [x] DDP 分桶优化
- [x] ZeRO-1 (优化器状态分片)
- [x] ZeRO-2 (梯度 + 优化器分片 + 双桶异步)
- [x] ZeRO-2 梯度累积
- [x] ZeRO-3 Forward (同步 → 预取 → 外部参数)
- [x] ZeRO-3 Backward + Optimizer
- [x] Megatron TP 核心原语
- [x] TP Multi-Head Attention (MHA + GQA)
- [x] TP SwiGLU FFN
- [x] Rotary Position Embedding (RoPE)
- [x] RMSNorm
- [x] Weight Tying (shared embeddings)
- [x] 分布式交叉熵 (无全 logit 物化)
- [x] 17 个数值验证测试

## 待实现

- [ ] FSDP (Fully Sharded Data Parallel)
- [ ] 序列并行 (Sequence Parallelism)
- [ ] 流水线并行 (Pipeline Parallelism)
- [ ] TP + DP + PP 混合并行
- [ ] 混合精度训练 (AMP)
- [ ] Activation Checkpointing

## 参考资料

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)
- [DeepSpeed](https://github.com/microsoft/DeepSpeed)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [PyTorch FSDP](https://pytorch.org/docs/stable/fsdp.html)

## License

MIT
