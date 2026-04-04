# 开发日志索引

> 记录分布式训练框架从零实现的学习历程

## 当前进度

```
已完成: ████████████████████░░░░ 75% (9/12)
```

### 已完成模块

| 阶段 | 模块 | 日志 |
|------|------|------|
| P0 | AllReduce 通信基准测试 | - |
| P1 | DDP 计算通信重叠 | - |
| P2 | DDP 分桶优化 | - |
| P3 | ZeRO Stage-1 优化器状态分片 | - |
| P4 | ZeRO Stage-2 双桶异步 | - |
| P4+ | ZeRO Stage-2 梯度累积 | - |
| P5 | ZeRO Stage-3 Forward 同步版 | - |
| P6 | ZeRO Stage-3 Forward 预取优化 | - |
| P7 | ZeRO Stage-3 Forward 外部参数 | [2026-04-03](./2026-04-03-zero3-external-params.md) |

### 进行中

- [ ] P8: ZeRO Stage-3 Backward

### 待开始

- [ ] 混合精度训练 (FP16/BF16)
- [ ] FSDP
- [ ] 张量并行 TP / 序列并行 SP

---

## 日志列表

| 日期 | 功能 | 关键技术点 |
|------|------|-----------|
| 2026-04-03 | [ZeRO-3 外部参数](./2026-04-03-zero3-external-params.md) | 外部参数注册、模块调用栈、动态 Gather |

---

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
zero3_forward_external.py  + 外部参数支持  ← 当前位置
        ↓
[下一步] ZeRO-3 Backward
```

---

*最后更新：2026-04-03*
