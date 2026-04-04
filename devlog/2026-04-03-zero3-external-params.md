# 开发日志

## [2026-04-03] ZeRO-3 外部参数支持

### 本次做了什么

实现了 ZeRO-3 的外部参数（External Parameters）机制，使框架能够正确处理跨模块共享的参数。典型场景包括：
- Tied Embeddings（输入 embedding 和输出 lm_head 共享权重）
- 跨层参数共享（如 ALBERT 的层间参数共享）
- 动态计算图中临时传递的参数

核心交付物：`distributed/zero3_forward_external.py`

---

### 为什么要做这个

**技术动机**

在 ZeRO-3 中，参数按模块粒度进行 all-gather 和释放。但存在一类特殊参数——它们被多个模块使用，或在 forward 输出中被传递给后续模块。例如：

```python
class TiedEmbeddingModel(nn.Module):
    def __init__(self):
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # 权重共享！
```

如果不处理外部参数：
1. `embed` 模块 forward 完成后，`embed.weight` 被释放（partition）
2. `lm_head` forward 时需要 `embed.weight`，但它已经不可用
3. 训练崩溃或结果错误

**在路线图中的位置**

```
P0-P4: DDP → ZeRO-1 → ZeRO-2
  ↓
P5: ZeRO-3 Forward 同步版
  ↓
P6: ZeRO-3 Forward 预取优化
  ↓
P7: ZeRO-3 外部参数 ← 当前位置
  ↓
P8: ZeRO-3 Backward（下一步）
```

外部参数是 ZeRO-3 forward 阶段的最后一块拼图，解决了参数生命周期管理的边界情况。

---

### 核心实现思路

#### 1. 设计目标

外部参数的核心挑战是：**参数的"归属"与"使用"解耦**。

一个参数可能：
- 定义在 module A
- 被 module A forward 后传递给 module B
- module B 需要使用它，但不拥有它

所以需要一套机制：
- 追踪参数当前被哪些模块使用
- 在 forward 输出中检测被传递的参数
- 动态注册到后续模块，确保 gather/release 逻辑正确

#### 2. 数据结构设计

**参数侧**：
```python
param.is_external_param: bool          # 标记是否为外部参数
param.ds_active_sub_modules: Set[int]  # 当前正在使用该参数的模块集合
```

**模块侧**：
```python
module._external_params: Dict[int, Parameter]  # 该模块持有的外部参数
module.ds_external_parameters()                # 遍历外部参数
module.all_parameters()                        # 遍历直接参数 + 外部参数
```

**全局调用栈**：
```python
FWD_MODULE_STACK: List[Module]  # 追踪 forward 嵌套层级，栈底为根模块
```

#### 3. 生命周期管理

```
┌─────────────────────────────────────────────────────────────────┐
│                      Forward 执行流程                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  pre_forward_hook:                                              │
│    1. 将当前 module 压入 FWD_MODULE_STACK                        │
│    2. fetch_sub_module() - 收集参数（含外部参数）                  │
│                                                                 │
│  module.forward() 执行                                          │
│                                                                 │
│  post_forward_hook:                                             │
│    1. 弹出当前 module                                            │
│    2. 检测 output 中的 zero_param                                │
│    3. 若参数未被后续模块持有：                                     │
│       - 标记 is_external_param = True                           │
│       - 从当前模块 unregister（如果已注册）                        │
│       - register 到 FWD_MODULE_STACK[-1]（下一个活跃模块）         │
│       - gather_external_param() 确保参数可用                     │
│    4. release_sub_module() - 释放不再需要的参数                    │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

#### 4. 外部参数 Gather 逻辑

`gather_external_param()` 的优先级：

1. **已 AVAILABLE 或 persistent** → 直接标记 `ds_active_sub_modules`
2. **命中 inflight prefetch** → wait 后复用，避免重复通信
3. **否则** → 发起单参数 all-gather 并同步等待

```python
def gather_external_param(self, param, module_to_register):
    if param.ds_persist or param.ds_status == ZeroParamStatus.AVAILABLE:
        param.ds_active_sub_modules.add(id(module_to_register))
        return

    if param in self.inflight_param_handle:
        handle = self.inflight_param_handle.pop(param)
        handle.wait()
        # ... 处理完成后的逻辑
        return

    if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
        handle = self.all_gather_coalesced([param], ...)
        handle.wait()  # 同步等待，保证 forward 语义正确
        # ...
```

#### 5. 参数释放的安全检查

释放参数时，必须检查 `ds_active_sub_modules` 是否为空：

```python
def release_sub_module(self, sub_module):
    for p in params:
        p.ds_active_sub_modules.discard(id(sub_module))

        # 只有当没有其他模块还需要该参数时，才释放
        if not p.ds_active_sub_modules:
            _partition_param(p, self.rank, self.world_size)
```

---

### 关键代码变更

| 文件路径 | 变更类型 | 说明 |
|----------|----------|------|
| `distributed/zero3_forward_external.py` | 新增 | 完整实现，包含外部参数管理的所有逻辑 |
| `README.md` | 更新 | 添加模块说明和进度更新 |

**新增核心函数/类**：

| 函数/类 | 职责 |
|---------|------|
| `init_external_params(module)` | 为模块初始化外部参数容器 |
| `register_external_parameter(module, param)` | 将参数注册为模块的外部参数 |
| `unregister_external_parameter(module, param)` | 注销外部参数 |
| `_iter_params_for_module(module)` | 统一遍历直接参数和外部参数 |
| `gather_external_param()` | 对外部参数执行 all-gather |
| `_post_forward_module_hook()` | 检测 forward 输出中的外部参数 |

---

### 踩过的坑 / 调试记录

> **请补充**：在实现过程中遇到了哪些问题？
>
> 常见问题参考：
> - 外部参数被提前释放导致 forward 报错？
> - `FWD_MODULE_STACK` 栈操作顺序不对？
> - 参数被重复 gather？
> - 某些 output 格式（dict/dataclass）没有正确处理？

---

### 与 DeepSpeed 实现的对比

| 方面 | 本项目实现 | DeepSpeed 实现 |
|------|-----------|---------------|
| 外部参数检测 | 在 `post_forward_hook` 中检测 output | 同样在 hook 中检测，但有更完善的类型判断 |
| 调用栈管理 | 全局 `FWD_MODULE_STACK` | 类似的栈结构 `self.forward_module_stack` |
| Gather 时机 | 检测到外部参数时立即同步 gather | 同步 gather，保证语义正确 |
| 与 prefetch 交互 | 复用 inflight handle | 同样复用 prefetch |

DeepSpeed 的额外考虑：
- 支持 `torch.compile` 下的外部参数处理
- 更完善的递归容器遍历（嵌套 dict/list/tuple）
- 外部参数的梯度追踪

---

### 学到了什么

**1. 参数生命周期的复杂性**

ZeRO-3 的内存节省来自于"参数用完即释放"，但"用完"的判断比想象中复杂：
- 直接参数：模块 forward 完成 = 用完
- 外部参数：可能被传递给下游，不能立即释放

**2. 动态计算图的挑战**

静态模型结构可以在初始化时分析参数归属，但：
- Transformer 的 KV cache 可能动态传递
- 条件分支可能导致不同的参数使用路径
- 输出格式多样（Tensor/tuple/dict/dataclass）

所以必须在运行时检测，而非编译时。

**3. 调用栈是分布式系统的经典模式**

`FWD_MODULE_STACK` 本质上是一个"上下文传递"机制，类似于：
- 分布式 tracing 中的 span stack
- React 的 fiber tree
- 编译器的 symbol table stack

在分布式训练中，这种模式用于追踪"当前执行上下文"，决定资源归属。

**4. 同步 vs 异步的权衡**

外部参数使用同步 gather（而非异步预取）是因为：
- 外部参数通常不可预测（取决于 forward 输出）
- 保证语义正确比性能更重要
- 如果命中 prefetch，可以复用，不会浪费

---

### 下一步计划

1. **ZeRO-3 Backward 阶段**
   - Backward 时的参数预取
   - 梯度 reduce-scatter
   - 与 forward trace 的复用

2. **验证与测试**
   - 构造 tied embedding 测试用例
   - 验证外部参数的正确释放
   - 内存占用对比

---

*日志生成时间：2026-04-03*
