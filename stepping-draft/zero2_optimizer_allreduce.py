import math
import torch
import torch.distributed as dist


def _flatten_dense_tensors(tensors):
    """flatten成一个大长条，分配一块连续的内存"""
    return torch.cat([t.contiguous().view(-1) for t in tensors])

def _unflatten_dense_tensors(
    flat,
    tensors,
):
    """把flatten成一维的tensor再对应回原始的shape, 
    对这段连续内存建立一个view, 为后续将模型参数指向该连续内存做准备"""
    outputs, offset = [], 0
    for t in tensors:
        n = t.numel()
        outputs.append(flat[offset : offset + n].view(t.shape))
        offset += n
    return outputs

def _get_partition_info(
    params,
    partition_size,
    partition_id,
):
    """
    当all_reduce后, 梯度只更新在模型参数上, 
    当前rank负责的参数切片还没有同步，
    该函数的作用就是为后续step参数更新做些准备工作,
    记录下当前rank都负责哪些param以及该param在该rank中贡献了多少元素 
    """
    start = partition_id * partition_size #该rank负责的flatten长内存的起始位置
    end = start + partition_size #该rank负责的flatten长内存的结束位置
 
    params_in_partition = []
    params_not_in_partition = []
    first_offset = 0
    current_index = 0
    first_included = True
 
    for param in params:
        n = param.numel()
        param_end = current_index + n
 
        if param_end <= start or current_index >= end:
            params_not_in_partition.append(param) #当前参数完全落在rank切片之外
        else:
            #当前参数在该rank中的贡献元素量, 主要考虑头尾参数被截断到不同rank的情况
            contribution = min(param_end, end) - max(current_index, start)
            params_in_partition.append((param, contribution))
 
            if first_included:
                first_offset = max(0, start - current_index)
                first_included = False
 
        current_index += n
    return params_in_partition, params_not_in_partition, first_offset

@dataclass
class GradBucket:
    """
    bucket里不能只推梯度 不然不知道这个是谁的梯度 需要把所属的参数也记录
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.params = []
        self.grads = []
        self.numel = 0

    def add(self, param, grad):
        """加入参数梯度，返回 True 表示桶已满需要进行通信了"""
        self.params.append(param)
        self.grads.append(grad)
        self.numel += grad.numel()
        return self.numel >= self.capacity

    def reset(self):
        self.params.clear()
        self.grads.clear()
        self.numel = 0

class ZeRO2Optimizer:
    #allreduce分桶 同步梯度：hook注册,桶里最后一个触发通信
    #权衡了下allreduce与reduce-scatter 虽然allreduce会多了一倍的通信
    #整个实现过程更加丝滑 backward按照计算图每计算完一个参数就加到桶里 桶满了
    #就通信 各rank 留下自己负责的梯度，过程可以与计算图里的其他梯度计算并行进行
     
    #allgather分桶 同步参数：对应每个桶里，每个rank 负责的部分
    def __init__(
        self,
        params,
        optimizer_cls,
        reduce_bucket_size, #元素数
        allgather_bucket_size, #元素数
        **optimizer_kwargs,
    ):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.reduce_bucket_size = int(reduce_bucket_size)
        self.allgather_bucket_size = int(allgather_bucket_size)

 
        # 收集所有需要梯度的参数
        all_params = [p for p in params if p.requires_grad]
        param_tensors = [p.data for p in all_params]

 
        # 计算padding使flatten长度能被world_size整除
        total = sum(t.numel() for t in param_tensors)
        remainder = total % self.world_size
        if remainder > 0:
            self.padding_size = self.world_size - remainder
            padding = torch.zeros(
                self.padding_size,
                dtype=all_params[0].data.dtype,
                device=all_params[0].data.device,
            )
            tensors_to_flatten = param_tensors + [padding]
        else:
            self.padding_size = 0
            tensors_to_flatten = param_tensors
        
        # Flatten 并让 param.data 成为 flatten 的 view
        self.flatten = _flatten_dense_tensors(tensors_to_flatten)
        views = _unflatten_dense_tensors(self.flatten, tensors_to_flatten)
        for param, view in zip(all_params, views):
            param.data = view
 
        self.all_params = all_params
        self.flat_numel = self.flatten.numel()            # 含 padding
        self.partition_size = self.flat_numel // self.world_size
        
        #rank切片的partition view 列表
        self.partitions = [
            self.flatten[r * self.partition_size : (r + 1) * self.partition_size]
            for r in range(self.world_size)
        ]
        #本rank的参数切片, 分配新内存
        self.rank_partition = (
            self.partitions[self.rank]
            .clone()
            .detach()
            .requires_grad_(True)
        )
        #本rank负责的param及param元素贡献
        (
            self.params_in_partition,   
            self.params_not_in_partition,
            self.first_offset,
        ) = _get_partition_info(all_params, self.partition_size, self.rank)

        #分配当前rank的梯度内存 此时还没有绑定任何参数
        #这里是存放all_reduce后的梯度
        self.grad_partition_buffer = torch.zeros(
            self.partition_size,
            dtype=self.flatten.dtype,
            device=self.flatten.device,
        )
        #梯度buffer与参数建立对应关系
        self.averaged_gradients: Dict[int, torch.Tensor] = {}
        offset = 0
        for i, (param, contribution) in enumerate(self.params_in_partition):
            # 每个 param 对应 grad_partition_buffer 里的一段 view
            # 第一个 param 可能只贡献尾部（first_offset），后续 param 从头贡献
            #注意这里用 id(param)是因为前面分配flatten的内存在训练期间不变
            self.averaged_gradients[id(param)] = self.grad_partition_buffer[
                offset: offset + contribution
            ]
            offset += contribution

        self.optimizer = optimizer_cls([self.rank_partition], **optimizer_kwargs)

        #分多少个桶及当前rank对每桶贡献元素量
        self._num_shards, self._shard_size = self._calc_shards()

        self._bucket = GradBucket(capacity=self.reduce_bucket_size)
        self.handles = []
        self._grad_hooks = []
        #给每个参数注册hook
        self._register_grad_hooks()

    def _register_grad_hooks(self):
        for param in self.all_params:
            if param.requires_grad:
                h = param.register_post_accumulate_grad_hook(self._make_hook(param))
                self._grad_hooks.append(h)

    def _make_hook(self, p):
        def hook(*_):
            if p.grad is None:
                return
            self._add_to_bucket(p, p.grad)
        return hook
    
    def _add_to_bucket(self, param, grad):
        """将梯度加入桶，桶满时同步"""
        full = self._bucket.add(param, grad)
        if full:
            self._all_reduce_bucket(async_op=True)

    def _all_reduce_bucket(self, async_op=True):
        #只负责launch all_reduce,不进行scatter
        if len(self._bucket.params) == 0:#避免最后一个桶已经full触发了
            return
        #把桶里的梯度flatten
        flat_grad = _flatten_dense_tensors(self._bucket.grad)
        #all_reduce
        handle = dist.all_reduce(flat_grad, op=dist.ReduceOp.AVG, async_op=async_op)
        #这里有问题 异步通信请求 数据可能还没有规约完成 直接就进行了scatter操作
        # self._scatter_to_averaged_grads(flat_grad, self._bucket.params)

        self.handles.append((handle, flat_grad, list(self._bucket.params))) #这里参数要list一份，后面会把桶清空
        #这里桶销毁的时机，异步时如何管理桶,已经把桶内容拿到了，当前桶可以重置了
        self._bucket.reset()

    def _scatter_to_averaged_grads(
        self,
        flat_grad,
        params,
    ):
        """
        all-reduce 后，将 flat_grad 中属于本分区的梯度段写入 averaged_gradients
        flat_grad 的布局与 params 顺序对应，需要逐参数计算偏移。
        只有在 averaged_gradients 中登记过的参数（in-partition）才需要写入
        """
        flat_offset = 0
        for param in params:
            n = param.numel()
            param_grad_flat = flat_grad[flat_offset: flat_offset + n]#从桶梯度中拿到参数param的梯度部分

            if id(param) in self.averaged_gradients: #如果这个参数又当前rank负责或部分负责（头部或尾部落入rank切片)
                dst = self.averaged_gradients[id(param)]
                # dst 是 grad_partition_buffer 的 view，大小为 contribution
                # 对应该参数落在本分区内的那段梯度
                #这里的dst.numel()与param.numel()有可能不一致
                # 需要从 param_grad_flat 里取出正确的部分：
                # - 若是 params_in_partition 的第一个参数，从 first_offset 处取（可能只需要尾部）
                # - 否则从头取（param 整体都在分区内或只有头部在分区内）
                #
                # 判断是否是第一个 in-partition param
                if (self.params_in_partition and
                        id(param) == id(self.params_in_partition[0][0])):
                    src = param_grad_flat[self.first_offset: self.first_offset + dst.numel()]
                else:
                    src = param_grad_flat[:dst.numel()]
                dst.copy_(src)

            flat_offset += n

    def _calc_shards(self):
        """
        计算分桶数量与rank对每桶贡献元素量
        """
        total_comm = self.partition_size * self.world_size
        num_shards = max(1, total_comm // self.allgather_bucket_size)
        shard_size = math.ceil(self.partition_size / num_shards)
        return num_shards, shard_size

    def _bucketed_allgather(self):
        """
        分桶 all-gather，将各 rank 更新后参数的分片同步到所有 rank 的 flatten中
        """
        for shard_id in range(self._num_shards):
            shard_start = shard_id * self._shard_size
            actual_len  = min(self._shard_size, self.partition_size - shard_start)
 
            # 统一长度的发送缓冲（不足 shard_size 时末尾为零）
            send_buf = torch.zeros(
                self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            # 直接从 rank_partition 取最新值
            send_buf[:actual_len].copy_(
                self.rank_partition.narrow(0, shard_start, actual_len)
            )
 
            recv_buf = torch.empty(
                self.world_size * self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
            dist.all_gather_into_tensor(recv_buf, send_buf)
 
            # 将所有 rank 的结果写回 flatten 对应位置
            # 本 rank 的段也在这里完成写回，param.data view 自动感知
            for r in range(self.world_size):
                dst_start = r * self.partition_size + shard_start#该rank负责的当前桶数据在flatten中的起始位置
                src_start = r * self._shard_size#该rank负责的当前桶数据在all-gather后的recv_buf的起始位置
                self.flatten.narrow(0, dst_start, actual_len).copy_(
                    recv_buf[src_start : src_start + actual_len]
                )
    
    def zero_grad(self, set_to_none = True):
        """清空所有参数梯度
        如果不重构的话，各rank直接调用optimizer_cls的zero_grad只会把rank_partition的梯度清空
        完整的模型参数梯度还在all_params里
        """
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

        self.rank_partition.grad = None
        self.grad_partition_buffer.zero_()
        self._bucket.reset()
        self.handles.clear()
    

    def step(self):
        """
        优化器分片更新过程
 
          1. 梯度 all-reduce（均值）-在ddp_bucket.py里处理
          2. 组装本分区梯度并赋给 rank_partition.grad
          3. 底层优化器 step（只更新本分片）
          4. padding 段防御性清零（防止 weight decay 污染）
          5. 分桶 all-gather：同步完整参数到所有 rank
        """
        # ── Step 1: 梯度 all-reduce ────────────────────────────────────────
        self._all_reduce_bucket(async_op=False)#处理最后一个桶
        #确保所有通信已完成
        for handle, flat_grad, params in self.handles:
            if handle is not None:
                handle.wait()  # 等 all-reduce 完成
            self._scatter_to_averaged_grads(flat_grad, params)        
        self.handles.clear()
 
        # ── Step 2: 组装本分区梯度 ─────────────────────────────────────────
        # self.rank_partition.grad = self._build_partition_grad()
        # 不需要从param里组装了,直接从梯度buffer里取, 一一对应的
        self.rank_partition.grad = self.grad_partition_buffer
 
        # ── Step 3: 底层优化器更新本分片 ──────────────────────────────────
        self.optimizer.step()
        # ── Step 4: padding 防御性清零 ─────────────────────────────────────
        # padding 仅出现在最后一个 rank 的分区末尾
        # AdamW weight decay 对零值参数无害，但防御未来初始化方式改变
        if self.padding_size > 0 and self.rank == self.world_size - 1:
            self.rank_partition.data[-self.padding_size:].zero_()
 
        # ── Step 5: 分桶 all-gather，写回 flatten，param.data 自动同步 ─────
        self._bucketed_allgather()
 

#在前面代码中的_scatter_to_averaged_grads(flat_grad, params)逻辑部分，
#每个lauch后的flat_grad都需要保留，
#那在整个过程中相当于每个rank把所有参数的梯度都保留直到scatter后才销毁，
#用于通信的这部分梯度内存占用与官方的ZeRO-2的不同，官方是有更低的显存占用策略

#现在的实现方式更适合同步 all-reduce后等待执行完，然后scatter，这样就不会出现
#所有桶的flat_grad都同时存在的问题了，不改了，保留现状吧，直接去优化双桶方案
