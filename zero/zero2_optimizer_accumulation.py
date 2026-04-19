import math
import torch
import torch.distributed as dist
from dataclasses import dataclass
from typing import List, Tuple, Dict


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

@dataclass
class _ParamPartitionInfo:
    """描述某个参数与本 rank partition 的位置关系"""
    param:            torch.nn.Parameter
    # flat_offset->该参数在 flatten 内存中的起始元素下标，这个参数在flatten中的起始位置
    flat_offset:      int
    # grad_start_offset->如果这个属于这个rank，那这个参数里有多少元素没有分到这个rank范围里，
    #也就是这个参数如果只有尾部被分到了这个rank，没有被分进来的有多少；如果参数完整的属于这个rank，那该值为0
    grad_start_offset: int
    # insertion_offset->这段参数/梯度在 grad_partition_buffer起始位置，比如该buffer的第一个
    #参数从0位置开始写（如果参数只有部分在这里也是从0开始写，写自己实际贡献的数量）
    insertion_offset: int
    # 本 rank 实际接收该参数多少个元素
    contribution:     int

def _build_partition_info(
    params: List[torch.nn.Parameter],
    partition_size: int,
    partition_id: int,
) -> Tuple[List[_ParamPartitionInfo], List[torch.nn.Parameter], int]:
    
    
    part_start = partition_id * partition_size
    part_end   = part_start + partition_size

    in_part:  List[_ParamPartitionInfo] = []
    not_part: List[torch.nn.Parameter]  = []

    current_index   = 0
    insert_offset   = 0  # 在 grad_partition_buffer 里的游标

    for param in params:
        n         = param.numel()
        param_end = current_index + n

        overlap_start = max(current_index, part_start)
        overlap_end   = min(param_end,   part_end)

        if overlap_end <= overlap_start:
            # 完全不在本 partition
            not_part.append(param)
        else:
            contribution      = overlap_end - overlap_start
            grad_start_offset = overlap_start - current_index  # 参数内部偏移

            in_part.append(_ParamPartitionInfo(
                param             = param,
                flat_offset       = current_index,
                grad_start_offset = grad_start_offset,
                insertion_offset  = insert_offset,
                contribution      = contribution,
            ))
            insert_offset += contribution

        current_index += n

    first_offset = in_part[0].grad_start_offset if in_part else 0
    return in_part, not_part, first_offset


class BucketManager:
    """
    管理两块预分配的连续梯度 buffer（ipg_buffer[0/1]），
    实现 backward 梯度累积与 all-reduce 通信的 overlap。
    """

    def __init__(
        self,
        bucket_size: int,
        dtype:       torch.dtype,
        device:      torch.device,
    ):
        self.bucket_size = bucket_size
        # 预分配两块
        self.buffers = [
            torch.empty(bucket_size, dtype=dtype, device=device),
            torch.empty(bucket_size, dtype=dtype, device=device),
        ]
        self.active_idx  = 0   # 当前写入的 buffer 下标
        self.fill        = 0   # active buffer 已填充元素数

        # 每块 buffer 对应的 (param, contribution, grad_start_offset, insertion_offset)
        # 用于 all-reduce 完成后 scatter 到 grad_partition_buffer
        self.pending = [[], []]

        # 每块 buffer 的异步通信 handle
        self.handles = [None, None]

    def add(
        self,
        param,
        param_info
    ) -> bool:
        
        n = param.numel()

        # active buffer 放不下，通知调用方先 flush
        if self.fill + n > self.bucket_size:
            return True  # need flush first

        buf    = self.buffers[self.active_idx]
        buf[self.fill:self.fill+n].copy_(param.grad.view(-1))
        #这里要把param.grad置None么？？？？？？？？是的
        param.grad = None #释放内存
        
        #只有这个param在当前rank内才有这些信息，现在计算完梯度的参数有可能不是当前rank负责
        self.pending[self.active_idx].append((param,param_info))
        self.fill += n
        return False  # not yet full

     

    def reset_pending(self) -> None:
        self.pending[0].clear()
        self.pending[1].clear()

    def reset(self) -> None:
        """zero_grad 时重置所有状态（不释放内存）。"""
        self.active_idx = 0
        self.fill       = 0
        self.handles    = [None, None]
        self.reset_pending()


class ZeRO2Optimizer:
    '''
    in-place 梯度操作
    双桶buffer 用于异步
    '''
    def __init__(
        self,
        params,
        optimizer_cls,
        reduce_bucket_size, #元素数
        allgather_bucket_size, #元素数
       
        gradient_accumulation_steps, #累积梯度更新步数

        **optimizer_kwargs,
    ):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.reduce_bucket_size = int(reduce_bucket_size)
        self.allgather_bucket_size = int(allgather_bucket_size)

        self.micro_step = 0
        self.gradient_accumulation_steps = gradient_accumulation_steps

 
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
        ) = _build_partition_info(all_params, self.partition_size, self.rank)

        #分配当前rank的梯度内存 此时还没有绑定任何参数
        #这里是存放all_reduce后的梯度
        self.grad_partition_buffer = torch.zeros(
            self.partition_size,
            dtype=self.flatten.dtype,
            device=self.flatten.device,
        )
        #这里需要当前rank负责的参数与参数info的字典
        self._param_info_map: Dict[int, tuple] = {}
       
        for i, param_info in enumerate(self.params_in_partition):
            # 每个 param 对应 grad_partition_buffer 里的一段 view
            # 第一个 param 可能只贡献尾部（first_offset），后续 param 从头贡献
            #注意这里用 id(param)是因为前面分配flatten的内存在训练期间不变
            param = param_info.param
            self._param_info_map[id(param)] = param_info

        self.optimizer = optimizer_cls([self.rank_partition], **optimizer_kwargs)

        #分多少个桶及当前rank对每桶贡献元素量
        self._num_shards, self._shard_size = self._calc_shards()

        self.send_buf = torch.zeros(
                self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
        self.recv_buf = torch.empty(
                self.world_size * self._shard_size,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )

        self._bucket = BucketManager(bucket_size=self.reduce_bucket_size, dtype=self.flatten.dtype, device=self.flatten.device)
       
       
        self._grad_hooks = []
        #给每个参数注册hook
        self._register_grad_hooks()

    def _register_grad_hooks(self):
        for param in self.all_params:
            if param.requires_grad:
                h = param.register_post_accumulate_grad_hook(self._make_hook(param))
                self._grad_hooks.append(h)

    def _make_hook(self, param):
        def hook(*_):
            if param.grad is None:
                return
            pid = id(param)
            info = self._param_info_map.get(pid, None)
            self._add_to_bucket(param, info)
        return hook
    
    def _add_to_bucket(self, param, info):
        """将梯度加入桶，桶满时同步"""
        full = self._bucket.add(param, info)
        if full:
            self.flush(async_op=True)
            #写入新的桶
            full2 = self._bucket.add(param, info)
            #当前桶太小，一个参数都塞不下，增加桶大小
            assert not full2, "contribution > bucket_size，请增大 reduce_bucket_size"


    #这里只能支持异步的情况，async_op=False会有问题
    def flush(self, async_op: bool = True) -> None:
        """Launch all-reduce on active buffer，然后 flip index。"""
        if self._bucket.fill == 0:
            return

        cur  = self._bucket.active_idx
        nxt  = 1 - cur

        # 确保下一块 buffer 上次的通信已结束（否则数据还在被网络读）
        if self._bucket.handles[nxt] is not None:
            self._bucket.handles[nxt][0].wait()
            
            self._scatter_to_buffer_grads(self._bucket.handles[nxt][1],self._bucket.pending[nxt])
            self._bucket.handles[nxt] = None
            self._bucket.pending[nxt].clear()



        flat = self._bucket.buffers[cur].narrow(0, 0, self._bucket.fill)
        #这里如果同步的话，hanle为None,数据无法走scatter函数了，如果要同步的话，可以if else 分开，同步后立刻scatter
        
        handle = dist.all_reduce(flat, op=dist.ReduceOp.AVG, async_op=async_op)
        if async_op:
            self._bucket.handles[cur] = (handle, flat)
        else:
            self._scatter_to_buffer_grads(flat, self._bucket.pending[cur])
            self._bucket.pending[cur].clear()

        # flip
        self._bucket.active_idx = nxt
        self._bucket.fill       = 0
    
                

    def _scatter_to_buffer_grads(
        self,
        flat_grad,
        param_list,
    ):
        bucket_cursor = 0
        for param, param_info in param_list:
            n = param.numel()
            if param_info is None: #这个参数不在当前rank负责范围内，不用写回
                bucket_cursor += n
                continue

            param_grad_flat = flat_grad[bucket_cursor : bucket_cursor + n]#bucket里取出完整参数
            #取当前rank负责的参数元素
            if param_info.grad_start_offset > 0:
                src = param_grad_flat[param_info.grad_start_offset: param_info.grad_start_offset + param_info.contribution]
            else:
                src = param_grad_flat[:param_info.contribution]
            
            self.grad_partition_buffer[param_info.insertion_offset : param_info.insertion_offset + param_info.contribution].add_(src)
            bucket_cursor += n
       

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
            # send_buf = torch.zeros(
            #     self._shard_size,
            #     dtype=self.flatten.dtype,
            #     device=self.flatten.device,
            # )
            # 直接从 rank_partition 取最新值
            self.send_buf[:actual_len].copy_(
                self.rank_partition.narrow(0, shard_start, actual_len)
            )
 
            # self.recv_buf = torch.empty(
            #     self.world_size * self._shard_size,
            #     dtype=self.flatten.dtype,
            #     device=self.flatten.device,
            # )
            dist.all_gather_into_tensor(self.recv_buf, self.send_buf)
 
            # 将所有 rank 的结果写回 flatten 对应位置
            # 本 rank 的段也在这里完成写回，param.data view 自动感知
            for r in range(self.world_size):
                dst_start = r * self.partition_size + shard_start#该rank负责的当前桶数据在flatten中的起始位置
                src_start = r * self._shard_size#该rank负责的当前桶数据在all-gather后的recv_buf的起始位置
                self.flatten.narrow(0, dst_start, actual_len).copy_(
                    self.recv_buf[src_start : src_start + actual_len]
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
        # self.grad_partition_buffer.zero_()
        self._bucket.reset()
        # self.handles.clear()
    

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
        self.flush(async_op=True) #这里可以异步，后面有handle处理兜底

        #处理非None handle
        for i in range(2):
            if self._bucket.handles[i] is not None:
                self._bucket.handles[i][0].wait()
                self._scatter_to_buffer_grads(self._bucket.handles[i][1],self._bucket.pending[i])
                self._bucket.handles[i] = None
                self._bucket.pending[i].clear()


        self.micro_step += 1
 
        # ── Step 2: 组装本分区梯度 ─────────────────────────────────────────
        # self.rank_partition.grad = self._build_partition_grad()
        # 不需要从param里组装了,直接从梯度buffer里取, 一一对应的
        

        # ── Step 3: 底层优化器更新本分片 ──────────────────────────────────
        if self.micro_step % self.gradient_accumulation_steps != 0:
            # self.grad_partition_buffer.zero_()

            return
        self.grad_partition_buffer.div_(self.gradient_accumulation_steps)
        self.rank_partition.grad = self.grad_partition_buffer.clone()
        self.optimizer.step()
        # ── Step 4: padding 防御性清零 ─────────────────────────────────────
        # padding 仅出现在最后一个 rank 的分区末尾
        # AdamW weight decay 对零值参数无害，但防御未来初始化方式改变
        if self.padding_size > 0 and self.rank == self.world_size - 1:
            self.rank_partition.data[-self.padding_size:].zero_()
 
        # ── Step 5: 分桶 all-gather，写回 flatten，param.data 自动同步 ─────
        self._bucketed_allgather()
        self.rank_partition.grad = None
        self.grad_partition_buffer.zero_()
       
 

#todo:先介绍：bucket packing 当前fill ratio 有时会不到100%可以考虑把param split放到两个bucket里
#更细粒度 overlap（partition级）
#graph-aware 调度
#grad accumulation及混合精度支持

