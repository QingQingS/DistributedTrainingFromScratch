'''
功能：优化器切片
1. 什么时候切片？在模型初始化后，优化器函数时，对标准库优化器函数进行warp,
   让每个进程上的优化器只负责一部分参数
2. 在每个rank上，更新当前rank上分到的优化器状态对应的参数，然后all_gather这部分参数，
   让其他rank上的这部分参数也同步更新
'''
import torch
from torch import nn
from torch.optim import Optimizer
import torch.distributed as dist


class ToyModel(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=128, output_dim=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

def get_shard(params, rank, world_size):

   shard_params = []
   for i, param in enumerate(params):
      if i % world_size == rank:
         shard_params.append(param)

   return shard_params

def sharding_broadcast():
   #只写了大概的流程，有很多bug,不能跑，当个伪代码看
   rank = int(os.environ['RANK'])
   world_size = dist.get_world_size()
   dist.init_process_group(backend='nccl', rank=rank, world_size=world_size) 

   torch.manual_seed(42)
   model = ToyModel()
   all_params = list(model.parameters())
   rank_params = get_shard(all_params, rank, world_size)

   optimizer = torch.optim.AdamW(rank_params, lr=1e-3)

   x = torch.randn(8, 64)
   loss = model(x).sum()
   loss.backward()

   optimizer.step()
   #这里应该有问题，每个rank上的优化器只对自己负责的参数梯度清零了，
   #该rank上其他参数的梯度还在，需要清理掉
   # 这里需要重载这个函数，那需要一个类，继承官方优化器，进行各自局部参数更新功能
   optimizer.zero_grad()
   for i, p in enumerate(all_params): 
      owner = i % world_size
      #这里效率极低，每个参数都要发起一次通信请求
      dist.broadcast(p.data, src=owner)
   dist.barrier()

##########
   '''
   使用all_gather同步参数
   '''

class ShardedOptimizer:
   def __init__(self, params, #完整模型参数
                     optimizer_cls,#模型使用的优化器
                     **optimizer_kwargs, #优化器参数，如学习率
                     ）
      
      self.rank = dist.get_rank() #知道当前是哪个rank
      self.world_size = dist.get_world_size() #总共有多少个rank 
      
      self.all_params = list(params)
      #参数分配，下面的方法分配不均衡，先实现，后优化
      #每个param属于哪个rank
      self.param_owner = [i % self.world_size for i in range(len(self.all_params))]
      #当前rank负责的param
      self.rank_params = [p for p, owner in zip(self.all_params, self.param_owner) if owner == self.rank]

      self.rank_optimizer = optimizer_cls(self.rank_params, **optimizer_kwargs)

      #all gather 准备工作
      #1.找出最大的shard 有多少参数，all gather需要每个rank传输的数据量一样
      shard_size = [0] *  self.world_size
      for i,p in enumerate(self.all_params): 
         owner = i % self.world_size 
         shard_size[owner] += p.numel()

      self.max_shard = max(shard_size)
      
      #2.记录每个param的形状，unflatten时需要
      self.param_shape = [p.shape for p in self.all_params]
      self.param_numel = [p.numel() for p in self.all_params]

   def flatten_shard(self):
      #
      flat = torch.cat([p.data.flatten() for p in self.rank_params])  
      flat = torch.cat([flat, torch.zeros(self.max_shard - flat.numel(), dtype=flat.dtype, device=flat.device)])

      return flat

   #
   def unflatten_gathered(self, gathered_tensor):

      rank_acu = [0] * self.world_size

      for i, p in enumerate(self.all_params):
         owner = self.param_owner[i] #第i个参数 分配给了哪个rank
         #目的：从 gathered_tensor中拿到对应的参数
         numel = self.param_numel[i] #这个参数有多少个
         #当前rank 已经解码了多少个参数了
         acu = rank_acu[owner]
         #
         param_flat = gathered_tensor[owner][acu:acu+numel]

         p.data.copy_(param_flat.view(self.param_shape[i]))

         rank_acu[owner] += numel
   
   def zero_grad(self, set_to_none=True):
      for p in self.all_params:
         if p.grad is not None:
            if set_to_none: #可以释放梯度buffer
               p.grad = None  
            else:
               p.grad.zero_()
   

   def step(self):
      #每个rank 更新各自负责的状态和参数，然后把更新后的参数all_gather同步给其他rank,
      #让每个rank上都有一份更新后的完整的参数

      self.rank_optimizer.step()
      
      rank_flat = self.flatten_shard()
      #这里分配内存，会增加临时峰值开销
      gathered = [torch.zeros_like(rank_flat)  for _ in range(self.world_size)]

      dist.all_gather(gathered, rank_flat)

      self.unflatten_gathered(gathered)

##########
   '''
   前面的实现存在问题：1.分配不均衡 2.操作极度依赖参数顺序，不稳定
   继续优化
   预分配buffer
   bucket allgather +均衡切片
   '''
   #今天不写了，明天在写，今天剩下的时间先看
   #唯一复杂的地方就是参数如何同步

def partition_parameters(params, world_size):
   param_info = [(i, p.numel()) for i, p in enumerate(params)]
   param_info.sort(key=lambda x : x[1], reverse=True)
   shards = [[] for _ in range(world_size)] #存放每个rank的参数id
   shard_sizes = [0] * world_size #记录当前每个shard里有多个单位变量了

   for idx, num in param_info:
      rank = shard_sizes.index(min(shard_sizes)) #获取 参数量最小的rank
      shards[rank].append(idx)
      shard_sizes[rank] += num

   return shards

class Zero1Optimizer():
   def __init__(self, params, optimizer_cls, bucket_size, **optimizer_kwargs):

      
      self.rank = dist.get_rank()
      self.world_size = dist.get_world_size()
      self.all_params = list(params)

      #参数分片-均衡
      self.param_partitions = partition_parameters(self.all_params, self.world_size) #保存每个rank的参数id
      self.rank_indices = self.param_partitions[self.rank]
      self.rank_params = [self.all_params[idx] for idx in self.rank_indices]

      self.rank_optimizer = optimizer_cls(self.rank_params, **optimizer_kwargs)

      #分桶 这里如果按照每个rank上的参数来分逻辑会更复杂，
      #如何保证每个桶里包含所有rank里的参数是相对均衡的

      #这个路线写不下去了，不能接受接下的分桶策略，弃了
      #换方案，按照flatten切片,不加混合精度
#################################

def _flatten_dense_tensors(tensors):
   return torch.cat([t.contiguous().view(-1) for t in tensors])

def _unflatten_dense_tensors(flat, tensors):
   outputs, offset = [], 0
   for t in tensors:
      n = t.numel()
      outputs.append(flat[offset:offset + n].view(t.shape))
      offset += n
   return outputs


def _get_partition_info(
    params,
    partition_size,
    partition_id,
):
    """
    返回 (params_in_partition, params_not_in_partition, first_offset)

    params_in_partition     : 本分区有贡献的参数列表（可能只包含头/尾的一部分）
    params_not_in_partition : 完全不在本分区内的参数
    first_offset            : 第一个 in-partition 参数中，属于本分区的起始偏移

    对应 DeepSpeed stage_1_and_2.py 的 get_partition_info()
    """
    start = partition_id * partition_size
    end   = start + partition_size

    params_in_partition     = []
    params_not_in_partition = []
    first_offset            = 0
    current_index           = 0
    first_included          = True

    for param in params:
        n = param.numel()
        param_end = current_index + n

        if param_end <= start or current_index >= end:
            # 完全在分区之外
            params_not_in_partition.append(param)
        else:
            params_in_partition.append(param)
            if first_included:
                # 该参数在分区内开始的偏移
                first_offset = max(0, start - current_index)
                first_included = False

        current_index += n

    return params_in_partition, params_not_in_partition, first_offset
class ZeRO1Optimizer():

   def __init__(self, params, optimizer_cls, allgather_bucket_size, **optimizer_kwargs):
      
      self.rank = dist.get_rank()
      self.world_size = dist.get_world_size()
      self.allgather_bucket_size = int(allgather_bucket_size)

      all_params = [p for p in params if p.requires_grad]
      params_tensors = [p.data for p in all_params]

      total = sum(p.numel() for p in params_tensors)
      remainder = total % self.world_size
      if remainder>0:
         padding = torch.zeros(self.world_size - remainder, dtype=all_params[0].dtype, device=all_params[0].device)
         tensors_to_flatten = params_tensors + [padding]
      else:
         tensors_to_flatten = params_tensors

   
      self.flatten = _flatten_dense_tensors(tensors_to_flatten) 
      views = _unflatten_dense_tensors(self.flatten, tensors_to_flatten)

      for param, view in zip(all_params, views):
            param.data = view

      self.all_params  = all_params
      self.flat_numel  = self.flatten.numel()   #包括padding

      self.partition_size = self.flat_numel // self.world_size

      # self.partitions = [self.flatten.narrow(0, r * self.partition_size, self.partition_size)
      #       for r in range(self.world_size)]
      
      # self.rank_partition = self.partitions[self.rank]   # 本 rank

      self.rank_partition = self.flatten[
               self.rank * self.partition_size : (self.rank + 1) * self.partition_size
            ].clone().detach().requires_grad_(True)

      (
            self.params_in_partition,
            self.params_not_in_partition,
            self.first_offset,
        ) = _get_partition_info(all_params, self.partition_size, self.rank)
      
      self.optimizer = optimizer_cls(
            [self.rank_partition], **optimizer_kwargs
        )

      self._num_shards, self._shard_size = self._calc_shards()

   def _calc_shards(self):
      """
      对应 DeepSpeed utils.py 中：
            num_shards = max(1, partition_numel * world_size // allgather_bucket_size)
      """
      total_comm = self.partition_size * self.world_size   # 一次完整 all-gather 的数据量
      num_shards = max(1, total_comm // self.allgather_bucket_size)
      # shard_size = 每个 rank 在单次通信里发送的 element 数
      shard_size  = math.ceil(self.partition_size / num_shards)
      return num_shards, shard_size

   def zero_grad(self, set_to_none: bool = True):
        """清空所有参数的梯度。"""
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
   def step(self):
      """
      执行一步参数更新：
      
      分桶 all-gather，让所有 rank 拿到完整的最新参数
      """

      # 1. all-reduce梯度同步时，是同步到了all_params的grad上，
      #需要把最新梯度同步到各rank负责的参数切片rank_partition中
      #这里有bug,rank_partition是按照padding后切分的，这里的grad_flat与rank_partition未对齐
      grad_flat = _flatten_dense_tensors([p.grad for p in self.all_params])
      self.rank_partition.grad = grad_flat[
        self.rank * self.partition_size : (self.rank + 1) * self.partition_size
      ].clone()

      # 底层优化器 step（只在本 rank 的 分区上）
      self.optimizer.step()
      # 3. 把更新后的 param_shard 写回 flatten 对应位置

      self.flatten[
        self.rank * self.partition_size : (self.rank + 1) * self.partition_size
    ].copy_(self.rank_partition.data)


      #分桶 all-gather
      # self._bucketed_allgather()
      # self._shard_size
      #几个桶all-gather几次
      for shard_id in range(self._num_shards): 
         #按桶的顺序，依次从各分片中取self._shard_size的数据
         shard_start = shard_id * self._shard_size
         shard_length = min(self._shard_size, self.partition_size - shard_start)
         # 收集所有 rank 在本 shard 的发送段
         input_shard = self.flatten[
            self.rank * self.partition_size + shard_start :
            self.rank * self.partition_size + shard_start + shard_length
         ]

         output = torch.empty(
                self.world_size * shard_length,
                dtype=self.flatten.dtype,
                device=self.flatten.device,
            )
         #当前rank 当前桶部分
         # 只有自己的 shard 需要发送
         # input_shard = send_shards[self.rank]
         dist.all_gather_into_tensor(output, input_shard.contiguous())
         for r in range(self.world_size):
            global_start = r * self.partition_size + shard_start
            self.flatten.narrow(0, global_start, shard_length).copy_(
               output[r * shard_length : (r + 1) * shard_length]
            )




















   



      


