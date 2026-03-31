'''
功能：对ddp_bucket_v1.py中桶梯度部分进行优化，
v1中在all_reduce前要把桶内的参数梯度flatten到一起后传输，同步后unflatten处理，再赋值给每个参数梯度
过程不够简洁
这个脚本中通过在bucket里开辟一块buffer，让该桶里的每个参数梯度指向buffer对应位置
'''
import os
import math
import torch
import torch.nn as nn
import torch.distributed as dist

class Bucket():
    def __init__(self, params):
        self.params = params
        self.count = len(params)
        total_size = sum(p.numel() for p in params)
        self.buffer = torch.zeros(total_size, dtype=params[0].dtype, device=params[0].device)

        for i, p in enumerate(params):
            p.grad = self.buffer[i * p.numel(): (i+1) * p.numel()].view(p.shape)


    
    def reset(self):
        self.count = len(self.params)
        self.buffer.zero_()
    

class BucketDDP(nn.Module):
    def __init__(self, module: nn.Module, bucket_size_mb: float = 25.0):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        grad_bytes = 4 #float32
        self.bucket_nums = bucket_size_mb * 1024 * 1024 / grad_bytes

        #确保每个rank上的参数都一致
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        dist.barrier()

        #分桶
        self.buckets = self._build_buckets()

        #每个parma 对应哪个桶
        self.param_to_bucket={}
        for bucket in self.buckets:
            for param in bucket.params:
                self.param_to_bucket[param] = bucket
        
        #注册hook
        self.handles = []
        for param in self.module.parameters():
            if param.requires_grad:
                #每个rank上的参数在自己卡上计算完梯度，就会触发hook
                #对每个参数注册了一个函数，在达到特定条件（计算完该参数的所有梯度贡献）时被触发调用
                hook_handle = param.register_post_accumulate_grad_hook(
                    self._make_hook(param)
                )

    def _make_hook(self,param):
        def hook(*_):
            if param.grad is None:
                return

            
            self.param_to_bucket[param].count -= 1
            if self.param_to_bucket[param].count == 0:
                #传输这个桶里的参数梯度,首先要拿到这个桶里的所有梯度
                bucket = self.param_to_bucket[param]
                handle = dist.all_reduce(bucket.buffer, op=dist.ReduceOp.AVG, async_op=True)
                self.handles.append((handle, bucket))
        return hook

    #写完zero2在看这里的分桶方式不顺眼了,这些桶同时存在，只有当桶里最后一个参数梯度更新完才触发同步
    def _build_buckets(self):

        buckets = []
        cur_params = []
        cur_nums = 0

        all_params = list(self.module.parameters())
        for param in reversed(all_params):
            param_nums = param.numel()

            if cur_nums + param_nums > self.bucket_nums and cur_nums > 0:
                buckets.append(Bucket(cur_params))
                cur_params = []
                cur_nums = 0
            cur_params.append(param)
            cur_nums += param_nums

        if len(cur_params)>0:
            buckets.append(Bucket(cur_params))

        return buckets
    
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        #wait 操作，在step()操作前，确保所有参数的梯度都已经更新完毕

        for handle, bucket in self.handles:
            handle.wait()
            bucket.reset()
        self.handles.clear()

#todo 正确性验证





