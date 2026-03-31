'''
功能：分桶同步梯度，减少通信发起频率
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
        self.flat_grad = None
    
    def reset(self):
        self.count = len(self.params)
        self.flat_grad = None
    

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
                grads = []
                for p in bucket.params:
                    if p.grad is not None:
                        grads.append(p.grad)
                    else:
                        grads.append(torch.zeros_like(p.data))
                #这里有点不利索，拼好，还要再解开
                bucket.flat_grad = torch._utils._flatten_dense_tensors(grads)
                handle = dist.all_reduce(bucket.flat_grad, op=dist.ReduceOp.SUM, async_op=True)
                self.handles.append((handle, bucket))
        return hook

    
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


            bucket.flat_grad /= self.world_size

            # 拆分回原来的各个梯度张量
            grads_ref = [p.grad if p.grad is not None
                        else torch.zeros_like(p.data)
                        for p in bucket.params]
            synced_grads = torch._utils._unflatten_dense_tensors(
                bucket.flat_grad, grads_ref
            )

            # 写回每个参数的 .grad
            for p, g in zip(bucket.params, synced_grads):
                if p.grad is not None:   # 冻结参数不写回
                    p.grad = g
            bucket.reset()
        self.handles.clear()







