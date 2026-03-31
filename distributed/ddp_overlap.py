'''
功能是backward过程中，每完成一个参数梯度计算后，既触发该参数的梯度同步（all_reduce）,
#同时，其他参数继续反向传播计算梯度
#通信时间被隐藏在计算时间了，达到计算和通信并行的目的
'''
import os
import torch
import torch.nn as nn
import torch.distributed as dist
class OverlapDDP(nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        self.world_size = dist.get_world_size()
        #确保每个rank上的参数都一致
        for param in self.module.parameters():
            dist.broadcast(param.data, src=0)
        dist.barrier()
        #对每个参数注册一个hook,当该参数的梯度累积计算完成时触发异步all_reduce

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
            handle = dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, async_op=True)
            self.handles.append((handle, param))
        return hook

        
    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        #wait 操作，在step()操作前，确保所有参数的梯度都已经更新完毕

        for handle, param in self.handles:
            handle.wait()
            param.grad /= self.world_size
        self.handles.clear()

#待优化：bucket \ reduce_scatter+all_gather \ stream        



