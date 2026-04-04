import math
import torch
import torch.nn as nn
from typing import List, Set, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque
from enum import Enum
import torch.distributed as dist
import sys
import collections
import itertools
import types

FWD_MODULE_STACK = list()

def is_zero_param(parameter):
    if not torch.is_tensor(parameter):
        return False
    return hasattr(parameter, 'ds_id')

def z3_leaf_module(model: torch.nn.Module) -> bool:
    return hasattr(model, '_z3_leaf') and model._z3_leaf

###external 遍历容器
def init_external_params(module):
    if not hasattr(module, '_external_params'):
        module._external_params = {}

        def external_parameters(self):
            return self._external_params.items()

        def all_parameters(self):
            return itertools.chain(self.named_parameters(recurse=False), self.ds_external_parameters())

        module.ds_external_parameters = types.MethodType(external_parameters, module)
        module.all_parameters = types.MethodType(all_parameters, module)

#将参数注册为某个module的外部参数
def register_external_parameter(module, parameter):
    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params'):
        init_external_params(module)

    key = id(parameter) 
    module._external_params[key] = parameter

#注销某个module的外部参数
def unregister_external_parameter(module, parameter):
    if not isinstance(parameter, torch.nn.Parameter):
        raise RuntimeError('Parameter is not a torch.nn.Parameter')

    if not hasattr(module, '_external_params') or id(parameter) not in module._external_params:
        raise RuntimeError('Parameter is not a registered external parameter of module.')

    key = id(parameter)
    del module._external_params[key]

class ZeroParamStatus(Enum):
    AVAILABLE = "AVAILABLE"          # 参数完整可用 (all-gather 完成)
    NOT_AVAILABLE = "NOT_AVAILABLE"  # 参数已被切分，只有 ds_tensor 片段
    INFLIGHT = "INFLIGHT"           # all-gather 已发起，尚未完成

def _aligned_size(numel: int, world_size: int) -> int:
    """
    确保总元素数能被 world_size 整除，不足则 padding 0
    """
    remainder = numel % world_size
    padding = (world_size - remainder) if remainder else 0
    return numel + padding

def _partition_param(
    param: nn.Parameter,
    rank: int,
    world_size: int
):
    """
    按参数切片，每个rank只负责一个参数的部分元素
    核心逻辑:
      1. 计算 aligned_size = ds_numel + padding，使之能被 world_size 整除
      2. partition_size = aligned_size // world_size
      3. 当前 rank 取 [start, start + partition_size) 的切片
      4. 释放原始 param.data，只保留 ds_tensor
    """
    if hasattr(param, "ds_status") and param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
        return  # 已切分

    device = param.ds_tensor.device if hasattr(param, 'ds_tensor') else param.device
    tensor_size = _aligned_size(param.ds_numel, world_size)
    partition_size = tensor_size // world_size
    param.ds_numel_aligned = tensor_size
    param.ds_tensor_numel = partition_size

    start = partition_size * rank
    end = start + partition_size

    one_dim = param.data.detach().contiguous().view(-1)
    partitioned = torch.zeros(partition_size, dtype=param.dtype, device=device)

    with torch.no_grad():
        if start < param.ds_numel:
            # 计算实际可拷贝的长度，防止 end 超出 ds_numel
            copy_end = min(end, param.ds_numel)
            copy_size = copy_end - start
            
            # 将原数据拷贝到分片中
            partitioned.narrow(0, 0, copy_size).copy_(
                one_dim.narrow(0, start, copy_size)
            )

            param.ds_tensor = partitioned 
    param.ds_status = ZeroParamStatus.NOT_AVAILABLE

    # 释放原始数据，只保留一个标量占位，节省内存,
    param.data = torch.empty(0, dtype=param.dtype, device=device)

def _iter_params_for_module(module: nn.Module,recurse=False):
    """
    """
    # 直接参数 
    for name, p in module.named_parameters(recurse=recurse):
        if hasattr(p, 'ds_id'):
            yield p
    # 外部参数 
    for name, p in module.ds_external_parameters():
        if hasattr(p, 'ds_id'):
            yield p


class AllGatherCoalescedHandle:
    """
    持有 all-gather 的异步句柄和相关元数据。
    wait() 方法完成同步并将 flat_tensor 重组回各个参数。
    """

    def __init__(
        self,
        allgather_handle,
        params: List[nn.Parameter],
        partitions: List[torch.Tensor],  # world_size 个 partition 视图
        world_size: int,
    ):
        self.allgather_handle = allgather_handle
        self.params = params
        self.partitions = partitions
        self.world_size = world_size
        self.complete = False

    def wait(self):
        """
        核心逻辑：
          - 遍历每个参数
          - 从每个 rank 的 partition 中，以 param_offset 为偏移，
            narrow 出该参数在该 rank 中的分片
          - torch.cat 拼接所有 rank 的分片 → 还原完整参数
          - param_offset 在参数间累加
        """
        if self.complete:
            return

        self.allgather_handle.wait()#等待gather通信完成
        param_offset = 0
        #恢复完整的param元素
        for param in self.params:
            assert param.ds_status == ZeroParamStatus.INFLIGHT, \
                f"expected param {param.ds_id} to be INFLIGHT, got {param.ds_status}"

           
            parts: List[torch.Tensor] = []
            ds_tensor_numel = param.ds_tensor_numel
            #该参数在所有rank里都有一部分，遍历所有的rank取出合并
            for rank in range(self.world_size):
                # param_start: 该 rank 负责的分片在原始参数中的起始位置
                param_start = rank * ds_tensor_numel

                if param_start < param.ds_numel:
                    # 实际要拷贝的元素数 (最后一个 rank 可能不足 ds_tensor_numel)
                    copy_numel = min(param.ds_numel - param_start, ds_tensor_numel)
                    # 从该 rank 的 partition 视图中，以 param_offset 偏移，取 copy_numel 个元素
                    part = self.partitions[rank].narrow(0, param_offset, copy_numel)
                    parts.append(part)
            
            param.data = torch.cat(parts).view(param.ds_shape).to(param.ds_tensor.device)
            param.ds_status = ZeroParamStatus.AVAILABLE
            

            #param切片数偏移
            param_offset += ds_tensor_numel

        self.complete = True

class PartitionedParameterCoordinator:
    """
    职责:
      - fetch_sub_module: 在 submodule forward 前收集参数
      - release_sub_module: 在 submodule forward 后释放参数
      - prefetch: 预取下一个 submodule 的参数
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        prefetch_bucket_sz: int = 50000000,
        max_reuse_distance: int = 1000000000,
        max_live_parameters: int = 1000000000,
    ):
        self.rank = rank
        self.world_size = world_size
        self.prefetch_bucket_sz = prefetch_bucket_sz
        self.max_reuse_distance = max_reuse_distance
        self.live_param_numel = 0 #当前完整参数量
        self.max_live_parameters = max_live_parameters#设置最大完整参数量

        #trace 相关
        self._is_trace_complete: bool = False
        self._step_id: int = 0  # 当前 forward 中的 module 的调度顺序   
        self.submodule_order = [] #[module1,module2,...]
        self.param_order = collections.deque()
        #冻结的原始记录，用于每次 forward 前重建 param_order
        self._frozen_param_order: List[Tuple[nn.Parameter, int]] = []


        self.step_id_module_fetched_for = {} #{module1:[step_id,step_id]}
        self.inflight_param_handle = {}
        
        # trace_idx → {ds_id → 下次使用的 trace_idx}
        self.param_next_use: Dict[int, Dict[int, int]] = {}
  

    def reset_step(self):
        #每次forward 开始调用前
        self.inflight_param_handle.clear()
        self._step_id = 0
        self.live_param_numel = 0
        if self._is_trace_complete:
            self.param_order = collections.deque(self._frozen_param_order)




    def trace_complete(self):
        #第一次forward 调用后，冻结trace
        if self._is_trace_complete:
            return
        self._is_trace_complete = True
        self._frozen_param_order = list(self.param_order)
        self._compute_next_use_dist()
        
  

    def all_gather_coalesced(
        self,
        params: List[nn.Parameter],
        rank: int,
        world_size: int,
    ) -> AllGatherCoalescedHandle:
        """
        流程:
        1. 按 ds_id 排序参数 (确保所有 rank 顺序一致) 
        2. 计算 partition_sz = sum(每个参数的 ds_tensor_numel)
        3. 分配 flat_tensor (大小 = partition_sz * world_size)
        4. 将 flat_tensor 切成 world_size 个 partition 视图
        5. 当前 rank 把自己的 ds_tensor 们 concat 到自己的 partition 槽
        6. 发起 all_gather_into_tensor
        7. 返回 handle，调用 wait() 后重组参数
        """
        #保证所有rank顺序一致
        params = sorted(params, key=lambda p: p.ds_id)
 
        # 标记所有参数为 INFLIGHT
        for p in params:
           
            assert p.ds_status == ZeroParamStatus.NOT_AVAILABLE, \
                f"param {p.ds_id} must be NOT_AVAILABLE, got {p.ds_status}"
            p.ds_status = ZeroParamStatus.INFLIGHT

        partition_sz = sum(p.ds_tensor_numel for p in params)

        flat_tensor = torch.zeros(
            partition_sz * world_size,
            dtype=params[0].dtype,
            device=params[0].ds_tensor.device
        )

        #建立partitions与flat_tensor的对应关系，
        #通信后flat_tensor里被所有rank填充，当前rank通过partitions即可取得所有gather后的数据
        partitions: List[torch.Tensor] = []
        for i in range(world_size):
            partitions.append(flat_tensor.narrow(0, partition_sz * i, partition_sz))

        # 当前 rank 将自己负责的所有参数分片 concat 到对应的 partition 槽
        torch.cat(
            [p.ds_tensor for p in params],
            out=partitions[rank],
        )
        #句柄生命周期管理
        handle = dist.allgather_into_tensor(flat_tensor, partitions[rank])

        return AllGatherCoalescedHandle(
            allgather_handle=handle,
            params=params,
            partitions=partitions,
            world_size=world_size,
        )
    def record_trace(self, sub_module: nn.Module) -> None:
        """adds sub module to trace"""
        
        self.submodule_order.append(sub_module)
        #后续更新 给sub_module添加.ds_id属性，取代id(sub_module)
        if id(sub_module) not in self.step_id_module_fetched_for:
            self.step_id_module_fetched_for[id(sub_module)] = []

        self.step_id_module_fetched_for[id(sub_module)].append(self._step_id)

  
        for param in sorted(set(_iter_params_for_module(sub_module, recurse=z3_leaf_module(sub_module))), key=lambda p: p.ds_id):
            self.param_order.append((param, self._step_id))

    def _compute_next_use_dist(self):
        """
        内部方法反向遍历 param_order
        对每个 (param, step_id) 记录该参数下次被使用的 step_id
        """
        self.param_next_use.clear()
    
        update_param_step = {}
        for i in range(len(self.param_order)-1,-1,-1):
            param, trace_id = self.param_order[i]

            if trace_id not in self.param_next_use:
                self.param_next_use[trace_id] = {}
            if param.ds_id in update_param_step:
                self.param_next_use[trace_id][param.ds_id]=update_param_step[param.ds_id]
            else:
                self.param_next_use[trace_id][param.ds_id] = None
            update_param_step[param.ds_id] = trace_id
            

    @torch.no_grad()
    def fetch_sub_module(self, sub_module: nn.Module, forward: bool = True):
        """
        流程:
          1. 录制 trace（第一次 forward）
          2. 检查是否有参数在 inflight（prefetch 命中）
          3. 对未命中参数发起gather,并阻塞等待完成
          4. 发起下轮 prefetch（trace 完成后）
        """
        # 保存当前 step_id，用于 release 时查询
        current_step = self._step_id

        #录制
        if not self._is_trace_complete:
            self.record_trace(sub_module)
        #
        is_leaf = z3_leaf_module(sub_module)
        params_to_fetch = list(_iter_params_for_module(sub_module, is_leaf))
        
        #检查是否有参数在inflight 
        for p in params_to_fetch:
            if p in self.inflight_param_handle:
                handle = self.inflight_param_handle.pop(p)
                handle.wait()#wait里会把一同组参数都处理完 ds_status状态也在wait里完成
                if p.ds_status == ZeroParamStatus.AVAILABLE:
                    self.live_param_numel += p.ds_numel
                    p.ds_active_sub_modules.add(id(sub_module))

        #处理没有命中的参数
        params_need_gather = [] 
        for p in params_to_fetch:
            if not hasattr(p, 'ds_id'):
                continue           
            if not p.ds_persist and p.ds_status == ZeroParamStatus.NOT_AVAILABLE:
                params_need_gather.append(p)

        if params_need_gather:    
            handle = self.all_gather_coalesced(
                params=params_need_gather,
                rank=self.rank,
                world_size=self.world_size,
            )
            handle.wait() #当前fetch要阻塞等通信完成
            for p in params_need_gather:
                self.live_param_numel += p.ds_numel
                p.ds_active_sub_modules.add(id(sub_module))
        
        #发起预取
        #录制未完成 不做prefetch
        if not self._is_trace_complete:
            self._step_id += 1
            return

        
        #删除旧step下的参数
        while self.param_order and self.param_order[0][1] <= current_step:
            self.param_order.popleft()

        if self.prefetch_bucket_sz > 0:
            max_params_to_prefetch = min(self.max_live_parameters - self.live_param_numel,
                                            self.prefetch_bucket_sz)
            params_to_prefetch = []
            seen_param_ids = set()

            numel_prefetching = 0
            while self.param_order and numel_prefetching < max_params_to_prefetch:
                param_in_trace = self.param_order.popleft()
                param, trace_id = param_in_trace
                do_prefetch = param.ds_status == ZeroParamStatus.NOT_AVAILABLE
                if param in seen_param_ids:
                    # Avoid duplicates
                    do_prefetch = False
               
                if do_prefetch:
                    params_to_prefetch.append(param)
                    seen_param_ids.add(param.ds_id)

                    numel_prefetching += param.ds_numel

            if params_to_prefetch:
                handle = self.all_gather_coalesced(
                params=params_to_prefetch,
                rank=self.rank,
                world_size=self.world_size,
                )
                for param in params_to_prefetch:
                    #这里不会冲突，只有NOT_AVAILABLE的参数会进行prefetch,如果某个参数已经在
                    #self.inflight_param_handle里的那这个参数的状态一定是INFLIGHT
                    self.inflight_param_handle[param] = handle 

        self._step_id += 1
    

    @torch.no_grad()
    def gather_external_param(self, param: nn.Parameter, module_to_register: nn.Module):
        """
        对单个外部参数执行 all_gather，用于处理 forward 输出中的外部参数。

        Args:
            param: 需要 gather 的外部参数
            module_to_register: 该参数将要注册到的目标模块
        """
        if not hasattr(param, 'ds_id'):
            return

        # 如果参数是 persistent 或已经 available，无需 gather
        if param.ds_persist or param.ds_status == ZeroParamStatus.AVAILABLE:
            param.ds_active_sub_modules.add(id(module_to_register))
            return

        # 检查是否在 inflight 中（被预取）
        if param in self.inflight_param_handle:
            handle = self.inflight_param_handle.pop(param)
            handle.wait()
            if param.ds_status == ZeroParamStatus.AVAILABLE:
                self.live_param_numel += param.ds_numel
                param.ds_active_sub_modules.add(id(module_to_register))
            return

        # 需要发起新的 all_gather
        if param.ds_status == ZeroParamStatus.NOT_AVAILABLE:
            handle = self.all_gather_coalesced(
                params=[param],
                rank=self.rank,
                world_size=self.world_size,
            )
            handle.wait()  # 外部参数同步等待，确保数据可用
            self.live_param_numel += param.ds_numel
            param.ds_active_sub_modules.add(id(module_to_register))

    def release_sub_module(self, sub_module: nn.Module, forward: bool = True):
        """
        forward 完成后，释放不再需要的参数 (重新 partition)。
        """
        is_leaf = z3_leaf_module(sub_module)
        params = list(_iter_params_for_module(sub_module, is_leaf))
        released = []
        for p in params:
            if p.ds_persist:
                continue  # persistent 参数不释放

            should_keep = False #trace 未完成时无 next_use 信息，默认释放
            if self._is_trace_complete:

                #因为 pre forward  后self._step_id已经更新， 所以实际对应的_step_id要减一
                next_use_step = self.param_next_use[self._step_id-1][p.ds_id]
                if next_use_step is not None and next_use_step - self._step_id <= self.max_reuse_distance + 1:
                    should_keep = True

            if should_keep:
                continue

            if p.ds_status == ZeroParamStatus.AVAILABLE:
               
                p.ds_active_sub_modules.discard(id(sub_module))
                # 只有当没有其他 submodule 还需要该参数时，才释放
                if not p.ds_active_sub_modules:
                    self.live_param_numel -= p.ds_numel
                    _partition_param(p, self.rank, self.world_size)
                    
class DeepSpeedZeRo3():
    #先只思考forward 过程中需要的参数，后面在添加梯度优化器分片需要的参数
    #
    def __init__(self,
          model: nn.Module, 
          param_persistence_threshold: int = 100000,
          model_persistence_threshold: int = sys.maxsize,
          module_granularity_threshold: int = 0,
          prefetch_bucket_size: int = 50000000,
          max_reuse_distance: int = 1000000000,
          max_live_parameters: int = 1000000000,
          zero_module_granularity_threshold: int = 0,
          ):
        

        self.rank = dist.get_rank()
        self.device = torch.device(f"cuda:{self.rank}")
        self.world_size = dist.get_world_size()
        self.model = model
        self.param_persistence_threshold = param_persistence_threshold
        self.model_persistence_threshold = model_persistence_threshold
        self.module_granularity_threshold = module_granularity_threshold

        self.forward_hooks: List = []
        self.backward_hooks: List = []


        #分片管理
        #只在初始化时将模型转成zeor-3参数
        self._zero_init_param()
        #外部参数管理
        for m in model.modules():
            init_external_params(m)


        #将边际碎树枝融合成大叶子
        if zero_module_granularity_threshold > 0:
            self.min_granularity_value = sys.maxsize
            self.min_granularity_layer = None
            self.granularity_info = set()
            self.z3_leaf_layers = []
            self._set_z3_leaf_modules_by_threshold(model, zero_module_granularity_threshold)

        #参数收集、释放、预取
        self.param_coordinator = PartitionedParameterCoordinator(
        rank=self.rank,
        world_size=self.world_size,
        prefetch_bucket_sz=prefetch_bucket_size,
        max_reuse_distance=max_reuse_distance,
        max_live_parameters=max_live_parameters,

        )
        self.setup_zero_stage3_hooks()

    #新一轮forward更新环境
    def setup_zero_stage3_hooks(self):
     
        def _start_of_forward_hook(module, *args):

            self.param_coordinator.reset_step()
        #注册 forward 结束 hook，冻结 trace
        def _end_of_forward_hook(module, input, output):
            self.param_coordinator.trace_complete()

        self.model.register_forward_pre_hook(_start_of_forward_hook)
        self.model.register_forward_hook(_end_of_forward_hook)


        #likely one of them should be enough but just to be safe
        self._register_deepspeed_module(self.model)

        #用于外部参数注册，将根模型压入栈底作为兜底
        global FWD_MODULE_STACK
        FWD_MODULE_STACK.clear()
        FWD_MODULE_STACK.append(self.model)
     

    def _zero_init_param(self):        
        ds_id_counter = 0
        total_persist_budget = 0
        for name, param in self.model.named_parameters():
            #模型初始化init_on_device="meta" 或者
            #在模型创建的 __init__ 环节通过 Context Manager 拦截
            #逐个移动到gpu上切分
            param.data = param.data.to(self.device)
            param.ds_id = ds_id_counter
            param.ds_status = ZeroParamStatus.AVAILABLE
            param.ds_shape = param.data.shape
            param.ds_numel = param.data.numel()
            param.ds_persist = False
            param.is_external_param = False

            param.ds_active_sub_modules = set()
            
          
            if param.numel() <= self.param_persistence_threshold:           
                if total_persist_budget + param.numel() <= self.model_persistence_threshold:
                    param.ds_persist = True
                    total_persist_budget += param.numel()
                   
            # 对当前rank 执行参数切分
            if not param.ds_persist:
                _partition_param(param, self.rank, self.world_size)
            ds_id_counter += 1

    def _register_deepspeed_module(self, module, count=[0]):
        my_count = count[0]
        module.ds_id = my_count #统计修剪后的模型(树)的(小module已逻辑融合)节点树
        #将新叶子节点下的所有参数（包括下层所有小的子模块）指向的叶子module都标记为当前这个module
        if hasattr(module, '_z3_leaf') and module._z3_leaf:
            for param in module.parameters():
                param.ds_z3_leaf_module = module
        else:
            #如果当前module不是新叶子，递归找到该子树下的所有新叶子
            for child in module.children():
                count[0] = count[0] + 1
                self._register_deepspeed_module(child, count=count)

        @torch.compiler.disable
        def _pre_forward_module_hook(module, *args):
            self.pre_sub_module_forward_function(module)
        
        def _post_forward_module_hook(module, input, output):
            global FWD_MODULE_STACK
            FWD_MODULE_STACK.pop()

            #整理output格式 提取成tensor列表
            if output is None:
                output = []
            elif not isinstance(output, (list, tuple)):
                if torch.is_tensor(output):
                    output = [output]
                else:
                    #print(f'got UNKNOWN type {type(output)}')
                    outputs = []
                    output = output if isinstance(output, dict) else vars(output)
                    for name, val in output.items():
                        if not name.startswith('__') and torch.is_tensor(val):
                            outputs.append(val)
                    output = outputs
            
            for item in filter(lambda item: is_zero_param(item), output):
                key = id(item)
                actual_external_param = item
                #如果参数不属于任何后续module的外参数
                if not any(key in m._external_params for m in FWD_MODULE_STACK):
                    
                    actual_external_param.is_external_param = True
                    module_to_register = FWD_MODULE_STACK[-1]

                    #如果这个参数是当前module的外部参数，注销 该module的forward已完成，由下一个module来管理这个外部参数
                    if key in module._external_params:
                        unregister_external_parameter(module, actual_external_param)

                    #注册到当前module的下一个module上
                    register_external_parameter(module_to_register, actual_external_param)

                    # 对外部参数执行 all_gather
                    # gather_external_param 内部会：
                    # 1. 检查参数状态，如果已经 AVAILABLE 则跳过
                    # 2. 检查是否在 inflight（预取命中），命中则 wait
                    # 3. 否则发起新的 all_gather 并同步等待
                    # 4. 更新 live_param_numel（通信完成后累加）
                    # 5. 更新 ds_active_sub_modules（添加目标模块 id）
                    self.param_coordinator.gather_external_param(actual_external_param, module_to_register)
                
            self.post_sub_module_forward_function(module)
        self.forward_hooks.append(module.register_forward_pre_hook(_pre_forward_module_hook))
        self.forward_hooks.append(module.register_forward_hook(_post_forward_module_hook))
       
        
    @torch.no_grad()
    def pre_sub_module_forward_function(self, sub_module):

        global FWD_MODULE_STACK
        FWD_MODULE_STACK.append(sub_module)
        
        self.param_coordinator.fetch_sub_module(sub_module, forward=True)

    @torch.no_grad()
    def post_sub_module_forward_function(self, sub_module):
            
        self.param_coordinator.release_sub_module(sub_module, forward=True)
    


    def _set_z3_leaf_modules_by_threshold(self, module, zero_module_granularity_threshold):

        self._get_granularity_recursively(module)
       
        granularity_treshhold = max(zero_module_granularity_threshold, self.min_granularity_value * 1.05)

        self._set_leaf_by_threshold_preorder(module, granularity_treshhold)
        
        
    
    def _get_granularity_recursively(self, module):
        """This function is used to recursively obtain the granularity of each module."""

        # avoid setting as leaf for particularly large models, even if the granularity is very small
        # an oversized leaf module increases the number of live parameters, introducing memory overhead
        Z3_MAX_LEAF_SIZE = 1e9

        if not list(module.parameters()):
            # skip Modules without parameters, such as GELU, etc.
            module.ds_model_granularity = sys.maxsize
            return 0, 0

        num_layers = 0
        num_params = 0
        num_params += sum(p.ds_numel for p in module.parameters(recurse=False))
        if not any(module.children()):
            # torch leaf module
            module.ds_model_granularity = sys.maxsize
            return 1, num_params

        for child in module.children():
            layers_in_child, params_in_child = self._get_granularity_recursively(child)
            num_layers += layers_in_child
            num_params += params_in_child

        if module.__class__.__name__ in torch.nn.modules.container.__all__:
            # Do not set container modules like ModuleList as leaf modules
            # as this will prevent hooks from being set on their children
            # and they may do not invoke the forward method
            module.ds_model_granularity = sys.maxsize
            return num_layers, num_params

        num_layers += 1
        ds_model_granularity = (num_params // num_layers) if num_params <= Z3_MAX_LEAF_SIZE else sys.maxsize
        module.ds_model_granularity = ds_model_granularity
        # module.ds_model_num_layers = num_layers
        # module.ds_model_num_params = num_params
        if self.min_granularity_value > ds_model_granularity:
            self.min_granularity_value = ds_model_granularity
            self.min_granularity_layer = module.__class__.__name__
        self.granularity_info.add(f"{module.__class__.__name__.ljust(30)}|{str(ds_model_granularity).rjust(20)}")

        return num_layers, num_params

    def _set_leaf_by_threshold_preorder(self, module, granularity_treshhold):
        '''Set modules as leaf modules based on the threshold, prioritizing parent nodes.'''

        num_params = sum(p.ds_numel for p in module.parameters())
        if num_params == 0:
            # skip Modules without parameters, such as GELU, etc.
            return
        if module.ds_model_granularity <= granularity_treshhold:
            module._z3_leaf = True
            self.z3_leaf_layers.append(module)
            return

        for sub_module in module.children():
            self._set_leaf_by_threshold_preorder(sub_module, granularity_treshhold)
