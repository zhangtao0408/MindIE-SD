#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
import os
import types
import math
import torch
import torch_npu
import torch.distributed as dist
from dataclasses import dataclass

import logging

from .plugin.share_memory import (
    device_get_bare_tgid, malloc_physical, export_to_shareable_handle,
    set_pid_to_shareable_handle, import_from_shareable_handle, reserve_mem_address_with_handle,
    memcpy_from_tensor, set_tensor_data_ptr)
logger = logging.getLogger(__name__)

@dataclass
class TensorProcessParams:
    tensor: torch.Tensor
    dtype: torch.dtype
    vir_ptr: int
    offset: int
    device: torch.device
    rank: int
    is_parameter: bool = False


GRANULARITY = 2097152
ACL_HBM_MEM = 1
ADDR_ALIGN = 64

DTYPE_SIZE = {
    torch.float16: 2,
    torch.int64: 8,
    torch.int32: 4,
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.int8: 1,
}


class ShareMemoryManager():
    def __init__(self):
        if not dist.is_initialized():
            dist.init_process_group("gloo")
        
        # get pid
        pid = device_get_bare_tgid()
        self.pid = torch.tensor([pid], dtype=torch.int64)

        # gather pids to rank 0
        world_size = dist.get_world_size()
        self.all_pids_list = []
        rank = dist.get_rank()
        if rank == 0:
            for i in range(world_size):
                if i != rank:
                    recv_pid = torch.tensor([0], dtype=torch.int64)
                    dist.recv(recv_pid, i)
                    self.all_pids_list.append(recv_pid.item())
        else:
            dist.send(self.pid, 0)
    
    def get_all_pids_list(self):
        return self.all_pids_list
        

manager = None


def get_share_memory_manager():
    global manager
    if not manager:
        manager = ShareMemoryManager()
    return manager


def _calculate_tensor_size(tensor, dtype, is_parameter=False):
    if is_parameter:
        if dtype:
            tmp_dtype = dtype
        else:
            tmp_dtype = tensor.dtype
    else:
        if tensor.dtype == torch.int64 or tensor.dtype == torch.int32 or dtype is None:
            tmp_dtype = tensor.dtype
        else:
            tmp_dtype = dtype
    tmp_size = DTYPE_SIZE[tmp_dtype]
    for i in tensor.shape:
        tmp_size *= i
    return math.ceil(tmp_size / ADDR_ALIGN) * ADDR_ALIGN


def _process_tensor(params: TensorProcessParams):
    if params.is_parameter:
        if params.dtype:
            tmp_dtype = params.dtype
            cast_tensor = params.tensor.to(params.dtype)
        else:
            tmp_dtype = params.tensor.dtype
            cast_tensor = params.tensor
    else:
        if params.tensor.dtype == torch.int64 or params.tensor.dtype == torch.int32 or params.dtype is None:
            tmp_dtype = params.tensor.dtype
            cast_tensor = params.tensor
        else:
            tmp_dtype = params.dtype
            cast_tensor = params.tensor.to(params.dtype)
    
    tensor_size = DTYPE_SIZE[tmp_dtype]
    for i in cast_tensor.shape:
        tensor_size *= i
    
    if params.rank == 0:
        memcpy_from_tensor(params.vir_ptr, cast_tensor, tensor_size, params.offset)
    
    new_tensor = torch.empty_like(cast_tensor, device=params.device)
    set_tensor_data_ptr(new_tensor, params.vir_ptr, params.offset)
    
    aligned_size = math.ceil(tensor_size / ADDR_ALIGN) * ADDR_ALIGN
    return new_tensor, aligned_size


def _calculate_total_size(module, dtype):
    size = 0
    for _, tensor in module.named_buffers():
        size += _calculate_tensor_size(tensor, dtype, is_parameter=False)
    for _, tensor in module.named_parameters():
        size += _calculate_tensor_size(tensor, dtype, is_parameter=True)
    return math.ceil(size / GRANULARITY) * GRANULARITY


def _parse_to_args(*args, **kwargs):
    device = None
    dtype = None
    memory_format = None
    non_blocking = False
    
    for arg in args:
        if isinstance(arg, torch.device):
            device = arg
        elif isinstance(arg, torch.dtype):
            dtype = arg
        elif isinstance(arg, torch.memory_format):
            memory_format = arg
        elif isinstance(arg, bool):
            non_blocking = arg
    
    if 'device' in kwargs:
        device = kwargs['device']
    if 'dtype' in kwargs:
        dtype = kwargs['dtype']
    if 'memory_format' in kwargs:
        memory_format = kwargs['memory_format']
    if 'non_blocking' in kwargs:
        non_blocking = kwargs['non_blocking']
    
    return device, dtype, memory_format, non_blocking


def _check_device_and_dtype(self, device, dtype):
    cur_device = next(self.parameters()).device
    cpu_device = torch.device("cpu")
    if cur_device == cpu_device and (device is None or device == cpu_device):
        return True, torch.nn.Module.to(self, device, dtype)
    if cur_device == torch.device("meta") or device == torch.device("meta"):
        return True, torch.nn.Module.to(self, device, dtype)
    
    device_id = torch.npu.current_device()
    npu_device = torch.device(f"npu:{device_id}")
    if cur_device == npu_device:
        raise RuntimeError("Module.to from npu is not supported now.")
    
    if dtype is not None:
        if not (dtype.is_floating_point or dtype.is_complex):
            raise TypeError('nn.Module.to only accepts floating point or complex '
                            'dtypes, but got desired dtype={}'.format(dtype))
    
    return False, None, npu_device, device_id


def memory_share_to(self, *args, **kwargs):
    device, dtype, _, _ = _parse_to_args(*args, **kwargs)
    
    cur_device = next(self.parameters()).device
    logger.debug("%s from device '%s' to device '%s' and type '%s'", 
                type(self), cur_device, device, dtype)
    
    should_fallback, fallback_result, npu_device, device_id = _check_device_and_dtype(self, device, dtype)
    if should_fallback:
        return fallback_result
    
    all_pids_list = get_share_memory_manager().get_all_pids_list()
    rank = dist.get_rank()
    
    size = _calculate_total_size(self, dtype)
    logger.debug("Allocate size %.2f MB", size / GRANULARITY * 2)
    
    if rank == 0:
        handle = malloc_physical(device_id, size)
        shareable_handle = export_to_shareable_handle(handle)
        set_pid_to_shareable_handle(shareable_handle, all_pids_list)
        shareable_handle_tensor = torch.tensor([shareable_handle], dtype=torch.int64)
        dist.broadcast(shareable_handle_tensor, src=0)
    else:
        shareable_handle_tensor = torch.empty(1, dtype=torch.int64)
        dist.broadcast(shareable_handle_tensor, src=0)
        shareable_handle = shareable_handle_tensor.item()
        handle = import_from_shareable_handle(shareable_handle, device_id)
    
    vir_ptr = reserve_mem_address_with_handle(handle, size, ACL_HBM_MEM)
    
    offset = 0
    for name, buf in self.named_buffers():
        params = TensorProcessParams(
            tensor=buf, dtype=dtype, vir_ptr=vir_ptr, 
            offset=offset, device=npu_device, rank=rank, 
            is_parameter=False
        )
        new_buf, aligned_size = _process_tensor(params)
        buf.data = new_buf
        offset += aligned_size
    for param_name, param in self.named_parameters():
        params = TensorProcessParams(
            tensor=param, dtype=dtype, vir_ptr=vir_ptr, 
            offset=offset, device=npu_device, rank=rank, 
            is_parameter=True
        )
        new_param, aligned_size = _process_tensor(params)
        param.data = new_param
        offset += aligned_size
    
    torch.npu.empty_cache()
    return self


def share_memory(module: torch.nn.Module):
    """
    将 nn.Module 的 to 方法替换为 memory_share_to，实现共享内存的模型迁移。

    该函数通过 monkey-patch 的方式，把原生的 ``torch.nn.Module.to`` 方法替换为自定义的
    ``memory_share_to``，使得模型在设备/类型迁移时能够利用 NPU 共享内存机制，减少显存
    重复分配并提升多进程间数据同步效率。

    Args:
        module (torch.nn.Module): 需要启用共享内存迁移的模型实例。

    Returns:
        None: 直接对输入 module 进行原地修改，无返回值。

    Example:
        >>> model = MyModel()
        >>> share_memory(model)          # 替换 to 方法
        >>> model.to(dtype=torch.float16)  # 将使用共享内存迁移
    """
    module.to = memory_share_to