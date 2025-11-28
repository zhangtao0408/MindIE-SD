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

import logging

from .plugin.share_memory import (
    device_get_bare_tgid, malloc_physical, export_to_shareable_handle,
    set_pid_to_shareable_handle, import_from_shareable_handle, reserve_mem_address_with_handle,
    memcpy_from_tensor, set_tensor_data_ptr)
logger = logging.getLogger(__name__)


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


def memory_share_to(self, *args, **kwargs):
    device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)

    cur_device = next(self.parameters()).device
    logger.debug(f"{type(self)} from device '{cur_device}' to device '{device}' and type '{dtype}'")
    cpu_device = torch.device("cpu")
    if cur_device == cpu_device and (device is None or device == cpu_device):
        return torch.nn.Module.to(self, *args, **kwargs)
    if cur_device == torch.device("meta") or device == torch.device("meta"):
        return torch.nn.Module.to(self, *args, **kwargs)

    device_id = torch.npu.current_device()
    npu_device = torch.device(f"npu:{device_id}")
    if cur_device == npu_device:
        raise RuntimeError("Module.to from npu is not supported now.")

    if dtype is not None:
        if not (dtype.is_floating_point or dtype.is_complex):
            raise TypeError('nn.Module.to only accepts floating point or complex '
                            'dtypes, but got desired dtype={}'.format(dtype))
    if torch_npu.npu.is_available():
        with torch.no_grad():
            self.cast_weight(device)

    all_pids_list = get_share_memory_manager().get_all_pids_list()
    rank = dist.get_rank()

    # calculate the size
    size = 0
    for name, buf in self.named_buffers():
        if buf.dtype == torch.int64 or buf.dtype == torch.int32 or dtype is None:
            tmp_dtype = buf.dtype
        else:
            tmp_dtype = dtype
        tmp_size = DTYPE_SIZE[tmp_dtype]
        for i in buf.shape:
            tmp_size *= i
        tmp_size = math.ceil(tmp_size/ ADDR_ALIGN) * ADDR_ALIGN
        size += tmp_size
    for param_name, param in self.named_parameters():
        if param.dtype == torch.int64 or param.dtype == torch.int32 or dtype is None:
            tmp_dtype = param.dtype
        else:
            tmp_dtype = dtype
        tmp_size = DTYPE_SIZE[tmp_dtype]
        for i in param.shape:
            tmp_size *= i
        tmp_size = math.ceil(tmp_size/ ADDR_ALIGN) * ADDR_ALIGN
        size += tmp_size
    size = math.ceil(size / GRANULARITY) * GRANULARITY
    logger.debug(f"Allocate size {size / GRANULARITY * 2} MB")

    # rank 0 process allocates memory
    if rank == 0:
        # allocates memory
        handle = malloc_physical(device_id, size)

        # export shareable handle
        shareable_handle = export_to_shareable_handle(handle)

        # set pid whitelist to shareable handle
        set_pid_to_shareable_handle(shareable_handle, all_pids_list)

        # broadcast shareable_handle
        shareable_handle_tensor = torch.tensor([shareable_handle], dtype=torch.int64)
        dist.broadcast(shareable_handle_tensor, src=0)
    else:
        # get shareable_handle
        shareable_handle_tensor = torch.empty(1, dtype=torch.int64)
        dist.broadcast(shareable_handle_tensor, src=0)
        shareable_handle = shareable_handle_tensor.item()

        # Import handle from shareable handle
        handle = import_from_shareable_handle(shareable_handle, device_id)

    # allocate virtual memory
    vir_ptr = reserve_mem_address_with_handle(handle, size, ACL_HBM_MEM)

    offset = 0
    for name, buf in self.named_buffers():
        # calculate param size
        if buf.dtype == torch.int64 or buf.dtype == torch.int32 or dtype is None:
            tmp_dtype = buf.dtype
            cast_buf = buf
        else:
            tmp_dtype = dtype
            cast_buf = buf.to(dtype)

        buf_size = DTYPE_SIZE[tmp_dtype]
        for i in cast_buf.shape:
            buf_size *= i

        # rank 0: copy data from cpu to npu
        if rank == 0:
            memcpy_from_tensor(vir_ptr, cast_buf, buf_size, offset)
        
        # new tensor
        tmp_buf = torch.empty_like(cast_buf, device=npu_device)
        set_tensor_data_ptr(tmp_buf, vir_ptr, offset)
        buf.data = tmp_buf

        offset += math.ceil(buf_size / ADDR_ALIGN) * ADDR_ALIGN
    for param_name, param in self.named_parameters():
        # calculate param size
        if dtype:
            tmp_dtype = dtype
            cast_param = param.to(dtype)
        else:
            tmp_dtype = param.dtype
            cast_param = param

        param_size = DTYPE_SIZE[tmp_dtype]
        for i in cast_param.shape:
            param_size *= i

        # rank 0: copy data from cpu to npu
        if rank == 0:
            memcpy_from_tensor(vir_ptr, cast_param, param_size, offset)
        
        # new tensor
        tmp_param = torch.empty_like(cast_param, device=npu_device)

        set_tensor_data_ptr(tmp_param, vir_ptr, offset)
        param.data = tmp_param

        offset += math.ceil(param_size / ADDR_ALIGN) * ADDR_ALIGN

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
    module.to = memory_share_to