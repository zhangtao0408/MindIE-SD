#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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
import time
import atexit
from dataclasses import dataclass
import logging
from typing import List, Optional

import zmq
import torch
import torch_npu
import acl

from .plugin.share_memory import (
    device_get_bare_tgid, malloc_physical, export_to_shareable_handle,
    set_pid_to_shareable_handle, import_from_shareable_handle, reserve_mem_address_with_handle,
    memcpy_from_tensor, set_tensor_data_ptr)
from .utils.exception import TorchError, ParametersInvalid

logger = logging.getLogger(__name__)

# ZMQ 配置
MASTER_ADDR = "127.0.0.1"
BASE_PORT = 5555
ZMQ_CONTEXT = zmq.Context.instance()

# 内存配置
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


@dataclass
class TensorProcessParams:
    tensor: torch.Tensor
    dtype: torch.dtype
    vir_ptr: int
    offset: int
    device: torch.device
    rank: int
    is_parameter: bool = False


class ShareMemoryManager:
    def __init__(self, world_size: int, rank: int, device_id: int):
        """
        初始化共享内存管理器（基于ZMQ）
        Args:
            world_size: 总进程数
            rank: 当前进程rank
            device_id: NPU设备ID
        """
        self.world_size = world_size
        self.rank = rank
        self.device_id = device_id
        self.is_master = (rank == 0)
        
        self.pid = device_get_bare_tgid()
        logger.debug("Rank %s (device %s) PID: %s", rank, device_id, self.pid)
        
        self.all_pids_list: List[int] = self._collect_all_pids()


    @classmethod
    def cleanup(cls):
        """清理ZMQ上下文"""
        global ZMQ_CONTEXT
        if ZMQ_CONTEXT:
            ZMQ_CONTEXT.term()
            ZMQ_CONTEXT = None


    def broadcast_handle(self, handle: int) -> int:
        """
        广播共享内存句柄（主进程发送，子进程接收）
        Args:
            handle: 主进程分配的共享内存句柄
        Returns:
            子进程接收的句柄，主进程返回原句柄
        """
        if self.is_master:
            pub_socket = ZMQ_CONTEXT.socket(zmq.PUB)
            pub_port = BASE_PORT + self.device_id + 100  # 广播端口偏移100，避免和REQ/REP冲突
            pub_socket.bind(f"tcp://{MASTER_ADDR}:{pub_port}")
            logger.debug("Master broadcasting handle on tcp://%s:%s", MASTER_ADDR, pub_port)
            
            time.sleep(0.5)
            
            pub_socket.send_pyobj(handle)
            pub_socket.close()
            logger.debug("Master broadcasted handle: %s", handle)
            return handle
        else:
            sub_socket = ZMQ_CONTEXT.socket(zmq.SUB)
            pub_port = BASE_PORT + self.device_id + 100
            sub_socket.connect(f"tcp://{MASTER_ADDR}:{pub_port}")
            sub_socket.setsockopt(zmq.SUBSCRIBE, b"")  # 订阅所有消息
            sub_socket.setsockopt(zmq.RCVTIMEO, 5000)
            logger.debug("Rank %s subscribing to handle on tcp://%s:%s", self.rank, MASTER_ADDR, pub_port)
            
            try:
                recv_handle = sub_socket.recv_pyobj()
            except zmq.Again as e:
                sub_socket.close()
                raise TimeoutError("Rank %s timeout waiting for share handle", self.rank) from e
            logger.debug("Rank %s received handle: %s", self.rank, recv_handle)
            sub_socket.close()
            return recv_handle

    def get_all_pids_list(self) -> List[int]:
        return self.all_pids_list

    def _collect_all_pids(self) -> List[int]:
        """通过ZMQ REQ/REP收集所有进程的PID"""
        all_pids = []
        max_retries = 10
        retry_count = 0
        
        if self.is_master:
            rep_socket = ZMQ_CONTEXT.socket(zmq.REP)
            port = BASE_PORT + self.device_id  # 按设备ID区分端口，避免多卡冲突
            rep_socket.bind(f"tcp://{MASTER_ADDR}:{port}")
            logger.debug("Master rank %s bound to tcp://%s:%s", self.rank, MASTER_ADDR, port)
            
            collected = 0
            while collected < self.world_size - 1:
                rep_socket.setsockopt(zmq.RCVTIMEO, 5000)
                try:
                    pid = rep_socket.recv_pyobj()
                except zmq.Again as e:
                    retry_count += 1
                    logger.warning("Master timeout waiting for PID (retry %s/%s), retrying...",
                        retry_count, max_retries)
                    if retry_count >= max_retries:
                        rep_socket.close()
                        raise TimeoutError("Master failed to collect all PIDs after %s retries", max_retries) from e
                    continue
                all_pids.append(pid)
                rep_socket.send_pyobj(True)  
                collected += 1
                logger.debug("Master received PID %s from rank %s", pid, collected)
                retry_count = 0 
            
            rep_socket.close()
            logger.debug("Master collected all PIDs: %s", all_pids)
        else:
            req_socket = ZMQ_CONTEXT.socket(zmq.REQ)
            port = BASE_PORT + self.device_id

            req_socket.connect(f"tcp://{MASTER_ADDR}:{port}")
            logger.debug("Rank %s connected to master at tcp://%s:%s", self.rank, MASTER_ADDR, port)
            
            req_socket.send_pyobj(self.pid)
            req_socket.recv_pyobj()
            req_socket.close()
            logger.debug("Rank %s sent PID %s to master", self.rank, self.pid)
        
        return all_pids


manager: Optional[ShareMemoryManager] = None


def get_share_memory_manager(world_size: int = None, rank: int = None, device_id: int = None) -> ShareMemoryManager:
    """
    获取共享内存管理器单例
    Args:
        world_size: 总进程数（需外部传入，替代原dist.get_world_size）
        rank: 当前进程rank（需外部传入，替代原dist.get_rank）
        device_id: NPU设备ID（默认当前设备）
    """
    global manager
    if not manager:
        if world_size is None or rank is None:
            raise ParametersInvalid("world_size and rank must be specified for first init")
        if device_id is None:
            device_id = torch.npu.current_device()
        manager = ShareMemoryManager(world_size, rank, device_id)
    return manager


def _calculate_tensor_size(tensor, dtype, is_parameter=False):
    if is_parameter:
        tmp_dtype = dtype if dtype else tensor.dtype
    else:
        if tensor.dtype in (torch.int64, torch.int32) or dtype is None:
            tmp_dtype = tensor.dtype
        else:
            tmp_dtype = dtype
    tmp_size = DTYPE_SIZE[tmp_dtype]
    for i in tensor.shape:
        tmp_size *= i
    return math.ceil(tmp_size / ADDR_ALIGN) * ADDR_ALIGN


def _process_tensor(params: TensorProcessParams):
    if params.is_parameter:
        tmp_dtype = params.dtype if params.dtype else params.tensor.dtype
        cast_tensor = params.tensor.to(tmp_dtype) if params.dtype else params.tensor
    else:
        if params.tensor.dtype in (torch.int64, torch.int32) or params.dtype is None:
            tmp_dtype = params.tensor.dtype
            cast_tensor = params.tensor
        else:
            tmp_dtype = params.dtype
            cast_tensor = params.tensor.to(tmp_dtype)
    
    tensor_size = DTYPE_SIZE[tmp_dtype]
    for i in cast_tensor.shape:
        tensor_size *= i
    
    if params.rank == 0:
        ret = acl.rt.memcpy(params.vir_ptr + params.offset, tensor_size, cast_tensor.data_ptr(), tensor_size, 1)

        # memcpy_from_tensor(params.vir_ptr, cast_tensor, tensor_size, params.offset)
    
    new_tensor = torch.empty_like(cast_tensor, device=params.device)
    # set_tensor_data_ptr(new_tensor, params.vir_ptr, params.offset)
    new_tensor.data_ptr = params.vir_ptr + params.offset
    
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
        if isinstance(arg, str):
            device = torch.device(arg)
        elif isinstance(arg, torch.device):
            device = arg
        elif isinstance(arg, torch.dtype):
            dtype = arg
        elif isinstance(arg, torch.memory_format):
            memory_format = arg
        elif isinstance(arg, bool):
            non_blocking = arg
    
    if 'device' in kwargs:
        dev = kwargs['device']
        device = torch.device(dev) if isinstance(dev, str) else dev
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
        return True, torch.nn.Module.to(self, device, dtype), None, None
    if cur_device == torch.device("meta") or device == torch.device("meta"):
        return True, torch.nn.Module.to(self, device, dtype), None, None
    
    device_id = torch.npu.current_device()
    npu_device = torch.device(f"npu:{device_id}")
    if cur_device == npu_device:
        return True, self, None, None
    
    if dtype is not None:
        if not (dtype.is_floating_point or dtype.is_complex):
            raise ParametersInvalid('nn.Module.to only accepts floating point or complex '
                            'dtypes, but got desired dtype={}'.format(dtype))
    
    return False, None, npu_device, device_id


def memory_share_to(self, *args, **kwargs):
    """
    替换原生to方法，基于ZMQ实现多卡/多进程共享内存的模型迁移
    需先通过 get_share_memory_manager(world_size, rank, device_id) 初始化管理器
    """
    device, dtype, _, _ = _parse_to_args(*args, **kwargs)
    
    cur_device = next(self.parameters()).device
    logger.debug("%s from device '%s' to device '%s' and type '%s'", 
                type(self), cur_device, device, dtype)
    should_fallback, fallback_result, npu_device, device_id = _check_device_and_dtype(self, device, dtype)
    if should_fallback:
        return fallback_result
    
    sm_manager = get_share_memory_manager()
    all_pids_list = sm_manager.get_all_pids_list()
    rank = sm_manager.rank
    
    size = _calculate_total_size(self, dtype)
    logger.debug("Rank %s allocate size %.2f MB", rank, size / 1024 / 1024)
    if rank == 0:
        prop = {
            "handleType" : 0,
            "allocationType" : 0,
            "memAttr" : 1,
            "location" : {
             'id' : device_id,
             'type' :   1
            }
        }
        handle, ret = acl.rt.malloc_physical(size, prop, 0)

        # handle = malloc_physical(device_id, size)

        # shareable_handle = export_to_shareable_handle(handle)
        shareable_handle, ret = acl.rt.mem_export_to_shareable_handle(handle, 0, 0)


        # set_pid_to_shareable_handle(shareable_handle, all_pids_list)
        ret = acl.rt.mem_set_pid_to_shareable_handle(shareable_handle, all_pids_list)

        sm_manager.broadcast_handle(shareable_handle)
    else:
        shareable_handle = sm_manager.broadcast_handle(None)
        handle, ret = acl.rt.mem_import_from_shareable_handle(shareable_handle, device_id)

        # handle = import_from_shareable_handle(shareable_handle, device_id)

    vir_ptr, ret = acl.rt.reserve_mem_address(size, 0, 0, ACL_HBM_MEM)
    ret = acl.rt.map_mem(vir_ptr, size, 0, handle, 0)

    # vir_ptr = reserve_mem_address_with_handle(handle, size, ACL_HBM_MEM)
    offset = 0
    for _, buf in self.named_buffers():
        params = TensorProcessParams(
            tensor=buf, dtype=dtype, vir_ptr=vir_ptr, 
            offset=offset, device=npu_device, rank=rank, 
            is_parameter=False
        )
        new_buf, aligned_size = _process_tensor(params)
        buf.data = new_buf
        offset += aligned_size
    
    for _, param in self.named_parameters():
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
    将 nn.Module 的 to 方法替换为 memory_share_to，实现基于ZMQ的多卡共享内存迁移
    注意：使用前必须先调用 get_share_memory_manager(world_size, rank, device_id) 初始化
    
    Example:
        >>> # 初始化（需外部指定world_size/rank/device_id，比如通过命令行参数）
        >>> get_share_memory_manager(world_size=4, rank=0, device_id=0)
        >>> model = MyModel()
        >>> share_memory(model)
        >>> model.to(dtype=torch.float16)  # 使用ZMQ共享内存迁移
    """
    module.to = memory_share_to


atexit.register(ShareMemoryManager.cleanup)