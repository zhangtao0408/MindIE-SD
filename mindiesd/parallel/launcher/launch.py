#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import socket
import atexit
import os
from multiprocessing import Process, Lock

import torch_npu
import torch.distributed as dist

from ..booster import Booster

PROCESS_GROUP_MANAGER = None

def _target(rank: int, device_id_list: list, port: int, target: callable, *args, **kwargs):
    device_id = device_id_list[rank]
    torch_npu.npu.set_device(device_id)

    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    dist.init_process_group(
        backend="hccl", 
        rank=rank, 
        world_size=len(device_id_list),
        pg_options=options,
        init_method=f"tcp://127.0.0.1:{port}"
    )
    return target(*args, **kwargs)

def launch(
    model,
    optimizer,
    data_loader,
    parallel_config,
    parallel_policy,
    **kwargs
):
    """
    Launch distributed training.
    
    Args:
        model: The model to be trained
        optimizer: The optimizer to use for training
        data_loader: The data loader for training data
        parallel_config: The parallel configuration
        parallel_policy: The parallel policy
        **kwargs: Additional arguments for training
    
    Returns:
        The trained model
    """
    # Create booster
    booster = Booster(
        model=model,
        parallel_config=parallel_config,
        parallel_policy=parallel_policy
    )
    
    # Boost the model
    boosted_model = booster.boost(
        launcher=None  # No launcher provided for now
    )
    
    return boosted_model


class Launcher:
    torchrun: str = "torchrun"
    launch: str = "launch"


class AcceleratorLauncher:
    def __init__(self, accelerator):
        self.accelerator = accelerator

    def get_world_size(self) -> int:
        return len(self.accelerator.processes)

    def get_rank(self) -> int:
        return self.accelerator.rank

    def get_local_rank(self) -> int:
        return self.accelerator.rank


class TorchLauncher:
    @staticmethod
    def get_world_size() -> int:
        return int(os.environ["WORLD_SIZE"])

    @staticmethod
    def get_rank() -> int:
        return int(os.environ["RANK"])

    @staticmethod
    def get_local_rank() -> int:
        return int(os.environ["LOCAL_RANK"])


class ProcessGroup:
    def __init__(self, port, device_id_list, daemon=True):
        self.processes = []
        self.device_id_list = device_id_list
        self.host = "127.0.0.1"
        self.port = port
        self.daemon = daemon
        self.rank = 0

    def __iter__(self):
        for rank in range(len(self.device_id_list)):
            self.rank = rank
            yield self._process

    def _process(self, target, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}

        process = Process(
            target=_target,
            args=(self.rank, self.device_id_list, self.port, target) + args,
            kwargs=kwargs,
            daemon=self.daemon
        )
        process.start()
        self.processes.append(process)


class ProcessGroupManager:
    def __init__(self):
        self.process_groups = {}
        self.ports = {}
        self.current_port = 26666
        self.port_lock = Lock()
        self.terminate_funcs = {}

    def get_port(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))  # 绑定到一个随机可用端口
            return s.getsockname()[1]  # 返回分配的端口号

    def process_group(self, device_id_list: list, *, name="default", daemon=True):
        """
        >>> for process in process_group_manager.process_group(name='test', device_id_list=[1,2,3]):
        ...     process(target_func, args=())
        ...
        """

        port = self.get_port()
        process_group = ProcessGroup(port, device_id_list, daemon=daemon)
        self.process_groups[name] = process_group
        return process_group

    def get_process_group(self, name="default"):
        return self.process_groups[name]

    def register_terminate_func(self, name, func, args):
        self.terminate_funcs[name] = [func, args]

    def terminate(self):
        for _, (func, args) in self.terminate_funcs.items():
            func(*args)


def terminate(input_queue, device_list):
    for _ in range(len(device_list)):
        input_queue.put(None)


def set_process_group_manager():
    global PROCESS_GROUP_MANAGER
    PROCESS_GROUP_MANAGER = ProcessGroupManager()
    atexit.register(PROCESS_GROUP_MANAGER.terminate)


def get_process_group_manager():
    if PROCESS_GROUP_MANAGER is None:
        set_process_group_manager()
    return PROCESS_GROUP_MANAGER
