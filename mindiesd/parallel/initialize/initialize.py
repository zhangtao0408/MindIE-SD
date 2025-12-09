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

import os
import torch
from typing import Optional
from ..config import ParallelConfig
from ..distributed.parallel_state import initialize_parallel_state, is_parallel_state_initialized
from ..distributed.runtime_state import initialize_runtime_state, is_runtime_state_initialized
from ..launcher import get_process_group_manager, Launcher, TorchLauncher, AcceleratorLauncher

INITIALIZED = False

def _initialize(launcher: Launcher = None, parallel_config: ParallelConfig = None, kwargs: dict = None):
    if parallel_config is None:
        parallel_config = ParallelConfig()
    
    launcher_instance = None
    distributed_init_method = None
    
    if not torch.distributed.is_initialized():
        if launcher == Launcher.torchrun:
            distributed_init_method = "env://"
            launcher_instance = TorchLauncher()
        elif launcher == Launcher.launch:
            accelerator = kwargs.get("accelerator")
            port = accelerator.port
            host = accelerator.host
            if ":" in host:
                distributed_init_method = f"tcp://[{host}]:{port}"
            else:
                distributed_init_method = f"tcp://{host}:{port}"
            launcher_instance = AcceleratorLauncher()
        
        if distributed_init_method is None:
            raise ValueError(
                "distributed_init_method must be provided when initializing "
                "distributed environment"
            )
        
        # this backend is used for WORLD
        torch.distributed.init_process_group(
            backend="hccl",
            init_method=distributed_init_method,
            world_size=int(os.environ["WORLD_SIZE"]),
            rank=int(os.environ["RANK"])
        )
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    
    initialize_parallel_state(parallel_config, launcher_instance)
    initialize_runtime_state(parallel_config)


def _is_initialized() -> bool:
    return is_parallel_state_initialized() and is_runtime_state_initialized()


def _is_launched_with_torchrun() -> bool:
    return "TORCHELASTIC_RUN_ID" in os.environ


def initialize(launcher: Optional[Launcher] = None, parallel_config: Optional[ParallelConfig] = None):
    if _is_launched_with_torchrun():
        launcher = Launcher.torchrun
        _initialize(launcher, parallel_config=parallel_config, kwargs={})
    else:
        launcher = Launcher.launch
        pgm = get_process_group_manager()
        pgm.process_group(parallel_config.device_id_list)
        _initialize(launcher, parallel_config=parallel_config, kwargs={"accelerator": pgm.get_process_group()})

    global INITIALIZED
    if _is_initialized():
        INITIALIZED = True


def is_initialized() -> bool:
    return INITIALIZED


