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

import torch
from torch.nn import Module
from packaging import version


def apply_fsdp(
    model: Module,
    use_offloading: bool = False,
):
    """
    Apply Fully Sharded Data Parallelism (FSDP) to the model.

    This function wraps the model with FSDP, sharding its parameters, gradients,
    and optimizer states across data parallel workers. It is based on PyTorch FSDP2
    (`torch.distributed.fsdp.fully_shard`).

    Prefetching:
    Parameter prefetching is managed internally by FSDP when `reshard_after_forward`
    is True. For prefetching to be effective (to overlap communication and computation),
    you must partition the model into multiple groups. This is done by applying
    `fully_shard` to submodules in a bottom-up fashion. Calling this function only
    on the top-level model will result in a single communication group, limiting
    the potential for communication-computation overlap.

    Offloading:
    Set `use_offloading=True` to offload parameters and gradients to the CPU,
    reducing GPU memory footprint at the cost of CPU-GPU data transfer overhead.

    Performance Monitoring:
    To analyze the performance and effectiveness of your FSDP implementation,
    including prefetching and offloading, use the PyTorch profiler:
    `with torch.profiler.profile(...) as prof:`

    Args:
        model (Module): The model to be wrapped with FSDP.
        use_offloading (bool): If True, enables offloading of parameters and
            gradients to the CPU. Defaults to False.

    Returns:
        Module: The FSDP-wrapped model.
    """
    # Apply FSDP to the model based on PyTorch version
    if version.parse(torch.__version__) >= version.parse("2.6"):
        from torch.distributed.fsdp import fully_shard, OffloadPolicy

        offload_policy_instance = OffloadPolicy() if use_offloading else None

        # Apply FSDP to the model.
        # For effective prefetching, this should be applied to submodules bottom-up.
        fsdp_model = fully_shard(
            model,
            offload_policy=offload_policy_instance,
        )
    else:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, CPUOffload

        fsdp_model = FSDP(
            model,
            cpu_offload=CPUOffload(offload_params=use_offloading) if use_offloading else None,
        )

    return fsdp_model