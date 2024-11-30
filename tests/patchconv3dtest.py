#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import logging
import random
import torch
import torch_npu
import torch.distributed as dist
from torch import nn
from mindiesd.utils.patch_utils import Patchify, Depatchify
from mindiesd.layers.conv import PatchConv3d
from mindiesd.models.parallel_mgr import init_parallel_env

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)


def speed_conv3d(hidden_state, rank, convs):
    # speed test for nn.Conv3d
    custom_stream = torch_npu.npu.Stream()
    for i in range(20):
        with torch_npu.npu.stream(custom_stream):
            start_event = torch_npu.npu.Event(enable_timing=True)
            end_event = torch_npu.npu.Event(enable_timing=True)
            start_event.record()
            result = convs(hidden_state)
            end_event.record()
            custom_stream.synchronize()
            elapsed_time = start_event.elapsed_time(end_event)
            if rank == 0:
                logger.info("Round:%f, time: %f ms", i, elapsed_time)


def speed_patchconv3d(hidden_state, rank, patch_convs):
    # speed test for PatchConv3d
    patch = Patchify()
    depatch = Depatchify()
    custom_stream = torch_npu.npu.Stream()
    for i in range(20):
        with torch_npu.npu.stream(custom_stream):
            start_event = torch_npu.npu.Event(enable_timing=True)
            end_event = torch_npu.npu.Event(enable_timing=True)
            patch_hidden_state = patch(hidden_state, dim=-1, is_overlap=True)
            start_event.record()
            patch_result = patch_convs(patch_hidden_state)
            end_event.record()
            custom_stream.synchronize()
            patch_result = depatch(patch_result, dim=-1, is_overlap=True)
            elapsed_time = start_event.elapsed_time(end_event)
            if rank == 0:
                logger.info("Round:%f, time: %f ms", i, elapsed_time)


def performance_test(hidden_state, rank, convs, patch_convs):
    # performance test
    result = convs(hidden_state)
    patch = Patchify()
    depatch = Depatchify()
    patch_hidden_state = patch(hidden_state, dim=-1, is_overlap=True)
    patch_hidden_state = patch_convs(patch_hidden_state, convs.weight, convs.bias)
    patch_result = depatch(patch_hidden_state, dim=-1, is_overlap=True)
    if rank == 0:
        if not torch.allclose(result, patch_result, atol=1e-10):
            raise ValueError("This method is only available when cal_loss is True")


def main():
    set_seed()
    init_parallel_env(True)
    rank = dist.get_rank()
    torch.device('npu', rank)

    convs = nn.Conv3d(256, 512, 3, 1, 1).to(f"npu:{rank}", dtype=torch.bfloat16)
    patch_convs = PatchConv3d(256, 512, 3, 1, 1).to(f"npu:{rank}", dtype=torch.bfloat16)
    hidden_state = torch.randn(
        1, 256, 6, 92, 162, dtype=torch.bfloat16, device=f"npu:{rank}")
    performance_test(hidden_state, rank, convs, patch_convs)
    speed_conv3d(hidden_state, rank, convs)
    speed_patchconv3d(hidden_state, rank, patch_convs)



if __name__ == '__main__':
    os.environ['MASTER_ADDR'] = 'localhost'
    main()