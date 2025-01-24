#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License

import sys
import os
import torch
import torch_npu
import torch.distributed as dist

sys.path.append('../')
from mindiesd.layers.attention import ReconstitutionAttention, SeqParallelAttnProcessor
from mindiesd.utils import logger


def all_gather(tensor: torch.Tensor):
    tensor = tensor.contiguous()
    tensor_list = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
    dist.all_gather(tensor_list, tensor)
    return torch.cat(tensor_list, dim=1)


if __name__ == '__main__':

    '''
    Example:
    >>>ASCEND_RT_VISIABLE_DEVICES=2,3 torchrun --master_port=2003 --nproc_per_node=2 ./ulysses_attention_test.py
    '''

    torch.manual_seed(1234) # 1234: rand seed
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    logger.info("rank, local_rank, world_size: %d, %d, %d", rank, local_rank, world_size)
    torch_npu.npu.set_device(local_rank)
    dist.init_process_group(backend='hccl', rank=rank, world_size=world_size)

    attn = ReconstitutionAttention(
        attention_dim=1152,
        cross_attention_dim=None,
        num_heads=16,
        head_dim=72,
        qkv_bias=True,
        out_proj_bias=True,
        attention_norm='llama_rms_norm',
    )
    device = 'npu'
    attn.to(torch.float16).to(device)

    hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16).to(device)

    result = attn(hidden_states)

    # 测试并行流程
    attn.set_processor(SeqParallelAttnProcessor())
    sq_paralle_result = attn(hidden_states.split(1024 // world_size, dim=1)[rank])
    sq_paralle_result = all_gather(sq_paralle_result)

    cosine_similarity = torch.cosine_similarity(result.reshape(1, -1), sq_paralle_result.reshape(1, -1))

    logger.info("cosine_similarity is %f", cosine_similarity[0])