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

import torch
import torch.distributed as dist
import torch_npu

def Gather_Parrellel_FA(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    head_dim,
    world_size,
    num_head_split=8,
):

    scale_value = head_dim ** -0.5
    q_list = q.chunk(num_head_split, dim=1)

    kv = torch.cat((k, v), dim=0)
    kv_list = kv.chunk(num_head_split, dim=1)
    kv_split = kv_list[0].contiguous()
    ## n = n// world_size
    b, n, s, d = kv_split.shape
    kv_full = torch.empty([world_size, b, n, s, d], dtype=kv_split.dtype, device=kv_split.device)
    torch.distributed.all_gather_into_tensor(kv_full, kv_split)
    kv_full = kv_full.permute(1, 2, 0, 3, 4).reshape(b, n, -1, d)
    
    out = []
    for step in range(num_head_split):
        k, v = kv_full.chunk(2, dim=0)
        if step != num_head_split - 1:
            kv_split = kv_list[step+1].contiguous()
            b, n, s, d = kv_split.shape
            kv_full = torch.empty([world_size, b, n, s, d], dtype=kv_split.dtype, device=kv_split.device)
            req = torch.distributed.all_gather_into_tensor(kv_full, kv_split, async_op=True)

        output = torch_npu.npu_fusion_attention(
            q_list[step], k, v,
            head_num=k.shape[1],
            input_layout="BNSD",
            scale=scale_value,
            pre_tockens=2147483647,
            next_tockens=2147483647)[0]
        out.append(output)

        if step != num_head_split - 1:
            req.wait()
            kv_full = kv_full.permute(1, 2, 0, 3, 4).reshape(b, n, -1, d)
    out = torch.cat(out, dim=1)
    out = out.transpose(1, 2)
    return out