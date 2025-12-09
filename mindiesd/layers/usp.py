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

import logging
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from torch import Tensor

from mindiesd import attention_forward
from mindiesd.parallel.distributed.parallel_state import get_sequence_parallel_mesh
from .all_to_all import all_to_all_4D

logger = logging.getLogger(__name__)
MAX_TOKEN = 2147483647


class XFuserLongContextAttention(torch.nn.Module):

    def __init__(
        self,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        ring_impl_type: str = "basic",
        use_pack_qkv: bool = False,
    ) -> None:
        """
        Arguments:
            scatter_idx: the scatter dimension index for Ulysses All2All
            gather_idx: the gather dimension index for Ulysses All2All
            ring_impl_type: the ring implementation type, currently only support "basic"
            use_pack_qkv: whether to use pack qkv in the input
            use_kv_cache: whether to use kv cache in the attention layer, which is applied in PipeFusion.
        """
        super().__init__()
        self.use_pack_qkv = use_pack_qkv
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx

        # Algorithm constants for better readability
        self.ALGO_FLASH_ATTN = 0
        self.ALGO_ASCEND_LASER = 1
        
        self.algo = self.ALGO_FLASH_ATTN
        # Define video size constants for better readability
        self.VIDEO_SIZES = {
            'portrait_wide': '480*832',
            'landscape_wide': '832*480',
            'portrait': '480*720',
            'landscape': '720*480'
        }
        self.video_size = list(self.VIDEO_SIZES.values())
        self.use_all_head = True

        self.ulysses_pg = get_sequence_parallel_mesh().ulysses_group
        self.ring_pg = get_sequence_parallel_mesh().ring_group

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """Forward pass for XFuserLongContextAttention.

        Arguments:
            query: query input to the layer
            key: key input to the layer
            value: value input to the layer
            attn: the attention module
            args: other args
            joint_tensor_query: a replicated tensor appended to the front/rear of query
            joint_tensor_key: a replicated tensor appended to the front/rear of key
            joint_tensor_value: a replicated tensor appended to the front/rear of value
            *args: the args same as flash_attn_interface
            joint_strategy: joint strategy for joint attention, support "front" and "rear"

        Returns:
            output: context output
        """

        query_layer = all_to_all_4D(input=query, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)
        key_layer = all_to_all_4D(input=key, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)
        value_layer = all_to_all_4D(input=value, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)

        if False:
            ring_size = get_sequence_parallel_mesh().ring_world_size
            b, s, n, d = key_layer.shape
            k_full = torch.empty([ring_size, b, s, n, d], dtype=query_layer.dtype, device=query_layer.device)
            dist.all_gather_into_tensor(k_full, key_layer, group=self.ring_pg)
            key_layer = k_full.permute(1, 0, 2, 3, 4).reshape(b, -1, n, d)

            v_full = torch.empty([ring_size, b, s, n, d], dtype=query_layer.dtype, device=query_layer.device)
            dist.all_gather_into_tensor(v_full, value_layer, group=self.ring_pg)
            value_layer = v_full.permute(1, 0, 2, 3, 4).reshape(b, -1, n, d)


        if self.use_all_head:
            if self.algo == self.ALGO_FLASH_ATTN:
                out = attention_forward(
                    query_layer, 
                    key_layer, 
                    value_layer,
                    opt_mode="manual", 
                    op_type="fused_attn_score", 
                    layout="BNSD"
                )
            elif self.algo == self.ALGO_ASCEND_LASER:
                out = attention_forward(
                    query_layer, 
                    key_layer, 
                    value_layer,
                    opt_mode="manual", 
                    op_type="ascend_laser_attention", 
                    layout="BNSD"
                )
            else:
                raise ValueError(
                        f"Flash attention algorithm only supports {self.ALGO_FLASH_ATTN} "
                        f"and {self.ALGO_ASCEND_LASER}, but got {self.algo}"
                    )
        else:
            query_layer_list = query_layer.split(1, dim=2)
            key_layer_list = key_layer.split(1, dim=2)
            value_layer_list = value_layer.split(1, dim=2)
            output = []
            for_loop = query_layer.shape[2]
            for i in range(for_loop):
                if self.algo == self.ALGO_FLASH_ATTN:
                    out = attention_forward(
                        query_layer_list[i],
                        key_layer_list[i],
                        value_layer_list[i],
                        opt_mode="manual",
                        op_type="fused_attn_score",
                        layout="BNSD"
                    )
                elif self.algo == self.ALGO_ASCEND_LASER:
                    out = attention_forward(
                        query_layer_list[i],
                        key_layer_list[i],
                        value_layer_list[i],
                        opt_mode="manual",
                        op_type="ascend_laser_attention",
                        layout="BNSD"
                    )
                else:
                    raise ValueError(
                    f"Flash attention algorithm only supports {self.ALGO_FLASH_ATTN} "
                    f"and {self.ALGO_ASCEND_LASER}, but got {self.algo}"
                )

                output.append(out)
            out = torch.cat(output, dim=2)

        if isinstance(out, tuple):
            context_layer, _, _ = out
        else:
            context_layer = out

        # (bs, seq_len, head_cnt/N, head_size) -> (bs, seq_len/N, head_cnt, head_size)
        # scatter 1, gather 2
        output = all_to_all_4D(input=context_layer, scatter_idx=1, gather_idx=2, group=self.ulysses_pg)

        return output

