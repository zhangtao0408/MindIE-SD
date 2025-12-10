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

import math
import torch
import torch_npu
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

from ..utils import get_double_stream
from .attention import FeedForwardSwiGLU, GroupedMatMulSwiGLU
from .moe import MoEGate


class ExpertParallelMOEFeedForwardSwiGLU(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        num_routed_experts: int,
        num_activated_experts: int,
        ep_group: dist.ProcessGroup,
        tp_group: dist.ProcessGroup,
    ):
        super().__init__()
        self.ep_group = ep_group
        self.ep_size = ep_group.size()
        self.tp_group = tp_group
        self.tp_size = tp_group.size()
        experts_per_rank = (num_routed_experts + self.ep_size - 1) // self.ep_size
        expert_start = self.ep_group.rank() * experts_per_rank
        expert_end = min((self.ep_group.rank() + 1) * experts_per_rank, num_routed_experts)
        self.local_expert_indices = list(range(expert_start, expert_end))
        self.num_local_experts = len(self.local_expert_indices)

        self.shared_experts = FeedForwardSwiGLU(dim, hidden_dim // 2)
        self.experts = nn.ModuleList([FeedForwardSwiGLU(dim, hidden_dim) for _ in range(self.num_local_experts)])
        self.gate = MoEGate(
            embed_dim=dim,
            num_routed_experts=num_routed_experts,
            num_activated_experts=num_activated_experts
        )
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.num_activated_experts = num_activated_experts
        self.num_routed_experts = num_routed_experts

    def forward(self, x):
        identity = x
        orig_shape = x.shape
        x = x.view(-1, orig_shape[-1])

        DOUBLE_STREAM, NEW_STREAM, CURRENT_EVENT, NEW_EVENT = get_double_stream()
        if DOUBLE_STREAM:
            CURRENT_EVENT.record()
            with torch.npu.stream(NEW_STREAM):
                CURRENT_EVENT.wait()
                y_shared = self.shared_experts(identity)
                NEW_EVENT.record(NEW_STREAM)

        x_local = x.chunk(self.tp_size, dim=0)[self.tp_group.rank()]
        topk_idx, topk_weight, row_idx = self.gate(x_local)
        y_local = self.moe_infer(x_local, topk_idx, topk_weight, row_idx)
        y_list = [torch.zeros_like(y_local) for _ in range(self.tp_size)]
        dist.all_gather(y_list, y_local, group=self.tp_group)
        y = torch.cat(y_list, dim=0).view(*orig_shape)

        if DOUBLE_STREAM:
            NEW_EVENT.wait()
            y += y_shared
        else:
            y += self.shared_experts(identity)

        return y

    @torch.no_grad()
    def moe_infer(self, x, experts_idx, experts_weight, row_idx):
        num_tokens, dim = x.shape
        expanded_x, expanded_row_idx, expanded_expert_idx = torch_npu.npu_moe_init_routing(
            x, row_idx, experts_idx, active_num=num_tokens
        )

        global_expert_tokens = torch.bincount(
            expanded_expert_idx, minlength=self.num_routed_experts
        ).view(self.ep_group.size(), -1)
        local_expert_tokens = torch.empty_like(global_expert_tokens)
        dist.all_to_all_single(
            output=local_expert_tokens,
            input=global_expert_tokens,
            group=self.ep_group,
        )
        scatter_sizes = global_expert_tokens.sum(-1)
        gather_sizes = local_expert_tokens.sum(-1)

        scatter_size_list = scatter_sizes.cpu().tolist()
        gather_size_list = gather_sizes.cpu().tolist()

        hidden_states = torch.empty((sum(gather_size_list), dim), dtype=expanded_x.dtype, device=expanded_x.device)
        dist.all_to_all_single(
            output=hidden_states,
            input=expanded_x,
            output_split_sizes=gather_size_list,
            input_split_sizes=scatter_size_list,
            group=self.ep_group,
        )

        hidden_states, _, sorted_idx, tokens_per_expert = torch_npu.npu_moe_re_routing(
            hidden_states,
            local_expert_tokens,
        )

        hidden_states = self.experts(
            hidden_states,
            tokens_per_expert,
            group_list_type=1,
        )

        hidden_states = torch.index_select(
            hidden_states,
            dim=0,
            index=sorted_idx.to(torch.float32).argsort().to(torch.int32)
        ) 

        dist.all_to_all_single(
            output=expanded_x,
            input=hidden_states,
            output_split_sizes=scatter_size_list,
            input_split_sizes=gather_size_list,
            group=self.ep_group,
        )

        final_hidden_states = torch_npu.npu_moe_finalize_routing(
            expanded_x,
            skip1=None,
            skip2=None,
            bias=None,
            scales=experts_weight,
            expanded_src_to_dst_row=expanded_row_idx,
            export_for_source_row=experts_idx,
        )

        return final_hidden_states


@torch.no_grad()
def fuse_grouped_matmul_swiglu_ep(transformer):
    for _, module in transformer.named_modules():
        if isinstance(module, ExpertParallelMOEFeedForwardSwiGLU):
            new_experts = GroupedMatMulSwiGLU(
                dim=module.dim,
                hidden_dim=module.hidden_dim,
                num_experts=module.num_local_experts,
                dtype=next(module.parameters()).dtype
            )
            new_experts.init_weights(module.experts)
            setattr(module, "experts", new_experts)
    
    return transformer