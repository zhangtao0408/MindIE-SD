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

from typing  import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import torch_npu
from torch.nn.parameter import Parameter
import torch.distributed as dist
from einops import rearrange

from mindiesd.utils.utils import is_npu_available
from ..utils import ParametersInvalid
from .embedding import PixArtAlphaCombinedTimestepSizeEmbeddings

def get_normalization_helper(norm_type: str, norm_dim: int, eps: float = 1e-5):
    match norm_type:
        case None:
            return nn.Identity()
        case 'layer_norm':
            return nn.LayerNorm(norm_dim, eps=eps)
        case 'llama_rms_norm':
            return LlamaRMSNorm(norm_dim, eps=eps)
        case _:
            raise ParametersInvalid(f"Unsupported norm_type:{norm_type}.")


class AdaLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps

    def forward(self, x, shift, scale):
        if is_npu_available():
            return torch_npu.npu_layer_norm_eval(
                x, normalized_shape=[self.hidden_size], weight=scale, bias=shift, eps=self.eps)
        else:
            return F.layer_norm(x, normalized_shape=[self.hidden_size], weight=scale, bias=shift, eps=self.eps)


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        if is_npu_available():
            return torch_npu.npu_rms_norm(hidden_states, self.weight, epsilon=self.variance_epsilon)[0]
        else:
            input_dtype = hidden_states.dtype
            hidden_states = hidden_states.to(torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight * hidden_states.to(input_dtype)


class GroupNorm3dAdapter(nn.Module):
    def __init__(self, group_norm: nn.GroupNorm):
        super().__init__()
        self.module = PatchGroupNorm3d(
            num_groups=group_norm.num_groups,
            num_channels=group_norm.num_channels,
            eps=group_norm.eps,
            affine=group_norm.affine
        )
        if group_norm.affine:
            self.module.weight = group_norm.weight
            self.module.bias = group_norm.bias

    def forward(self, x):
        return self.module(x)


class PatchGroupNorm3d(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True,
                 device=None, dtype=None) -> None:
        super().__init__()
        self.factory_kwargs = {'device': device, 'dtype': dtype}
        if num_channels % num_groups != 0:
            raise ValueError('num_channels must be divisible by num_groups')
        self.init_paramsters(num_groups, num_channels, eps, affine)
        if self.affine:
            self.init_weight_bias()
        else:
            self.init_register_parameter()

        self.reset_parameters()

    def init_paramsters(self, num_groups, num_channels, eps, affine):
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

    def init_weight_bias(self):
        self.weight = Parameter(torch.empty(self.num_channels, self.factory_kwargs))
        self.bias = Parameter(torch.empty(self.num_channels, self.factory_kwargs))

    def init_register_parameter(self):
        self.register_parameter('weight', None)
        self.register_parameter('bias', None)

    def reset_parameters(self) -> None:
        if self.affine:
            init.ones_(self.weight)
            init.zeros_(self.bias)

    def forward(self, x: Tensor) -> Tensor:
        rank = dist.get_rank()
        width = torch.tensor(x.shape[-1], dtype=torch.int64, device=x.device) - 1
        dist.all_reduce(width)

        channels_per_group = x.shape[1] // self.num_groups
        nelements_rank = channels_per_group * x.shape[-3] * x.shape[-2] * (x.shape[-1] - 1)
        nelements = channels_per_group * x.shape[-3] * x.shape[-2] * width

        x = x.view(x.shape[0], self.num_groups, -1, *x.shape[2:])
        if rank % 2 == 0:
            group_sum = x[..., :-1].sum(dim=(2, 3, 4, 5), dtype=x.dtype, keepdim=True)
        else:
            group_sum = x[..., 1:].sum(dim=(2, 3, 4, 5), dtype=x.dtype, keepdim=True)
        dist.all_reduce(group_sum)
        avg = (group_sum / nelements).to(x.dtype)

        group_var_sum = torch.empty((x.shape[0], self.num_groups), dtype=x.dtype, device=x.device)
        if rank % 2 == 0:
            torch.var(x[..., :-1], dim=(2, 3, 4, 5), out=group_var_sum, keepdim=True)
        else:
            torch.var(x[..., 1:], dim=(2, 3, 4, 5), out=group_var_sum, keepdim=True)
        group_var_sum = group_var_sum * (nelements_rank - 1)
        dist.all_reduce(group_var_sum)
        var = (group_var_sum / (nelements - 1)).to(x.dtype)

        x = (x - avg) / torch.sqrt(var + self.eps)
        x = x.view(x.shape[0], -1, *x.shape[3:])
        x = x * self.weight[None, :, None, None, None] + self.bias[None, :, None, None, None]
        return x
    

def Normalize(in_channels, num_groups=32, norm_type="groupnorm"):
    if norm_type == "groupnorm":
        return torch.nn.GroupNorm(
            num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True
        )
    elif norm_type == "layernorm":
        return VideoLayerNorm(num_channels=in_channels, eps=1e-6)
    

class VideoLayerNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-6, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.norm = torch.nn.LayerNorm(num_channels, eps=eps, elementwise_affine=True)
    def forward(self, x):
        if x.dim() == 5:
            x = rearrange(x, "b c t h w -> b t h w c")
            x = self.norm(x)
            x = rearrange(x, "b t h w c -> b c t h w")
        else:
            x = rearrange(x, "b c h w -> b h w c")
            x = self.norm(x)
            x = rearrange(x, "b h w c -> b c h w")
        return x
    

class AdaLayerNormSingle(nn.Module):

    def __init__(self, embedding_dim: int, use_additional_conditions: bool = False):
        super().__init__()

        self.emb = PixArtAlphaCombinedTimestepSizeEmbeddings(
            embedding_dim, size_emb_dim=embedding_dim // 3, use_additional_conditions=use_additional_conditions
        )

        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def forward(
        self,
        timestep: torch.Tensor,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
        batch_size: Optional[int] = None,
        hidden_dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # No modulation happening here.
        embedded_timestep = self.emb(timestep, **added_cond_kwargs, batch_size=batch_size, hidden_dtype=hidden_dtype)
        return self.linear(self.silu(embedded_timestep)), embedded_timestep