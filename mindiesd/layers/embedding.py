#!/usr/bin/env python
# coding=utf-8
# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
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

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import functools
import math
from typing import Literal, Union, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import nn, einsum, broadcast_tensors, Tensor
from einops import rearrange

from mindiesd.utils.utils import exists, default
from mindiesd.layers.mlp import Mlp
from mindiesd.utils import ParametersInvalid, ModelExecError, ModelInitError


LANG_FREQS = 'lang'
PIXEL_FREQS = 'pixel'
CONSTANT_FREQS = 'constant'


def get_embedding_helper(embedding_type: str, embdding_dim: int):
    match embedding_type:
        case None:
            return nn.Identity()
        case 'rope':
            return ReconstitutionRotaryEmbedding(dim=embdding_dim)
        case _:
            raise ParametersInvalid(f"Unsupported embedding_type:{embedding_type}.")


class PatchEmbed3D(nn.Module):
    def __init__(
            self,
            patch_size=(2, 4, 4),
            in_chans=3,
            embed_dim=96,
            norm_layer=None,
            flatten=True,
    ):
        """
        Video to Patch Embedding.
        Args:
            patch_size (tuple[int, int, int]): Patch token size. Default: (2,4,4).
            in_chans (int): Number of input video channels. Default: 3.
            embed_dim (int): Number of linear projection output channels. Default: 96.
            norm_layer (nn.Module, optional): Normalization layer. Default: None.
        Adapted Models: Open-Sora
        """
        
        super().__init__()
        self.patch_size = patch_size
        self.flatten = flatten

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        # padding
        _, _, x_shape2_d, x_shape3_h, x_shape4_w = x.size()
        re_w = x_shape4_w % self.patch_size[2]
        if re_w != 0:
            x = F.pad(x, (0, self.patch_size[2] - re_w))
        re_h = x_shape3_h % self.patch_size[1]
        if re_h != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - re_h))
        re_d = x_shape2_d % self.patch_size[0]
        if re_d != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - re_d))
        
        # embedding
        # (B, in_chans, D, H, W) -> (B, embed_dim, D//patch_size[0], H//patch_size[1], W//patch_size[2])
        x = self.proj(x)
        if self.norm is not None:
            x_size_d, x_size_h, x_size_w = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, x_size_d, x_size_h, x_size_w)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # (B, embed_dim, x_size_d, x_size_h, x_size_w) -> (B, N, embed_dim)
        return x


class PatchEmbed2D(nn.Module):
    def __init__(
        self,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
        bias=True,
    ):
        """
        2D Image to Patch Embedding but with video.
        Args:
            patch_size (int): Patch token size. Default: 16.
            in_chans (int): Number of input video channels. Default: 3.
            embed_dim (int): Number of linear projection output channels. Default: 768.
            bias (bool): If true, use bias.
        Adapted Models: Open-Sora-Plan
        """

        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim, 
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
            bias=bias
        )

    def forward(self, x):
        b, _, _, _, _ = x.shape
        x = rearrange(x, 'b c t h w -> (b t) c h w')
        x = self.proj(x)
        x = rearrange(x, '(b t) c h w -> b (t h w) c', b=b)
        return x
    

def cal_1d_sincos_embed(
        items: torch.Tensor,
        embed_dim: int,
        max_period: int = 10000,
        step: int = 1,
        flip: bool = False
    ):
    """
    Calculate 1d sinusoidal embeddings.
    Args:
        items (torch.Tensor): Items includes N indices. Must be a 1D tensor (N,).
        embed_dim (int): The dimension of the embeddings.
        max_period (int): Controls the minimum frequency of the embeddings.
        step (int): The step of frequences.
        flip (bool): If true, return [cos, cos, ..., sin, sin], else return [sin, sin ..., cos, cos].
    Return:
        embed (torch.Tensor): An (N, embed_dim//step) tensor of item embeddings.
    """

    if not isinstance(embed_dim, int) or embed_dim <= 0:
        raise ParametersInvalid(f"Embed_dim should be a positive integer, but receive {embed_dim}.")
    if step not in [1, 2]:
        raise ParametersInvalid(f"Step must be in [1, 2], but receive {step}.")
    if embed_dim % (2 * step) != 0:
        raise ParametersInvalid(f"Embed_dim must be divisible by {2 * step}, but receive {embed_dim}.")

    half_of_dim = embed_dim // 2
    # generate frequency vectors
    freqs = torch.arange(start=0, end=half_of_dim, step=step, dtype=torch.float32, device=items.device)
    freqs = torch.exp(-math.log(max_period) * freqs / half_of_dim)  # (embed_dim//(2*step))
    # (N, 1) * (1, embed_dim//(2*step)) -> (N, embed_dim//(2*step))
    freqs = items[:, None].float() * freqs[None, :]
    cos, sin = torch.cos(freqs), torch.sin(freqs)
    # (N, embed_dim//step)
    if flip:
        embed = torch.cat([cos, sin], dim=-1)
    else:
        embed = torch.cat([sin, cos], dim=-1)
        
    return embed


class SinCosPositionEmbed1D(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        step: int = 1,
        flip: bool = False,
        max_period: int = 10000,
        cache1d: bool = True,
        size: int = 128
    ):
        """
        Create 1d sinusoidal embeddings.
        Args:
            embed_dim (int): The dimension of the embeddings.
            step (int): The step of frequences.
            flip (bool): If true, return [cos, cos, ..., sin, sin], else return [sin, sin ..., cos, cos].
            max_period (int): Controls the minimum frequency of the embeddings.
            cache1d (bool): If true, use cache.
            size (int): The size of cache.
        """
        
        super().__init__()
        self.embed_dim = embed_dim
        self.step = step
        self.flip = flip
        self.max_period = max_period
        self.cache1d = cache1d
        self.size = size
        if self.cache1d:
            items = torch.arange(self.size)
            # (size, embed_dim//step)
            embed = cal_1d_sincos_embed(items, self.embed_dim, self.max_period, self.step, self.flip)
            self.register_buffer("embed", embed, persistent=False)
        else:
            self.embed = None
    
    def get_1d_sincos_embed(self, items: torch.Tensor):
        """
        Calculate 1d sinusoidal embeddings.
        Args:
            items (torch.Tensor): Items includes N indices. Must be a 1D tensor (N,).
        Return:
            embed (torch.Tensor): An (N, embed_dim//step) tensor of item embeddings.
        """

        if len(items.shape) != 1:
            raise ParametersInvalid(f"Items should be a 1D tensor, but receive a {len(items.shape)}D tensor.")

        items_max = torch.max(items)
        dytpes = [torch.int, torch.long]
        if self.cache1d and items_max < self.size and items.dtype in dytpes:
            embed = self.embed[items]
        else:
            embed = cal_1d_sincos_embed(items, self.embed_dim, self.max_period, self.step, self.flip)
        
        return embed


class TimestepEmbedder(SinCosPositionEmbed1D):
    def __init__(self, hidden_size, frequency_embedding_size=256, flip=True, cache1d=True, size=128):
        """
        Embeds scalar timesteps into vector representations.
        Args:
            hidden_size (int): Number of linear projection output channels.
            frequency_embedding_size (int): Number of frequency embedding size. Default: 256.
            flip (bool): If true, return [cos, cos, ..., sin, sin], else return [sin, sin ..., cos, cos].
            cache1d (bool): If true, use cache.
            size (int): The size of cache.
        Adapted Models: Open-Sora, HunyuanDit, SD3
        """
        
        super().__init__(frequency_embedding_size, flip=flip, cache1d=cache1d, size=size)
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
    
    def forward(self, t, dtype):
        t_freq = self.get_1d_sincos_embed(t)
        if t_freq.dtype != dtype:
            t_freq = t_freq.to(dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class SizeEmbedder(SinCosPositionEmbed1D):
    def __init__(self, hidden_size, frequency_embedding_size=256, flip=True, cache1d=True, size=128):
        """
        Embeds scalar size into vector representations.
        Args:
            hidden_size (int): Number of linear projection output channels.
            frequency_embedding_size (int): Number of frequency embedding size. Default: 256.
            flip (bool): If true, return [cos, cos, ..., sin, sin], else return [sin, sin ..., cos, cos].
            cache1d (bool): If true, use cache.
            size (int): The size of cache.
        Adapted Models: Open-Sora
        """
        
        super().__init__(frequency_embedding_size, flip=flip, cache1d=cache1d, size=size)
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.outdim = hidden_size

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def forward(self, s, bs):
        if s.ndim == 1:
            s = s[:, None]
        if s.ndim != 2:
            raise ModelExecError(f"The dimensions of s should be 2, but got {s.ndim}")
        if s.shape[0] != bs:
            s = s.repeat(bs // s.shape[0], 1)
            if s.shape[0] != bs:
                raise ModelExecError(f"The first dimension of the input s must be equal to bs,"
                    f"but got {s.shape[0]} and {bs}")
        b, dims = s.shape[0], s.shape[1]
        s = s.reshape(b * dims)
        s_freq = self.get_1d_sincos_embed(s).to(self.dtype)
        s_emb = self.mlp(s_freq)
        s_emb = s_emb.view(b, dims, self.outdim)
        s_emb = s_emb.view(b, dims * self.outdim)
        return s_emb


class CombinedTimestepTextProjEmbeddings(SinCosPositionEmbed1D):
    def __init__(self, embedding_dim, pooled_projection_dim, flip=True, cache1d=True, size=128):
        """
        Args:
            embedding_dim (int): Number of frequency embedding size.
            pooled_projection_dim (int): Number of pooled projection channels.
            flip (bool): If true, return [cos, cos, ..., sin, sin], else return [sin, sin ..., cos, cos].
            cache1d (bool): If true, use cache.
            size (int): The size of cache.
        Adapted Models: SD3
        """
        
        super().__init__(embed_dim=256, flip=flip, cache1d=cache1d, size=size)

        self.timestep_embedder = Mlp(
            features_in=256,
            features_hidden=embedding_dim,
            features_out=embedding_dim,
            act_layer=nn.SiLU,
        )
        self.text_embedder = Mlp(
            features_in=pooled_projection_dim,
            features_hidden=embedding_dim,
            features_out=embedding_dim,
            act_layer=nn.SiLU,
        )

    def forward(self, timestep, pooled_projection):
        embedding = self.get_1d_sincos_embed(timestep)
        timesteps_emb = self.timestep_embedder(embedding.to(dtype=pooled_projection.dtype))  # (N, D)

        pooled_projections = self.text_embedder(pooled_projection)
        conditioning = timesteps_emb + pooled_projections

        return conditioning


class CaptionEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(
            self,
            in_channels,
            hidden_size,
            act_layer=nn.GELU(approximate="tanh"),
            token_num=120,
    ):
        super().__init__()
        self.y_proj = Mlp(
            features_in=in_channels,
            features_hidden=hidden_size,
            features_out=hidden_size,
            act_layer=act_layer,
        )

        self.register_buffer(
            "y_embedding",
            torch.randn(token_num, in_channels) / in_channels ** 0.5,
        )

    def forward(self, caption):
        caption = self.y_proj(caption)
        return caption


class PositionEmbedding2D(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        if dim % 4 != 0:
            raise ParametersInvalid(f"Input dim must be divisible by 4, but got {dim}.")

        half_dim = dim // 2
        inv_freq = 1.0 / (10000 ** (torch.arange(0, half_dim, 2).float() / half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, h: int, w: int, scale: Optional[float] = 1.0) -> torch.Tensor:
        s_hw = h * w
        base_size = round(s_hw ** 0.5)
        return self._get_cached_emb(x, h, w, scale, base_size)

    @functools.lru_cache(maxsize=512)
    def _get_cached_emb(
            self,
            x,
            h: int,
            w: int,
            scale: float = 1.0,
            base_size: Optional[int] = None,
    ):
        device = x.device
        dtype = x.dtype
        grid_h = torch.arange(h, device=device) / scale
        grid_w = torch.arange(w, device=device) / scale
        if base_size is not None:
            grid_h *= base_size / h
            grid_w *= base_size / w
        grid_h, grid_w = torch.meshgrid(
            grid_w,
            grid_h,
            indexing="ij",
        )  # here w goes first
        grid_h = grid_h.t().reshape(-1)
        grid_w = grid_w.t().reshape(-1)
        emb_h = self._get_sin_cos_emb(grid_h)
        emb_w = self._get_sin_cos_emb(grid_w)
        return torch.concat([emb_h, emb_w], dim=-1).unsqueeze(0).to(dtype)

    def _get_sin_cos_emb(self, t: torch.Tensor):
        out = torch.einsum("i,d->id", t, self.inv_freq)
        emb_cos = torch.cos(out)
        emb_sin = torch.sin(out)
        return torch.cat((emb_sin, emb_cos), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self,
                 dim,
                 custom_freqs: Optional[Tensor] = None,
                 freqs_for: Union[
                     Literal[LANG_FREQS],
                     Literal[PIXEL_FREQS],
                     Literal[CONSTANT_FREQS]
                 ] = LANG_FREQS,
                 theta=10000,
                 max_freq=10,
                 num_freqs=1,
                 learned_freq=False,
                 xpos_scale_base=512,
                 interpolate_factor=1.,
                 theta_rescale_factor=1.,
                 seq_before_head_dim=False,
                 cache_if_possible=True
                 ):
        super().__init__()
        
        theta *= theta_rescale_factor ** (dim / (dim - 2))

        self.freqs_for = freqs_for

        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * math.pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ModelInitError(f"Input freqs_for: {freqs_for} is unsupported.")

        self.cache_if_possible = cache_if_possible

        self.tmp_store('cached_freqs', None)
        self.tmp_store('cached_scales', None)

        self.freqs = nn.Parameter(freqs, requires_grad=learned_freq)

        self.learned_freq = learned_freq

        # dummy for device

        self.tmp_store('dummy', torch.tensor(0))

        # default sequence dimension

        self.seq_before_head_dim = seq_before_head_dim
        self.default_seq_dim = -3 if seq_before_head_dim else -2

        # interpolation factors
        if interpolate_factor < 1.:
            raise ParametersInvalid(
                f"Input interpolate_factor must be be greater than or equal to 1, but got {interpolate_factor}.")

        self.interpolate_factor = interpolate_factor

        scale = (torch.arange(0, dim, 2) + 0.4 * dim) / (1.4 * dim)
        self.scale_base = xpos_scale_base
        self.tmp_store('scale', scale)

    @property
    def device(self):
        return self.dummy.device

    def tmp_store(self, key, value):
        self.register_buffer(key, value, persistent=False)

    def get_seq_pos(self, seq_len, device, dtype, offset=0):
        return (torch.arange(seq_len, device=device, dtype=dtype) + offset) / self.interpolate_factor

    def rearrange_nd_2_n1d(self, x, transform_type='n d -> n 1 d'):
        if transform_type == 'n d -> n 1 d':
            shape = x.shape
            x = x.view(shape[0], shape[1])
            return x.view(shape[0], 1, shape[1])
        return x

    def rotate_queries_or_keys(self, t, seq_dim=None, offset=0, freq_seq_len=None):
        # 进入这个函数
        seq_dim = default(seq_dim, self.default_seq_dim)

        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        if exists(freq_seq_len):
            if freq_seq_len < seq_len:
                raise ModelExecError(
                    f"Input freq_seq_len:{freq_seq_len} must be greater than or equal to seq_len:{seq_len}.")

            seq_len = freq_seq_len

        freqs = self.forward(self.get_seq_pos(seq_len, device=device, dtype=dtype, offset=offset), seq_len=seq_len,
                             offset=offset)

        if seq_dim == -3:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return self.apply_rotary_emb(freqs, t, seq_dim=seq_dim)

    def get_axial_freqs(self, *dims):
        colon = slice(None)
        all_freqs = []

        for ind, dim in enumerate(dims):
            if self.freqs_for == 'pixel':
                pos = torch.linspace(-1, 1, steps=dim, device=self.device)
            else:
                pos = torch.arange(dim, device=self.device)

            freqs = self.forward(pos, seq_len=dim)

            all_axis = [None] * len(dims)
            all_axis[ind] = colon

            new_axis_slice = (Ellipsis, *all_axis, colon)
            all_freqs.append(freqs[new_axis_slice])

        all_freqs = broadcast_tensors(*all_freqs)
        return torch.cat(all_freqs, dim=-1)

    def rotate_half(self, x):
        shape = x.shape
        new_shape = shape[:-1] + (shape[-1] // 2, 2)
        x = x.view(new_shape)

        x1, x2 = x.unbind(dim=-1)
        x = torch.stack((-x2, x1), dim=-1)
        shape = x.shape
        new_shape = shape[:-2] + (shape[-1] * shape[-2],)
        x = x.view(new_shape)
        return x

    def apply_rotary_emb(self, freqs, t, start_index=0, scale=1., seq_dim=-2):
        if t.ndim == 3:
            seq_len = t.shape[seq_dim]
            freqs = freqs[-seq_len:].to(t)

        rot_dim = freqs.shape[-1]
        end_index = start_index + rot_dim
        if rot_dim > t.shape[-1]:
            raise ModelExecError(
                f"Feature dimension:{t.shape[-1]} is not of sufficient size:{rot_dim} to rotate in all the positions.")

        t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]

        cos = freqs.cos() * scale
        sin = freqs.sin() * scale
        t = (t * cos) + (self.rotate_half(t) * sin)

        return torch.cat((t_left, t, t_right), dim=-1)

    def forward(
            self,
            t: Tensor,
            seq_len=None,
            offset=0
    ):
        should_cache = (
                self.cache_if_possible and \
                not self.learned_freq and \
                exists(seq_len) and \
                self.freqs_for != 'pixel'
        )

        if (
                should_cache and \
                exists(self.cached_freqs) and \
                (offset + seq_len) <= self.cached_freqs.shape[0]
        ):
            return self.cached_freqs[offset:(offset + seq_len)].detach()

        freqs = self.freqs

        freqs = einsum('..., f -> ... f', t.type(freqs.dtype), freqs)
        freqs = torch.repeat_interleave(freqs, repeats=2, dim=-1)

        if should_cache:
            self.tmp_store('cached_freqs', freqs.detach())

        return freqs


# rope重构类，用来替换RotaryEmbedding功能
# 1.简化Rope为最原简洁的rope功能，如果有新功能如cache再添加新接口
# 2.修改原始rotate_queries_or_keys接口为forward接口，原始foward接口改为get_freqs
class ReconstitutionRotaryEmbedding:
    def __init__(
        self,
        dim: int,
        theta: int = 10000,
        interpolate_factor: float = 1.0,
        theta_rescale_factor: float = 1.0,
        seq_before_head_dim=False,
    ):
        super().__init__()
        # check inputs
        if dim <= 2:
            raise ParametersInvalid(f"Input dim must be greater than 2, but got {dim}.")
        if theta <= 0.:
            raise ParametersInvalid(f"Input theta must be greater than 0, but got {theta}.")
        if interpolate_factor < 1.:
            raise ParametersInvalid(
                f"Input interpolate_factor must be greater than or equal to 1, but got {interpolate_factor}.")
        if theta_rescale_factor <= 0.:
            raise ParametersInvalid(
                f"Input theta_rescale_factor must be greater than 0, but got {theta_rescale_factor}.")
        
        theta *= theta_rescale_factor ** (dim / (dim - 2))

        self.freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        
        # default sequence dimension
        self.seq_before_head_dim = seq_before_head_dim
        self.default_seq_dim = -3 if seq_before_head_dim else -2

        self.interpolate_factor = interpolate_factor

    def get_seq_pos(self, seq_len, device, dtype, offset=0):
        return (torch.arange(seq_len, device=device, dtype=dtype) + offset) / self.interpolate_factor

    def rotate_half(self, x):
        shape = x.shape
        new_shape = shape[:-1] + (shape[-1] // 2, 2)
        x = x.view(new_shape)

        x1, x2 = x.unbind(dim=-1)
        x = torch.stack((-x2, x1), dim=-1)
        shape = x.shape
        new_shape = shape[:-2] + (shape[-1] * shape[-2],)
        x = x.view(new_shape)
        return x

    def apply_rotary_emb(self, freqs, t, start_index=0, scale=1., seq_dim=-2):
        freqs_cos = freqs[0]
        freqs_sin = freqs[1]
        if t.ndim == 3:
            seq_len = t.shape[seq_dim]
            freqs_cos = freqs_cos[-seq_len:].to(t)
            freqs_sin = freqs_sin[-seq_len:].to(t)

        rot_dim = freqs_cos.shape[-1]
        end_index = start_index + rot_dim

        if rot_dim > t.shape[-1]:
            raise ModelExecError(
                f"Feature dimension:{t.shape[-1]} is not of sufficient size:{rot_dim} to rotate in all the positions.")

        t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]

        cos = freqs_cos * scale
        sin = freqs_sin * scale
        t = (t * cos) + (self.rotate_half(t) * sin)

        return torch.cat((t_left, t, t_right), dim=-1)

    def get_freqs(
            self,
            t: Tensor,
            seq_len=None,
            offset=0
    ):
        freqs = self.freqs
        freqs = freqs.to(t.device).to(t.dtype)
        freqs = einsum('..., f -> ... f', t.type(freqs.dtype), freqs)
        freqs = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        return freqs
    
    def __call__(self, t, freqs=None, seq_dim=None, offset=0):
        # 进入这个函数
        seq_dim = default(seq_dim, self.default_seq_dim)

        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        if freqs is None:
            freqs = self.get_freqs(
                self.get_seq_pos(seq_len, device=device, dtype=dtype, offset=offset),
                seq_len=seq_len,
                offset=offset
            )
            freqs = (freqs.cos(), freqs.sin())

        if seq_dim == -3:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return self.apply_rotary_emb(freqs, t, seq_dim=seq_dim)