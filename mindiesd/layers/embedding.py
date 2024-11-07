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
# --------------------------------------------------------
# References:
# PixArt: https://github.com/PixArt-alpha/PixArt-alpha
# Latte:  https://github.com/Vchitect/Latte
# DiT:    https://github.com/facebookresearch/DiT/tree/main
# GLIDE:  https://github.com/openai/glide-text2im
# MAE:    https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import functools
import math
from math import pi
from typing import Literal, Union, Optional
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu

from torch import nn, einsum, broadcast_tensors, Tensor

from mindiesd.utils.utils import exists, default
from mindiesd.layers.mlp import Mlp

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
            error_msg = "`embdding_type` is not supported!"
            logger.error(error_msg)
            raise ValueError(error_msg)


class PatchEmbed3D(nn.Module):
    """Video to Patch Embedding.

    Args:
        patch_size (int): Patch token size. Default: (2,4,4).
        in_chans (int): Number of input video channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
        norm_layer (nn.Module, optional): Normalization layer. Default: None
    """

    def __init__(
            self,
            patch_size=(2, 4, 4),
            in_chans=3,
            embed_dim=96,
            norm_layer=None,
            flatten=True,
    ):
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
        """Forward function."""
        # padding
        _, _, x_shape2_d, x_shape3_h, x_shape4_w = x.size()
        if x_shape4_w % self.patch_size[2] != 0:
            x = F.pad(x, (0, self.patch_size[2] - x_shape4_w % self.patch_size[2]))
        if x_shape3_h % self.patch_size[1] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[1] - x_shape3_h % self.patch_size[1]))
        if x_shape2_d % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - x_shape2_d % self.patch_size[0]))

        x = self.proj(x)  # (B C T H W)
        if self.norm is not None:
            x_shape2_d, x_size_3, x_sie_4 = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2)
            x = self.norm(x)
            x = x.transpose(1, 2).view(-1, self.embed_dim, x_shape2_d, x_size_3, x_sie_4)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCTHW -> BNC
        return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half)
        freqs = freqs.to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, dtype):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        if t_freq.dtype != dtype:
            t_freq = t_freq.to(dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class SizeEmbedder(TimestepEmbedder):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__(hidden_size=hidden_size, frequency_embedding_size=frequency_embedding_size)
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
            logger.error("The input array must have exactly 2 dimensions.")
            raise ValueError("The input array must have exactly 2 dimensions.")
        if s.shape[0] != bs:
            s = s.repeat(bs // s.shape[0], 1)
            if s.shape[0] != bs:
                logger.error("The first dimension of the input array must be equal to %s.", bs)
                raise ValueError("The first dimension of the input array must be equal to %s.", bs)
        b, dims = s.shape[0], s.shape[1]
        s = s.reshape(b * dims)
        s_freq = self.timestep_embedding(s, self.frequency_embedding_size).to(self.dtype)
        s_emb = self.mlp(s_freq)
        s_emb = s_emb.view(b, dims, self.outdim)
        s_emb = s_emb.view(b, dims * self.outdim)
        return s_emb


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
            logger.error("dim must be divisible by 4")
            raise ValueError("dim must be divisible by 4")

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
                 use_xpos=False,
                 xpos_scale_base=512,
                 interpolate_factor=1.,
                 theta_rescale_factor=1.,
                 seq_before_head_dim=False,
                 cache_if_possible=True
                 ):
        super().__init__()
        # proposed by reddit user bloc97, to rescale rotary embeddings to longer sequence length without fine-tuning
        # has some connection to NTK literature
        # https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/

        theta *= theta_rescale_factor ** (dim / (dim - 2))

        self.freqs_for = freqs_for

        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()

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
            logger.error("interpolate_factor must be greater than or equal to 1.")
            raise ValueError("interpolate_factor must be greater than or equal to 1.")
        self.interpolate_factor = interpolate_factor

        # xpos

        self.use_xpos = use_xpos
        if not use_xpos:
            self.tmp_store('scale', None)
            return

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

        if self.use_xpos:
            logger.error('you must use `.rotate_queries_and_keys` method instead and \
            pass in both queries and keys, for length extrapolatable rotary embeddings')
            raise ValueError('you must use `.rotate_queries_and_keys` method instead and \
            pass in both queries and keys, for length extrapolatable rotary embeddings')
        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        if exists(freq_seq_len):
            if freq_seq_len < seq_len:
                logger.error(f"freq_seq_len %s must be greater than or equal to seq_len %s.",
                             freq_seq_len, seq_len)
                raise ValueError(f"freq_seq_len %s must be greater than or equal to seq_len %s.",
                                 freq_seq_len, seq_len)

            seq_len = freq_seq_len

        freqs = self.forward(self.get_seq_pos(seq_len, device=device, dtype=dtype, offset=offset), seq_len=seq_len,
                             offset=offset)

        if seq_dim == -3:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return self.apply_rotary_emb(freqs, t, seq_dim=seq_dim)

    def rotate_queries_with_cached_keys(self, q, k, seq_dim=None, offset=0):
        seq_dim = default(seq_dim, self.default_seq_dim)

        q_len, k_len = q.shape[seq_dim], k.shape[seq_dim]
        if q_len > k_len:
            logger.error(f"q_len %s must be less than or equal to k_len %s.", q_len, k_len)
            raise ValueError(f"q_len %s must be less than or equal to k_len %s.", q_len, k_len)
        rotated_q = self.rotate_queries_or_keys(q, seq_dim=seq_dim, freq_seq_len=k_len)
        rotated_k = self.rotate_queries_or_keys(k, seq_dim=seq_dim)

        rotated_q = rotated_q.type(q.dtype)
        rotated_k = rotated_k.type(k.dtype)

        return rotated_q, rotated_k

    def rotate_queries_and_keys(self, q, k, seq_dim=None):
        seq_dim = default(seq_dim, self.default_seq_dim)

        if not self.use_xpos:
            logger.error("self.use_xpos must be True.")
            raise ValueError("self.use_xpos must be True.")
        device, dtype, seq_len = q.device, q.dtype, q.shape[seq_dim]

        seq = self.get_seq_pos(seq_len, dtype=dtype, device=device)

        freqs = self.forward(seq, seq_len=seq_len)
        scale = self.get_scale(seq, seq_len=seq_len).to(dtype)

        if seq_dim == -3:
            freqs = self.rearrange_nd_2_n1d(freqs, 'n d -> n 1 d')
            scale = self.rearrange_nd_2_n1d(scale, 'n d -> n 1 d')

        rotated_q = self.apply_rotary_emb(freqs, q, scale=scale, seq_dim=seq_dim)
        rotated_k = self.apply_rotary_emb(freqs, k, scale=scale ** -1, seq_dim=seq_dim)

        rotated_q = rotated_q.type(q.dtype)
        rotated_k = rotated_k.type(k.dtype)

        return rotated_q, rotated_k

    def get_scale(
            self,
            t: Tensor,
            seq_len: Optional[int] = None,
            offset=0
    ):
        if not self.use_xpos:
            logger.error("self.use_xpos must be True.")
            raise ValueError("self.use_xpos must be True.")

        should_cache = (
                self.cache_if_possible and
                exists(seq_len)
        )

        if (
                should_cache and \
                exists(self.cached_scales) and \
                (seq_len + offset) <= self.cached_scales.shape[0]
        ):
            return self.cached_scales[offset:(offset + seq_len)]

        scale = 1.
        if self.use_xpos:
            power = (t - len(t) // 2) / self.scale_base
            shape = power.shape
            new_shape = shape + (1)
            power = power.view(new_shape)
            scale = self.scale ** power

            scale = torch.cat((scale, scale), dim=-1)

        if should_cache:
            self.tmp_store('cached_scales', scale)

        return scale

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
            logger.error(
                'feature dimension %s is not of sufficient size to rotate in all the positions %s',
                t.shape[-1], rot_dim)
            raise ValueError(
                f'feature dimension %s is not of sufficient size to rotate in all the positions %s',
                t.shape[-1], rot_dim)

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
            logger.error("`dim` must be greater than 2.")
            raise ValueError("`dim` must be greater than 2.")
        if theta <= 0.:
            logger.error("`theta` must be a positive number.")
            raise ValueError("`theta` must be a positive number.")
        if interpolate_factor < 1.:
            logger.error("`interpolate_factor` must be greater than or equal to 1.")
            raise ValueError("`interpolate_factor` must be greater than or equal to 1.")
        if theta_rescale_factor <= 0.:
            logger.error("`theta_rescale_factor` must be a positive number.")
            raise ValueError("`theta_rescale_factor` must be a positive number.")
        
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
        if t.ndim == 3:
            seq_len = t.shape[seq_dim]
            freqs = freqs[-seq_len:].to(t)

        rot_dim = freqs.shape[-1]
        end_index = start_index + rot_dim

        if rot_dim > t.shape[-1]:
            logger.error(
                'feature dimension %s is not of sufficient size to rotate in all the positions %s',
                t.shape[-1], rot_dim)
            raise ValueError(
                f'feature dimension %s is not of sufficient size to rotate in all the positions %s',
                t.shape[-1], rot_dim)

        t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]

        cos = freqs.cos() * scale
        sin = freqs.sin() * scale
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
    
    def __call__(self, t, seq_dim=None, offset=0):
        # 进入这个函数
        seq_dim = default(seq_dim, self.default_seq_dim)

        device, dtype, seq_len = t.device, t.dtype, t.shape[seq_dim]

        freqs = self.get_freqs(
            self.get_seq_pos(seq_len, device=device, dtype=dtype, offset=offset),
            seq_len=seq_len,
            offset=offset
        )

        if seq_dim == -3:
            freqs = rearrange(freqs, 'n d -> n 1 d')

        return self.apply_rotary_emb(freqs, t, seq_dim=seq_dim)