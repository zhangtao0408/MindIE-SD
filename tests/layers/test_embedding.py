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


import unittest
import sys
import math
from typing import Optional
import torch
import torch.nn as nn
from einops import repeat, rearrange
import torch.nn.functional as F

import torch_npu
torch_npu.npu.set_device(7)

sys.path.append('../')
from mindiesd.layers.embedding import RotaryEmbedding, TimestepEmbedder, SizeEmbedder, \
    CombinedTimestepTextProjEmbeddings
from mindiesd.utils import ModelInitError


ACTIVATION_FUNCTIONS = {
    "swish": nn.SiLU(),
    "silu": nn.SiLU(),
    "mish": nn.Mish(),
    "gelu": nn.GELU(),
    "relu": nn.ReLU(),
}


def hunyuandit_timestep_embedding(t, dim, max_period=10000, repeat_only=False):
    if not repeat_only:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)   # size: [dim/2], 一个指数衰减的曲线
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
    else:
        embedding = repeat(t, "b -> b d", d=dim)
    return embedding


def get_activation(act_fn: str) -> nn.Module:
    act_fn = act_fn.lower()
    if act_fn in ACTIVATION_FUNCTIONS:
        return ACTIVATION_FUNCTIONS[act_fn]
    else:
        raise ValueError(f"Unsupported activation function: {act_fn}")


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = False,
    scale: float = 1,
    max_period: int = 10000,
):
    assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"

    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / half_dim

    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]

    # scale embeddings
    emb = scale * emb

    # concat sine and cosine embeddings
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    # flip sine and cosine embeddings
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)

    # zero pad
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


class HunyuanDitTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256, out_size=None):
        super().__init__()
        if out_size is None:
            out_size = hidden_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, out_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t):
        t_freq = hunyuandit_timestep_embedding(t, self.frequency_embedding_size).type(self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class OpenSoraTimestepEmbedder(nn.Module):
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


class OpensoraSizeEmbedder(OpenSoraTimestepEmbedder):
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
        assert s.ndim == 2
        if s.shape[0] != bs:
            s = s.repeat(bs // s.shape[0], 1)
            assert s.shape[0] == bs
        b, dims = s.shape[0], s.shape[1]
        s = rearrange(s, "b d -> (b d)")
        s_freq = self.timestep_embedding(s, self.frequency_embedding_size).to(self.dtype)
        s_emb = self.mlp(s_freq)
        s_emb = rearrange(s_emb, "(b d) d2 -> b (d d2)", b=b, d=dims, d2=self.outdim)
        return s_emb


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        in_channels: int,
        time_embed_dim: int,
        act_fn: str = "silu",
        out_dim: int = None,
        post_act_fn: Optional[str] = None,
        cond_proj_dim=None,
        sample_proj_bias=True,
    ):
        super().__init__()

        self.linear_1 = nn.Linear(in_channels, time_embed_dim, sample_proj_bias)

        if cond_proj_dim is not None:
            self.cond_proj = nn.Linear(cond_proj_dim, in_channels, bias=False)
        else:
            self.cond_proj = None

        self.act = get_activation(act_fn)

        if out_dim is not None:
            time_embed_dim_out = out_dim
        else:
            time_embed_dim_out = time_embed_dim
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim_out, sample_proj_bias)

        if post_act_fn is None:
            self.post_act = None
        else:
            self.post_act = get_activation(post_act_fn)

    def forward(self, sample, condition=None):
        if condition is not None:
            sample = sample + self.cond_proj(condition)
        sample = self.linear_1(sample)

        if self.act is not None:
            sample = self.act(sample)

        sample = self.linear_2(sample)

        if self.post_act is not None:
            sample = self.post_act(sample)
        return sample


class Timesteps(nn.Module):
    def __init__(self, num_channels: int, flip_sin_to_cos: bool, scale: int = 1):
        super().__init__()
        self.num_channels = num_channels
        self.flip_sin_to_cos = flip_sin_to_cos
        self.scale = scale

    def forward(self, timesteps):
        t_emb = get_timestep_embedding(
            timesteps,
            self.num_channels,
            flip_sin_to_cos=self.flip_sin_to_cos,
            scale=self.scale,
        )
        return t_emb


class FP32SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.silu(inputs.float(), inplace=False).to(inputs.dtype)


class PixArtAlphaTextProjection(nn.Module):
    def __init__(self, in_features, hidden_size, out_features=None, act_fn="gelu_tanh"):
        super().__init__()
        if out_features is None:
            out_features = hidden_size
        self.linear_1 = nn.Linear(in_features=in_features, out_features=hidden_size, bias=True)
        if act_fn == "gelu_tanh":
            self.act_1 = nn.GELU(approximate="tanh")
        elif act_fn == "silu":
            self.act_1 = nn.SiLU()
        elif act_fn == "silu_fp32":
            self.act_1 = FP32SiLU()
        else:
            raise ValueError(f"Unknown activation function: {act_fn}")
        self.linear_2 = nn.Linear(in_features=hidden_size, out_features=out_features, bias=True)

    def forward(self, caption):
        hidden_states = self.linear_1(caption)
        hidden_states = self.act_1(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states


class SD3CombinedTimestepTextProjEmbeddings(nn.Module):
    def __init__(self, embedding_dim, pooled_projection_dim):
        super().__init__()

        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)
        self.text_embedder = PixArtAlphaTextProjection(pooled_projection_dim, embedding_dim, act_fn="silu")

    def forward(self, timestep, pooled_projection):
        timesteps_proj = self.time_proj(timestep)
        timesteps_emb = self.timestep_embedder(timesteps_proj.to(dtype=pooled_projection.dtype))  # (N, D)

        pooled_projections = self.text_embedder(pooled_projection)

        conditioning = timesteps_emb + pooled_projections

        return conditioning


class TestEmbedding(unittest.TestCase):
    def test_rotary_embedding(self):
        """
        测试遇到不支持的freqs_for时的报错情况
        """

        flag = False
        try:
            RotaryEmbedding(dim=256, freqs_for="unsupported_freqs")
        except ModelInitError:
            flag = True
        
        self.assertTrue(flag)
    
    @torch.no_grad()
    def test_time_step_embedder(self):
        devices = ["npu", "cpu"]
        sizes = [32, 64, 128, 256]
        max_values = [32, 64, 128, 256]
        for device in devices:
            for size in sizes:
                for max_value in max_values:
                    t = torch.randint(0, max_value + 1, (256,)).to(device)
                    
                    test1_timestepembedder = HunyuanDitTimestepEmbedder(hidden_size=256).to(device)
                    test2_timestepembedder = OpenSoraTimestepEmbedder(hidden_size=256).to(device)
                    timestepembedder = TimestepEmbedder(hidden_size=256, size=size).to(device)

                    para_dict = test1_timestepembedder.state_dict()
                    test2_timestepembedder.load_state_dict(para_dict)
                    timestepembedder.load_state_dict(para_dict)

                    embedding_test1 = test1_timestepembedder(t)
                    embedding_test2 = test2_timestepembedder(t, test2_timestepembedder.mlp[0].weight.dtype)
                    embedding = timestepembedder(t, test2_timestepembedder.mlp[0].weight.dtype)
                    self.assertEqual(embedding.shape, embedding_test1.shape)
                    self.assertEqual(embedding.shape, embedding_test2.shape)

                    embedding_test1 = embedding_test1.reshape(1, -1).to(torch.float32)
                    embedding_test2 = embedding_test2.reshape(1, -1).to(torch.float32)
                    embedding = embedding.reshape(1, -1).to(torch.float32)
                    self.assertGreater(torch.cosine_similarity(embedding, embedding_test1)[0], 0.999)
                    self.assertGreater(torch.cosine_similarity(embedding, embedding_test2)[0], 0.999)

    @torch.no_grad()
    def test_size_embedder(self):
        devices = ["npu", "cpu"]
        sizes = [32, 64, 128, 256]
        max_values = [32, 64, 128, 256]
        for device in devices:
            for size in sizes:
                for max_value in max_values:
                    s = torch.randint(0, max_value + 1, (256,)).to(device)
                    
                    test_size_embedder = OpensoraSizeEmbedder(hidden_size=256).to(device)
                    size_embedder = SizeEmbedder(hidden_size=256, size=size).to(device)

                    para_dict = test_size_embedder.state_dict()
                    size_embedder.load_state_dict(para_dict)

                    embedding_test = test_size_embedder(s, len(s))
                    embedding = size_embedder(s, len(s))
                    self.assertEqual(embedding.shape, embedding_test.shape)

                    embedding_test = embedding_test.reshape(1, -1).to(torch.float32)
                    embedding = embedding.reshape(1, -1).to(torch.float32)
                    self.assertGreater(torch.cosine_similarity(embedding, embedding_test)[0], 0.999)
    
    @torch.no_grad()
    def test_combined_timestep_text_porj_embedder(self):
        devices = ["npu", "cpu"]
        sizes = [32, 64, 128, 256]
        max_values = [32, 64, 128, 256]
        for device in devices:
            for size in sizes:
                for max_value in max_values:
                    t = torch.randint(0, max_value + 1, (256,)).to(device)
                    pooled_projection = torch.rand([256, 256]).to(device)

                    test_embedder = SD3CombinedTimestepTextProjEmbeddings(256, 256).to(device)
                    embedder = CombinedTimestepTextProjEmbeddings(256, 256, size=size).to(device)

                    para_dict_test = list(test_embedder.state_dict().items())
                    para_dict = list(embedder.state_dict().items())
                    para_dict_ex = {}
                    for i, _ in enumerate(para_dict_test):
                        para_dict_ex[para_dict[i][0]] = para_dict_test[i][1]
                    embedder.load_state_dict(para_dict_ex)

                    embedding_test = test_embedder(t, pooled_projection)
                    embedding = embedder(t, pooled_projection)
                    self.assertEqual(embedding.shape, embedding_test.shape)

                    embedding_test = embedding_test.reshape(1, -1).to(torch.float32)
                    embedding = embedding.reshape(1, -1).to(torch.float32)
                    self.assertGreater(torch.cosine_similarity(embedding, embedding_test)[0], 0.999)


if __name__ == '__main__':
    unittest.main()