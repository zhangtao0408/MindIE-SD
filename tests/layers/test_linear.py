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
import logging
import sys
import types
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch_npu
from rotary_embedding_torch import RotaryEmbedding as rope

# sys.path.append('./open_sora')
# from opensora.models.layers.blocks import Attention, MultiHeadCrossAttention

# sys.path.append('../')
from mindiesd.layers.attention import ReconstitutionAttention
# from .opensora_attention import Attention, MultiHeadCrossAttention

logger = logging.getLogger()
logger.setLevel(logging.INFO)
COSINE_THRESHOLD = 0.99
PREFIX_DICT_CROSS_ATTENTION = {
    "q_linear.weight": "qkv_proj.q_weight",
    "q_linear.bias": "qkv_proj.q_bias",
    "kv_linear.weight": "qkv_proj.kv_weight",
    "kv_linear.bias": "qkv_proj.kv_bias",
    "proj.weight": "out_proj.weight",
    "proj.bias": "out_proj.bias",
}
PREFIX_DICT_SELF_ATTENTION = {
    "qkv": "qkv_proj",
    "proj": "out_proj",
}


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = LlamaRMSNorm,
        enable_flash_attn: bool = False,
        rope=None,
        qk_norm_legacy: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.enable_flash_attn = enable_flash_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.qk_norm_legacy = qk_norm_legacy
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope = False
        if rope is not None:
            self.rope = True
            self.rotary_emb = rope
        
        self.is_causal = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        # flash attn is not memory efficient for small sequences, this is empirical
        enable_flash_attn = self.enable_flash_attn and (N > B)
        qkv = self.qkv(x)
        qkv_shape = (B, N, 3, self.num_heads, self.head_dim)

        qkv = qkv.view(qkv_shape).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.qk_norm_legacy:
            # WARNING: this may be a bug
            if self.rope:
                q = self.rotary_emb(q)
                k = self.rotary_emb(k)
            q, k = self.q_norm(q), self.k_norm(k)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
            if self.rope:
                q = self.rotary_emb(q)
                k = self.rotary_emb(k)

        if enable_flash_attn:
            from flash_attn import flash_attn_func

            # (B, #heads, N, #dim) -> (B, N, #heads, #dim)
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)
            x = flash_attn_func(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=self.scale,
                causal=self.is_causal,
            )
        else:
            dtype = q.dtype
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)  # translate attn to float32
            attn = attn.to(torch.float32)
            if self.is_causal:
                causal_mask = torch.tril(torch.ones_like(attn), diagonal=0)
                causal_mask = torch.where(causal_mask.bool(), 0, float('-inf'))
                attn += causal_mask
            attn = attn.softmax(dim=-1)
            attn = attn.to(dtype)  # cast back attn to original dtype
            attn = self.attn_drop(attn)
            x = attn @ v

        x_output_shape = (B, N, C)
        if not enable_flash_attn:
            x = x.transpose(1, 2)
        x = x.reshape(x_output_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0):
        super(MultiHeadCrossAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, cond, mask=None):
        """
        open-sora 的cross attention中的forward依赖xformers,只能运行在GPU上,需要改写成cpu计算
        """
        # query/value: img tokens; key: condition; mask: if padding tokens
        b, n, c = x.shape

        q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
        kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask)
        x = x.transpose(1, 2)
        x = x.view(b, -1, c)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x



def prefix_weights(prefix_dict: Dict, weights):
    """
    通过prefix_dict来修正attention权重中满足字段的部分,返回修正后的权重dict
    用来修正open-sora中attention部分的权重
    """
    prefix_weight = {}
    for key in prefix_dict.keys():
        weight_key = key + '.weight'
        if weight_key in weights:
            prefix_weight[prefix_dict[key] + '.weight'] = weights[weight_key]

        bias_key = key + '.bias'
        if bias_key in weights:
            prefix_weight[prefix_dict[key] + '.bias'] = weights[bias_key]
    return prefix_weight


# def cross_attention_forward(self, x, cond, mask=None):
#     """
#     open-sora 的cross attention中的forward依赖xformers,只能运行在GPU上,需要改写成cpu计算
#     """
#     # query/value: img tokens; key: condition; mask: if padding tokens
#     b, n, c = x.shape

#     q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
#     kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
#     k, v = kv.unbind(2)
#     q = q.transpose(1, 2)
#     k = k.transpose(1, 2)
#     v = v.transpose(1, 2)

#     x = torch.nn.functional.scaled_dot_product_attention(
#         q, k, v, attn_mask=mask)
#     x = x.transpose(1, 2)
#     x = x.view(b, -1, c)
#     x = self.proj(x)
#     x = self.proj_drop(x)
#     return x


class TestAttentionLayer(unittest.TestCase):
    def setUp(self):
        self.rope = rope(72)  # 72 is head_dim
        self.attn = Attention(
            dim=1152,
            num_heads=16,
            qkv_bias=True,
        )

        # 构建Open-Sora中用的CrossAttention模块作为UT的精度基线
        self.cross_attn = MultiHeadCrossAttention(
            d_model=1152,
            num_heads=16,
        )
        # # 改写cross attention的forward方法(仅替换attention计算部分)以支持CPU计算
        # self.cross_attn.forward = types.MethodType(cross_attention_forward, self.cross_attn)

    def test_self_attention_bf16(self):
        """
        测试使用MindIE SD中的Attention实现SelfAttention的功能
        使用Open-Sora中的Attention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        device = "npu"
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )

        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 16, 1152], dtype=torch.bfloat16)

        # 基线attention cpu float32推理
        attn_result = self.attn(hidden_states.to(torch.float32))

        prefix_dict = PREFIX_DICT_SELF_ATTENTION

        for name, param in self.attn.named_parameters():
            if "qkv.weight" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(3, 16, 72, 1152), (0, 0, 0, 8))
                    .reshape(3840, 1152)).transpose(0, 1).contiguous()

            elif "qkv.bias" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(3, 16, 72), (0, 8))
                    .reshape(3840))
            elif "proj.weight" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(1152, 16, 72), (0, 8))).reshape(1152, 1280)
            else:
                pass

        attn.load_state_dict(prefix_weights(prefix_dict, self.attn.state_dict()))

        attn.to(torch.bfloat16).to(device)

        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device))

        # 比较余弦相似度 > 0.99
        cosine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(cosine_sim, COSINE_THRESHOLD)

    def test_self_attention_fp16(self):
        """
        测试使用MindIE SD中的Attention实现SelfAttention的功能
        使用Open-Sora中的Attention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        device = "npu"
        # 使用Attention构造 SelfAttention
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )

        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 16, 1152], dtype=torch.float16)

        # 基线attention cpu float32推理
        attn_result = self.attn(hidden_states.to(torch.float32))

        prefix_dict = PREFIX_DICT_SELF_ATTENTION

        for name, param in self.attn.named_parameters():

            if "qkv.weight" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(3, 16, 72, 1152), (0, 0, 0, 8))
                    .reshape(3840, 1152)).transpose(0, 1).contiguous()

            elif "qkv.bias" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(3, 16, 72), (0, 8))
                    .reshape(3840))
            elif "proj.weight" in name:
                param.data = torch.nn.Parameter(
                    torch.nn.functional.pad(param.data.reshape(1152, 16, 72), (0, 8))).reshape(1152, 1280)
            else:
                pass

        attn.load_state_dict(prefix_weights(prefix_dict, self.attn.state_dict()))

        attn.to(torch.float16).to(device)

        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device))

        # 比较余弦相似度 > 0.99
        cosine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(cosine_sim, COSINE_THRESHOLD)

    def test_cross_attention_fp16(self):
        """
        测试使用MindIE SD中的Attention实现CrossAttention的功能
        使用Open-Sora中的MultiHeadCrossAttention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        # 使用Attention构造 CrossAttention
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=1152,  # Cross Attention需要额外配置cross_attention_dim
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )

        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16)
        encoder_hidden_states = torch.randn([1, 240, 1152], dtype=torch.float16)
        # 基线attention cpu float32推理
        attn_result = self.cross_attn(
            hidden_states.to(torch.float32), encoder_hidden_states.to(torch.float32))

        # 加载Open-Sora基线Attention使用的权重
        prefix_dict = PREFIX_DICT_CROSS_ATTENTION

        for name, param in attn.named_parameters():
            for name_raw, param_raw in self.cross_attn.named_parameters():
                if "q_linear.weight" in name_raw and prefix_dict.get("q_linear.weight") in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(16, 72, 1152),
                                                (0, 0, 0, 8)).reshape(1280, 1152)).transpose(0, 1).contiguous()

                elif "q_linear.bias" in name_raw and prefix_dict.get("q_linear.bias") in name:
                    param.data = torch.nn.Parameter(torch.nn.functional.pad(param_raw.data.reshape(16, 72),
                                                                            (0, 8)).reshape(1280))

                elif "kv_linear.weight" in name_raw and prefix_dict.get("kv_linear.weight") in name:

                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, 16, 72, 1152),
                                                (0, 0, 0, 8, 0, 0)).reshape(2560, 1152)).transpose(0, 1).contiguous()

                elif "kv_linear.bias" in name_raw and prefix_dict.get("kv_linear.bias") in name:

                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, 16, 72),
                                                (0, 8)).reshape(2560))
                elif "proj.weight" in name_raw and prefix_dict.get("proj.weight") in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(1152, 16, 72), (0, 8))).reshape(1152, 1280)
                elif "proj.bias" in name_raw and prefix_dict.get("proj.bias") in name:
                    param.data = param_raw.data
                else:
                    pass

        device = "npu"
        attn.load_state_dict(attn.state_dict())
        attn.to(torch.float16).to(device)

        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device), encoder_hidden_states.to(device))

        # 比较余弦相似度 > 0.99
        csoine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(csoine_sim, COSINE_THRESHOLD)

    def test_cross_attention_bf16(self):
        """
        测试使用MindIE SD中的Attention实现CrossAttention的功能
        使用Open-Sora中的MultiHeadCrossAttention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        # 使用Attention构造 CrossAttention

        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=1152,  # Cross Attention需要额外配置cross_attention_dim
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )

        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.bfloat16)
        encoder_hidden_states = torch.randn([1, 240, 1152], dtype=torch.bfloat16)
        # 基线attention cpu float32推理
        attn_result = self.cross_attn(
            hidden_states.to(torch.float32), encoder_hidden_states.to(torch.float32))

        # 加载Open-Sora基线Attention使用的权重
        prefix_dict = PREFIX_DICT_CROSS_ATTENTION

        for name, param in attn.named_parameters():
            for name_raw, param_raw in self.cross_attn.named_parameters():
                if "q_linear.weight" in name_raw and prefix_dict.get("q_linear.weight") in name:

                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(16, 72, 1152),
                                                (0, 0, 0, 8)).reshape(1280, 1152)).transpose(0, 1).contiguous()

                elif "q_linear.bias" in name_raw and prefix_dict.get("q_linear.bias") in name:
                    param.data = torch.nn.Parameter(torch.nn.functional.pad(param_raw.data.reshape(16, 72),
                                                                            (0, 8)).reshape(1280))

                elif "kv_linear.weight" in name_raw and prefix_dict.get("kv_linear.weight") in name:

                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, 16, 72, 1152),
                                                (0, 0, 0, 8, 0, 0)).reshape(2560, 1152)).transpose(0, 1).contiguous()

                elif "kv_linear.bias" in name_raw and prefix_dict.get("kv_linear.bias") in name:

                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, 16, 72),
                                                (0, 8)).reshape(2560))
                elif "proj.weight" in name_raw and prefix_dict.get("proj.weight") in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(1152, 16, 72), (0, 8))).reshape(1152, 1280)
                elif "proj.bias" in name_raw and prefix_dict.get("proj.bias") in name:
                    param.data = param_raw.data
                else:
                    pass

        device = "npu"
        attn.load_state_dict(attn.state_dict())
        attn.to(torch.bfloat16).to(device)

        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device), encoder_hidden_states.to(device))

        # 比较余弦相似度 > 0.99
        csoine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(csoine_sim, COSINE_THRESHOLD)


if __name__ == '__main__':
    torch.manual_seed(1234)  # 1234: rand seed
    torch_npu.npu.set_device(0)
    unittest.main()