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
import torch
import types
from typing import Dict

sys.path.append('../')
from mindiesd.layers.attention import ReconstitutionAttention

sys.path.append('./open_sora')
from opensora.models.layers.blocks import Attention, MultiHeadCrossAttention

from rotary_embedding_torch import RotaryEmbedding as rope
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def prefix_weights(prefix_dict: Dict, weights):
    prefix_weights = {}
    for key in prefix_dict.keys():
        weight_key = key + '.weight'
        if weight_key in weights:
            prefix_weights[prefix_dict[key] + '.weight'] = weights[weight_key]

        bias_key = key + '.bias'
        if bias_key in weights:
            prefix_weights[prefix_dict[key] + '.bias'] = weights[bias_key]
    return prefix_weights


# open-sora cross attention 中forward依赖xformers，需要改写成cpu计算
def cross_attention_forward(self, x, cond, mask=None):
    # query/value: img tokens; key: condition; mask: if padding tokens
    B, N, C = x.shape

    q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
    kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
    k, v = kv.unbind(2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask)
    x = x.transpose(1, 2)
    x = x.view(B, -1, C)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class TestAttentionLayer(unittest.TestCase):
    def setUp(self):
        self.rope = rope(72) # 72 is head_dim
        self.attn = Attention(
            dim=1152,
            num_heads=16,
            qkv_bias=True,
            qk_norm=True,
            rope=self.rope.rotate_queries_or_keys
        )

        self.cross_attn = MultiHeadCrossAttention(
            d_model=1152,
            num_heads=16,
        )
        self.cross_attn.forward = types.MethodType(cross_attention_forward, self.cross_attn)

    def test_self_attention(self):
        """
        测试Attention和OpenSora的SelfAttention的权重映射和精度
        """
        import torch_npu
        torch_npu.npu.set_device(0)
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
            attention_norm='llama_rms_norm',
            position_embedding='rope',
        )
        prefix_dict = {
            "qkv": "qkv_proj",
            "q_norm": "norm_q",
            "k_norm": "norm_k",
            "proj": "out_proj",
        }
        attn.load_state_dict(prefix_weights(prefix_dict, self.attn.state_dict()), strict=False)
        attn.to(torch.float16).to("npu")

        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16)
        reconstitution_result = attn(hidden_states.to("npu")).reshape(1, -1)
        attn_result = self.attn(hidden_states.to(torch.float32)).to(torch.float16).reshape(1, -1).to("npu")
        csoine_sim = torch.cosine_similarity(reconstitution_result, attn_result)[0]
        self.assertGreaterEqual(csoine_sim, 0.99)
    
    def test_cross_attention(self):
        """
        测试Attention和OpenSora的CrossAttention的权重映射和精度
        """
        import torch_npu
        torch_npu.npu.set_device(0)
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=1152,
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )
        prefix_dict = {
            "q_linear": "q_proj",
            "kv_linear": "kv_proj",
            "proj": "out_proj",
        }
        attn.load_state_dict(prefix_weights(prefix_dict, self.cross_attn.state_dict()), strict=False)
        attn.to(torch.float16).to("npu")

        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16)
        encoder_hidden_states = torch.randn([1, 240, 1152], dtype=torch.float16)
        reconstitution_result = attn(hidden_states.to("npu"), encoder_hidden_states.to("npu")).reshape(1, -1)
        
        attn_result = self.cross_attn(
            hidden_states.to(torch.float32), encoder_hidden_states.to(torch.float32))
        attn_result = attn_result.to(torch.float16).reshape(1, -1).to("npu")

        csoine_sim = torch.cosine_similarity(reconstitution_result, attn_result)[0]
        self.assertGreaterEqual(csoine_sim, 0.99)


if __name__ == '__main__':
    torch.manual_seed(1234) # 1234: rand seed
    unittest.main()