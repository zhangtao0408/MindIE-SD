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
import torch_npu
from torch.nn import functional as F
sys.path.append('../')
from mindiesd.layers.flash_attention import npu_flash_attn_func

logger = logging.getLogger()
logger.setLevel(logging.INFO)


class TestFlashAttentionLayer(unittest.TestCase):
    def test_prompt_flash_attention(self):
        device = "npu"
        shape_list = [[1, 5, 1024, 64], [2, 8, 1024, 80], [2, 10, 3072, 72]]
        for shape in shape_list:
            batch, head, seqlen, headdim = shape[0], shape[1], shape[2], shape[3]
            query = torch.randn(size=(batch, head, seqlen, headdim))
            key = torch.randn(size=(batch, head, seqlen, headdim))
            value = torch.randn(size=(batch, head, seqlen, headdim))
            for dtype in (torch.float16, torch.bfloat16):
                query_npu = query.to(dtype=dtype).to(device)
                key_npu = key.to(dtype=dtype).to(device)
                value_npu = value.to(dtype=dtype).to(device)
                npu_result = npu_flash_attn_func(query_npu, key_npu, value_npu, enable_flash_attn=True)
                common_result = F.scaled_dot_product_attention(query, key, value)
                # 比较余弦相似度 > 0.99
                csoine_sim = torch.cosine_similarity(
                    npu_result.to("cpu").to(dtype=torch.float32).reshape(1, -1), common_result.reshape(1, -1))[0]
                self.assertGreaterEqual(csoine_sim, 0.99)
    
    def test_flash_attention_score(self):
        device = "npu"
        shape_list = [[100, 5, 64, 64], [10, 8, 1024, 80], [20, 5, 3072, 72]]
        for shape in shape_list:
            batch, head, seqlen, headdim = shape[0], shape[1], shape[2], shape[3]
            query = torch.randn(size=(batch, head, seqlen, headdim))
            key = torch.randn(size=(batch, head, seqlen, headdim))
            value = torch.randn(size=(batch, head, seqlen, headdim))
            for dtype in (torch.float16, torch.bfloat16):
                query_npu = query.to(dtype=dtype).to(device)
                key_npu = key.to(dtype=dtype).to(device)
                value_npu = value.to(dtype=dtype).to(device)
                npu_result = npu_flash_attn_func(query_npu, key_npu, value_npu, enable_flash_attn=True)
                common_result = F.scaled_dot_product_attention(query, key, value)
                # 比较余弦相似度 > 0.99
                csoine_sim = torch.cosine_similarity(
                    npu_result.to("cpu").to(dtype=torch.float32).reshape(1, -1), common_result.reshape(1, -1))[0]
                self.assertGreaterEqual(csoine_sim, 0.99)

    def test_flash_attention_math(self):
        device = "npu"
        shape_list = [[1, 5, 1024, 64], [2, 8, 2048, 80], [1, 10, 3072, 72]]
        for shape in shape_list:
            batch, head, seqlen, headdim = shape[0], shape[1], shape[2], shape[3]
            query = torch.randn(size=(batch, head, seqlen, headdim))
            key = torch.randn(size=(batch, head, seqlen, headdim))
            value = torch.randn(size=(batch, head, seqlen, headdim))
            for dtype in (torch.float16, torch.float32):
                query_npu = query.to(dtype=dtype).to(device)
                key_npu = key.to(dtype=dtype).to(device)
                value_npu = value.to(dtype=dtype).to(device)
                npu_result = npu_flash_attn_func(query_npu, key_npu, value_npu, enable_flash_attn=False)
                common_result = F.scaled_dot_product_attention(query, key, value)
                # 比较余弦相似度 > 0.99
                csoine_sim = torch.cosine_similarity(
                    npu_result.to("cpu").to(dtype=torch.float32).reshape(1, -1), common_result.reshape(1, -1))[0]
                self.assertGreaterEqual(csoine_sim, 0.99)


if __name__ == '__main__':
    torch.manual_seed(1234) # 1234: rand seed
    torch_npu.npu.set_device(0)
    unittest.main()