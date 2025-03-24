#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2025. Huawei Technologies Co.,Ltd. All rights reserved.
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
sys.path.append('../')

import torch

from mindiesd.layers.flash_attn.common import AttentionParam
from mindiesd.layers.flash_attn.attention_func import get_attention_function_runtime


class TestAttentionFunction(unittest.TestCase):
    def test_attention_device_valid(self):
        """设备获取为910时,返回非空结果"""
        sys.modules['torch_npu'].npu.get_device_name.return_value = 'Ascend910'

        attn_param = AttentionParam(2, 16, 64, 128, 128, torch.float16)
        query = torch.randn([2, 32, 16, 64], dtype=torch.float16)
        key = torch.randn([2, 32, 16, 64], dtype=torch.float16)
        value = torch.randn([2, 32, 16, 64], dtype=torch.float16)

        func = get_attention_function_runtime(attn_param, query, key, value)
        self.assertIsNotNone(func)


if __name__ == '__main__':
    unittest.main()

