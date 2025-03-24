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

from mindiesd.layers.flash_attn.common import lru_cache_by_attn_param, AttentionParam, attn_cache


class TestCacheByAttnParam(unittest.TestCase):
    def test_update_cache(self):
        
        @lru_cache_by_attn_param()
        def test_cache(attn_param: AttentionParam):
            if attn_param.batch_size > 10:
                return "case 0"
            else:
                return "case 1"
        
        param = AttentionParam(20, 16, 64, 128, 128, torch.float32)
        out = test_cache(param)
        self.assertIn(param.to_hash(), attn_cache)
        self.assertEqual(attn_cache[param.to_hash()], "case 0")



if __name__ == '__main__':
    unittest.main()