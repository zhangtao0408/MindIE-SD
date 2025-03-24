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
from mindiesd.layers.flash_attn.attention_operate import (
    AttentionOperateBase, register_op_duo, register_op_800, device_duo_op, device_800_op)


@register_op_800("test_op")
@register_op_duo("test_op")
class TestOperator(AttentionOperateBase):
    supported_layout = ["BNSD", "BSH"]
    supported_dtype = [torch.float32]
    
    @classmethod
    def is_supported_shape(cls, attn_param: AttentionParam) -> bool:
        return True
  
    @classmethod
    def forward_attn_bnsd(cls, attn_param, query, key, value, mask=None, scale=None) -> None:
        return "bnsd"

    @classmethod
    def forward_attn_bsnd(cls, attn_param, query, key, value, mask=None, scale=None) -> None:
        return "bsnd"

    @classmethod
    def forward_attn_bsh(cls, attn_param, query, key, value, mask=None, scale=None) -> None:
        return "bsh"
        

class TestAttentionOperator(unittest.TestCase):
    def test_operator_registry_duo(self):
        op = device_duo_op.get_all()
        self.assertIn("test_op", op)
        test_op = device_duo_op.get("test_op")
    
    def test_operator_registry_800(self):
        op = device_800_op.get_all()
        self.assertIn("test_op", op)
        test_op = device_800_op.get("test_op")


if __name__ == '__main__':
    unittest.main()