#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
import sys
import torch
import torch_npu
import torch.nn as nn

from mindiesd.layers.moe.fused_moe import fuse_grouped_matmul_swiglu_ep


class TestMoE(unittest.TestCase):
    def setUp(self):
        self.device = "npu"
        self.dtype = torch.float16
    
    def test_fuse_grouped_matmul_swiglu_ep(self):
        """Test the fuse_grouped_matmul_swiglu_ep function"""
        # Create a simple transformer-like model for testing
        class MockTransformer(nn.Module):
            def __init__(self):
                super().__init__()
        
        transformer = MockTransformer()
        
        # Test that the function runs without errors
        fused_transformer = fuse_grouped_matmul_swiglu_ep(transformer)
        self.assertIsInstance(fused_transformer, nn.Module)


if __name__ == "__main__":
    unittest.main()
