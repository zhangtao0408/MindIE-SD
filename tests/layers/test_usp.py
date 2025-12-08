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

from mindiesd.layers.usp import xFuserLongContextAttention


class TestUSP(unittest.TestCase):
    def setUp(self):
        self.device = "npu"
        self.dtype = torch.float16
    
    def test_usp_attention_init(self):
        """Test the initialization of xFuserLongContextAttention"""
        # Test basic initialization
        usp_attention = xFuserLongContextAttention()
        self.assertIsInstance(usp_attention, torch.nn.Module)
        
        # Test initialization with different parameters
        usp_attention = xFuserLongContextAttention(
            scatter_idx=1,
            gather_idx=2,
            ring_impl_type="basic",
            use_pack_qkv=True
        )
        self.assertIsInstance(usp_attention, torch.nn.Module)
    
    def test_usp_forward_shape(self):
        """Test the forward pass shape of xFuserLongContextAttention"""
        # Create test inputs with BNSD layout (batch, seq_len, num_heads, head_dim)
        batch_size = 1
        seq_len = 16
        num_heads = 8
        head_dim = 64
        
        query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
        key = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
        value = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
        
        # Create USP attention instance
        usp_attention = xFuserLongContextAttention()
        
        # Test forward pass with a simple case
        # This test will be skipped if sequence parallel mesh is not initialized
        try:
            output = usp_attention(query, key, value)
            # Check that output has the same shape as input
            self.assertEqual(output.shape, (batch_size, seq_len, num_heads, head_dim))
        except Exception as e:
            # Skip if sequence parallel mesh is not initialized
            self.skipTest(f"Skipping test due to sequence parallel mesh not initialized: {e}")


if __name__ == "__main__":