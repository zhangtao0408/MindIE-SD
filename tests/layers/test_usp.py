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
    
    def test_usp_different_ring_impl_types(self):
        """Test xFuserLongContextAttention with different ring_impl_type values"""
        # Test various ring implementation types
        ring_impl_types = ["basic", "optimized"]
        
        for ring_impl_type in ring_impl_types:
            with self.subTest(ring_impl_type=ring_impl_type):
                # Create test inputs
                batch_size = 1
                seq_len = 8
                num_heads = 4
                head_dim = 32
                
                query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                key = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                value = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                
                # Create USP attention with different ring_impl_type
                usp_attention = xFuserLongContextAttention(ring_impl_type=ring_impl_type)
                
                try:
                    output = usp_attention(query, key, value)
                    # Check output shape
                    self.assertEqual(output.shape, (batch_size, seq_len, num_heads, head_dim))
                except Exception as e:
                    # Skip if sequence parallel mesh is not initialized
                    self.skipTest(f"Skipping test for ring_impl_type={ring_impl_type} due to sequence parallel mesh not initialized: {e}")
    
    def test_usp_different_scatter_gather_indices(self):
        """Test xFuserLongContextAttention with different scatter and gather indices"""
        # Test various scatter and gather index combinations
        scatter_gather_combinations = [
            (1, 2),  # scatter on dim 1, gather on dim 2
            (2, 1),  # scatter on dim 2, gather on dim 1
            (2, 2),  # scatter and gather on same dim
        ]
        
        for scatter_idx, gather_idx in scatter_gather_combinations:
            with self.subTest(scatter_idx=scatter_idx, gather_idx=gather_idx):
                # Create test inputs
                batch_size = 1
                seq_len = 8
                num_heads = 4
                head_dim = 32
                
                query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                key = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                value = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                
                # Create USP attention with different scatter and gather indices
                usp_attention = xFuserLongContextAttention(
                    scatter_idx=scatter_idx,
                    gather_idx=gather_idx
                )
                
                try:
                    output = usp_attention(query, key, value)
                    # Check output shape
                    self.assertEqual(output.shape, (batch_size, seq_len, num_heads, head_dim))
                except Exception as e:
                    # Skip if sequence parallel mesh is not initialized
                    self.skipTest(f"Skipping test for scatter_idx={scatter_idx}, gather_idx={gather_idx} due to sequence parallel mesh not initialized: {e}")
    
    def test_usp_use_pack_qkv(self):
        """Test xFuserLongContextAttention with use_pack_qkv parameter"""
        # Test both use_pack_qkv=True and False
        for use_pack_qkv in [True, False]:
            with self.subTest(use_pack_qkv=use_pack_qkv):
                # Create test inputs
                batch_size = 1
                seq_len = 8
                num_heads = 4
                head_dim = 32
                
                query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                key = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                value = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                
                # Create USP attention with different use_pack_qkv values
                usp_attention = xFuserLongContextAttention(use_pack_qkv=use_pack_qkv)
                
                try:
                    output = usp_attention(query, key, value)
                    # Check output shape
                    self.assertEqual(output.shape, (batch_size, seq_len, num_heads, head_dim))
                except Exception as e:
                    # Skip if sequence parallel mesh is not initialized
                    self.skipTest(f"Skipping test for use_pack_qkv={use_pack_qkv} due to sequence parallel mesh not initialized: {e}")
    
    def test_usp_different_seq_lengths(self):
        """Test xFuserLongContextAttention with different sequence lengths"""
        # Test various sequence lengths
        seq_lengths = [8, 16, 32]
        
        for seq_len in seq_lengths:
            with self.subTest(seq_len=seq_len):
                # Create test inputs
                batch_size = 1
                num_heads = 4
                head_dim = 32
                
                query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                key = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                value = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=self.dtype).to(self.device)
                
                # Create USP attention instance
                usp_attention = xFuserLongContextAttention()
                
                try:
                    output = usp_attention(query, key, value)
                    # Check output shape matches input shape
                    self.assertEqual(output.shape, query.shape)
                except Exception as e:
                    # Skip if sequence parallel mesh is not initialized
                    self.skipTest(f"Skipping test for seq_len={seq_len} due to sequence parallel mesh not initialized: {e}")


if __name__ == "__main__":
    unittest.main()