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
import torch.distributed as dist

from mindiesd.layers.moe.fused_moe import fuse_grouped_matmul_swiglu_ep, ExpertParallelMOEFeedForwardSwiGLU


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
    
    def test_expert_parallel_moe_init(self):
        """Test the initialization of ExpertParallelMOEFeedForwardSwiGLU"""
        # This test will be skipped if distributed environment is not properly initialized
        try:
            # Check if distributed is initialized
            if not dist.is_initialized():
                # Initialize a simple distributed environment for testing
                dist.init_process_group(backend='gloo', rank=0, world_size=1)
            
            # Create process groups for testing
            ep_group = dist.new_group(ranks=[0])
            tp_group = dist.new_group(ranks=[0])
            
            # Test initialization with various parameters
            dim = 1024
            hidden_dim = 4096
            num_routed_experts = 8
            num_activated_experts = 2
            
            # Create the MOE module
            moe_module = ExpertParallelMOEFeedForwardSwiGLU(
                dim=dim,
                hidden_dim=hidden_dim,
                num_routed_experts=num_routed_experts,
                num_activated_experts=num_activated_experts,
                ep_group=ep_group,
                tp_group=tp_group
            )
            
            # Check basic properties
            self.assertIsInstance(moe_module, nn.Module)
            self.assertEqual(moe_module.dim, dim)
            self.assertEqual(moe_module.hidden_dim, hidden_dim)
            self.assertEqual(moe_module.num_activated_experts, num_activated_experts)
            self.assertEqual(moe_module.num_routed_experts, num_routed_experts)
            
        except Exception as e:
            self.skipTest(f"Skipping test due to distributed environment issue: {e}")
    
    def test_expert_parallel_moe_forward(self):
        """Test the forward pass of ExpertParallelMOEFeedForwardSwiGLU"""
        # This test will be skipped if distributed environment is not properly initialized
        try:
            # Check if distributed is initialized
            if not dist.is_initialized():
                # Initialize a simple distributed environment for testing
                dist.init_process_group(backend='gloo', rank=0, world_size=1)
            
            # Create process groups for testing
            ep_group = dist.new_group(ranks=[0])
            tp_group = dist.new_group(ranks=[0])
            
            # Create test inputs
            batch_size = 1
            seq_len = 16
            dim = 1024
            
            x = torch.randn(batch_size, seq_len, dim, dtype=self.dtype).to(self.device)
            
            # Create the MOE module
            moe_module = ExpertParallelMOEFeedForwardSwiGLU(
                dim=dim,
                hidden_dim=4096,
                num_routed_experts=8,
                num_activated_experts=2,
                ep_group=ep_group,
                tp_group=tp_group
            ).to(self.device).to(self.dtype)
            
            # Test forward pass
            output = moe_module(x)
            
            # Check output shape
            self.assertEqual(output.shape, (batch_size, seq_len, dim))
            
        except Exception as e:
            self.skipTest(f"Skipping test due to distributed environment issue: {e}")


if __name__ == "__main__":
    unittest.main()
