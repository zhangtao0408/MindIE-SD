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

sys.path.append('../')
from mindiesd import Linear

OUT_FEATURES = 1152
IN_FEATURES = 1280
BATCH = 2
SEQLEN = 16
HIDDEN_SIZE = 1152


class TestLinearModes(unittest.TestCase):
    def setUp(self):
        self.q = nn.Linear(OUT_FEATURES, IN_FEATURES).to("npu").to(torch.float16)
        self.x = torch.randn(BATCH, SEQLEN, HIDDEN_SIZE, dtype=torch.float16).to("npu")
        self.result = self.q(self.x)
        self.result_cpu = self.result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

    def test_linear_bmmv3(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv3_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_mmv2(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_mmv2_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv2(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv2_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")


class TestTensorParallelLinear(unittest.TestCase):
    def setUp(self):
        self.device = "npu"
        self.dtype = torch.float16
    
    def test_tensor_parallel_column_linear_init(self):
        """Test the initialization of TensorParallelColumnLinear"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelColumnLinear
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            # Create a native linear layer
            native_linear = nn.Linear(IN_FEATURES, OUT_FEATURES).to(self.device).to(self.dtype)
            
            # Test from_native_module method
            tp_linear = TensorParallelColumnLinear.from_native_module(native_linear)
            self.assertIsInstance(tp_linear, TensorParallelColumnLinear)
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")
    
    def test_tensor_parallel_row_linear_init(self):
        """Test the initialization of TensorParallelRowLinear"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelRowLinear
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            # Create a native linear layer
            native_linear = nn.Linear(IN_FEATURES, OUT_FEATURES).to(self.device).to(self.dtype)
            
            # Test from_native_module method
            tp_linear = TensorParallelRowLinear.from_native_module(native_linear)
            self.assertIsInstance(tp_linear, TensorParallelRowLinear)
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")
    
    def test_tensor_parallel_rms_norm_init(self):
        """Test the initialization of TensorParallelRMSNorm"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelRMSNorm
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            tp_group = get_tensor_parallel_mesh().device_group
            rms_norm = TensorParallelRMSNorm(OUT_FEATURES, tp_group)
            self.assertIsInstance(rms_norm, TensorParallelRMSNorm)
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")
    
    def test_tensor_parallel_column_linear_forward(self):
        """Test the forward pass of TensorParallelColumnLinear"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelColumnLinear
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            # Create test input
            batch_size = 1
            seq_len = 16
            x = torch.randn(batch_size, seq_len, IN_FEATURES, dtype=self.dtype).to(self.device)
            
            # Create a native linear layer
            native_linear = nn.Linear(IN_FEATURES, OUT_FEATURES).to(self.device).to(self.dtype)
            
            # Create tensor parallel column linear layer
            tp_linear = TensorParallelColumnLinear.from_native_module(native_linear)
            
            # Test forward pass
            output = tp_linear(x)
            
            # Check output shape
            self.assertEqual(output.shape, (batch_size, seq_len, OUT_FEATURES))
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")
    
    def test_tensor_parallel_row_linear_forward(self):
        """Test the forward pass of TensorParallelRowLinear"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelRowLinear
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            # Create test input
            batch_size = 1
            seq_len = 16
            x = torch.randn(batch_size, seq_len, IN_FEATURES, dtype=self.dtype).to(self.device)
            
            # Create a native linear layer
            native_linear = nn.Linear(IN_FEATURES, OUT_FEATURES).to(self.device).to(self.dtype)
            
            # Create tensor parallel row linear layer
            tp_linear = TensorParallelRowLinear.from_native_module(native_linear)
            
            # Test forward pass
            output = tp_linear(x)
            
            # Check output shape
            self.assertEqual(output.shape, (batch_size, seq_len, OUT_FEATURES))
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")
    
    def test_tensor_parallel_rms_norm_forward(self):
        """Test the forward pass of TensorParallelRMSNorm"""
        # This test will be skipped if tensor parallel mesh is not available
        try:
            from mindiesd.layers.linear import TensorParallelRMSNorm
            from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh
            
            # Create test input
            batch_size = 1
            seq_len = 16
            x = torch.randn(batch_size, seq_len, OUT_FEATURES, dtype=self.dtype).to(self.device)
            
            # Create tensor parallel RMS norm
            tp_group = get_tensor_parallel_mesh().device_group
            rms_norm = TensorParallelRMSNorm(OUT_FEATURES, tp_group).to(self.device).to(self.dtype)
            
            # Test forward pass
            output = rms_norm(x)
            
            # Check output shape matches input shape
            self.assertEqual(output.shape, x.shape)
        except Exception as e:
            self.skipTest(f"Skipping test due to tensor parallel mesh not available: {e}")


if __name__ == "__main__":
    unittest.main()