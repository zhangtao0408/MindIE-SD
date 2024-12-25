#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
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
# limitations under the License.

import unittest

import torch
import torch_npu
from mindiesd.quantization.layer import QuantAdaLayerNorm, QuantLinear


class TestQuantAdaLayerNorm(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()

    def test_forward(self):
        hidden_size = 64
        eps = 1e-6
        layer_norm = QuantAdaLayerNorm(hidden_size, eps).npu()

        x = torch.randn(32, hidden_size).to(torch.float16).npu()
        shift = torch.randn(2, hidden_size).to(torch.float16).npu()
        scale = torch.randn(hidden_size).to(torch.float16).npu()

        output = layer_norm(x, shift, scale)
        self.stream.synchronize()
        self.assertEqual(output.shape, x.shape)
        self.assertIsInstance(output, torch.Tensor)


class TestQuantLinear(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()

    def test_forward(self):
        in_features = 128
        out_features = 64
        linear = QuantLinear(in_features, out_features, bias=True).npu()

        x = torch.randn(32, in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_flatten_linear(self):
        in_features = 128
        out_features = 64
        linear = QuantLinear(in_features, out_features, bias=True).npu()

        x = torch.randn(32, 8, 4, in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static(self):
        in_features = 128
        out_features = 64
        linear = QuantLinear(in_features, out_features, bias=True, is_dynamic=False).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.quant_matmul(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic(self):
        in_features = 128
        out_features = 64
        linear = QuantLinear(in_features, out_features, bias=True, is_dynamic=True).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.quant_matmul(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)


if __name__ == '__main__':
    unittest.main()
