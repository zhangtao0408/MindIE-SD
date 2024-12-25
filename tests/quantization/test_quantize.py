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
import torch.nn as nn
from mindiesd.config_utils import QuantConfig, LayerQuantConfig
from mindiesd.layers.norm import AdaLayerNorm
from mindiesd.quantization.layer import QuantLinear, QuantAdaLayerNorm
from mindiesd.quantization.mode import QuantAlgo
from mindiesd.quantization.quantize import smooth_quantize_atb_mode, smooth_quantize, quantize


class TestSmoothQuantize(unittest.TestCase):

    def test_smooth_quantize_atb_mode_with_adalayernorm(self):
        layer = AdaLayerNorm(hidden_size=[2, 256])
        cfg = QuantConfig()
        dtype = torch.float16
        quant_layer, is_modified = smooth_quantize_atb_mode("test_layer", layer, cfg, dtype)
        self.assertIsInstance(quant_layer, QuantAdaLayerNorm)
        self.assertTrue(is_modified)

    def test_smooth_quantize_atb_mode_with_linear(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig()
        dtype = torch.float16
        quant_layer, is_modified = smooth_quantize_atb_mode("test_layer", layer, cfg, dtype)
        self.assertIsInstance(quant_layer, QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_atb_mode_with_unsupported_layer(self):
        layer = nn.ReLU()
        cfg = QuantConfig()
        dtype = torch.float16
        quant_layer, is_modified = smooth_quantize_atb_mode("test_layer", layer, cfg, dtype)
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)

    def test_smooth_quantize_with_supported_algo(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgo.W8A8)
        dtype = torch.float16
        quant_layer, is_modified = smooth_quantize("test_layer", layer, cfg, dtype)
        self.assertIsInstance(quant_layer, QuantLinear)
        self.assertTrue(is_modified)

    def test_smooth_quantize_with_unsupported_algo(self):
        layer = nn.Linear(10, 10)
        cfg = QuantConfig(quant_algo=QuantAlgo.FP8)
        dtype = torch.float16
        quant_layer, is_modified = smooth_quantize("test_layer", layer, cfg, dtype)
        self.assertEqual(quant_layer, layer)
        self.assertFalse(is_modified)


class TestQuantize(unittest.TestCase):

    def test_quantize_with_non_quant_config(self):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig()
        quantized_model = quantize(model, cfg)
        self.assertEqual(quantized_model, model)

    def test_quantize_with_empty_model(self):
        model = nn.Sequential()
        cfg = QuantConfig()
        quantized_model = quantize(model, cfg)
        self.assertEqual(quantized_model, model)

    def test_quantize_with_excluded_layer(self):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(exclude_layers=["0.weight"])
        quantized_model = quantize(model, cfg)
        self.assertEqual(quantized_model, model)

    def test_quantize_with_supported_layer(self):
        model = nn.Sequential(nn.Linear(10, 10))
        cfg = LayerQuantConfig(quantized_layers={"0": QuantConfig(quant_algo=QuantAlgo.W8A8)})
        quantized_model = quantize(model, cfg)
        self.assertIsInstance(quantized_model[0], QuantLinear)


if __name__ == '__main__':
    unittest.main()
