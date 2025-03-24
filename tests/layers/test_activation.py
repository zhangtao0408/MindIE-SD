#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
import torch
import torch.nn as nn
import torch_npu

sys.path.append('../')
from device import DEVICE_ID
from mindiesd.layers.activation import get_activation_layer, GELU
from mindiesd.utils import ParametersInvalid


class TestActivation(unittest.TestCase):
    def test_get_activation_layer_valid(self):
        func = get_activation_layer('gelu')
        self.assertIsInstance(func, nn.Module)
    
    def test_get_activation_layer_invalid(self):
        with self.assertRaises(ParametersInvalid):
            func = get_activation_layer('test')
    
    def test_gelu(self):
        tensor = torch.randn(size=(1, 2, 3)).to(f"npu:{DEVICE_ID}")
        gelu = GELU(approximate="test")
        with self.assertRaises(ParametersInvalid):
            output = gelu(tensor)


if __name__ == '__main__':
    torch.manual_seed(1234)
    torch_npu.npu.set_device(DEVICE_ID)
    unittest.main()