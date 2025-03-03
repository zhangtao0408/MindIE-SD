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

import sys
import unittest
from unittest.mock import patch
sys.path.append('../')

import torch
from device import DEVICE_ID
from mindiesd.models import STDiT3, STDiT3Config
from mindiesd.utils import ModelInitError

torch.npu.set_device(DEVICE_ID)
NPU = "npu"


class TestSTDiT3(unittest.TestCase):
    def test_init(self):
        with patch.dict('sys.modules', {'opensora': None}):
            with self.assertRaises(ModelInitError) as context:
                STDiT3(STDiT3Config())
            self.assertIn("Failed to find the opensora library", str(context.exception))


if __name__ == '__main__':
    unittest.main()