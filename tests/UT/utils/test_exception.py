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

import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.append('../')
sys.modules['torch_npu'] = MagicMock()
sys.modules['torch_npu'].npu.get_device_name.return_value = 'Ascend'
sys.modules['torch_npu'].__spec__ = "None"

from mindiesd.utils import (ParametersInvalid, ConfigError,
    TorchError, ModelInitError, ModelExecError)


class TestException(unittest.TestCase):
    def test_parameter_exception(self):
        value_string = "Test parameter exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise ParametersInvalid(value_string)
        self.assertEqual(str(context.exception), "[MIE07E000001] Parameters invalid. " + value_string)
    
    def test_config_exception(self):
        value_string = "Test config exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise ConfigError(value_string)
        self.assertEqual(str(context.exception), "[MIE07E000002] Config parameter err. " + value_string)
    
    def test_torch_exception(self):
        value_string = "Test torch exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise TorchError(value_string)
        self.assertEqual(str(context.exception), "[MIE07E000003] Torch exec err. " + value_string)
    
    def test_model_init_exception(self):
        value_string = "Test model init exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise ModelInitError(value_string)
        self.assertEqual(str(context.exception), "[MIE07E000004] Model init err. " + value_string)
    
    def test_model_exec_exception(self):
        value_string = "Test model exec exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise ModelExecError(value_string)
        self.assertEqual(str(context.exception), "[MIE07E000005] Model exec err. " + value_string)


if __name__ == '__main__':
    unittest.main()