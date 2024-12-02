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
import importlib
from unittest.mock import MagicMock

sys.path.append('../')
sys.modules['torch_npu'] = MagicMock()
sys.modules['torch_npu'].npu.get_device_name.return_value = 'Ascend'
sys.modules['torch_npu'].__spec__ = "None"


class TestException(unittest.TestCase):
    def test_parameter_exception(self):
        lib = importlib.import_module('mindiesd.utils')
        parameters_invalid = getattr(lib, 'ParametersInvalid')
        value_string = "Test parameter exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise parameters_invalid(value_string)
        self.assertEqual(str(context.exception), "[MIE06E000001] Parameters invalid. " + value_string)
    
    def test_config_exception(self):
        lib = importlib.import_module('mindiesd.utils')
        config_error = getattr(lib, 'ConfigError')
        value_string = "Test config exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise config_error(value_string)
        self.assertEqual(str(context.exception), "[MIE06E000002] Config parameter err. " + value_string)
    
    def test_torch_exception(self):
        lib = importlib.import_module('mindiesd.utils')
        torch_error = getattr(lib, 'TorchError')
        value_string = "Test torch exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise torch_error(value_string)
        self.assertEqual(str(context.exception), "[MIE06E000003] Torch exec err. " + value_string)
    
    def test_model_init_exception(self):
        lib = importlib.import_module('mindiesd.utils')
        modelinit_error = getattr(lib, 'ModelInitError')
        value_string = "Test model init exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise modelinit_error(value_string)
        self.assertEqual(str(context.exception), "[MIE06E000004] Model init err. " + value_string)
    
    def test_model_exec_exception(self):
        lib = importlib.import_module('mindiesd.utils')
        modelexec_error = getattr(lib, 'ModelExecError')
        value_string = "Test model exec exception!"

        with self.assertRaises(Exception, msg="not raise") as context: 
            raise modelexec_error(value_string)
        self.assertEqual(str(context.exception), "[MIE06E000005] Model exec err. " + value_string)


if __name__ == '__main__':
    unittest.main()