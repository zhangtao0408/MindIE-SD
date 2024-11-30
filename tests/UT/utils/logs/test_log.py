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

import sys
from io import StringIO
import unittest
import logging
import importlib
from unittest.mock import MagicMock

sys.path.append('../')
sys.modules['torch_npu'] = MagicMock()
sys.modules['torch_npu'].npu.get_device_name.return_value = 'Ascend'
sys.modules['torch_npu'].__spec__ = "None"


class TestLog(unittest.TestCase):
    def setUp(self):
        """修改logger中的stream为StringIO,进行日志捕获"""
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        self.string_io = StringIO()
        for handler in logger.handlers:
            if handler.__class__ is logging.StreamHandler:
                handler.stream = self.string_io
    
    def tearDown(self):
        """回退StringIO为正常日志功能"""
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        for handler in logger.handlers:
            if handler.__class__ is logging.StreamHandler:
                handler.stream = sys.stdout

    def test_log_inject(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        inject_chars = [
            '\f', '\r', '\b', '\t', '\v', '\n',
            '\u000A', '\u000D', '\u000C', '\u000B',
            '\u0008', '\u007F', '\u0009'
        ]
        for inject in inject_chars:
            logger.info("test %s inject", inject)
            self.assertNotIn(inject, self.string_io.getvalue().rstrip('\n'))
            # 清空StringIO
            self.string_io.truncate(0)
            self.string_io.seek(0)

    def test_log_repetitive_space(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        error_log = "test" + "  " * 10 + "logs!"
        logger.info(error_log)
        self.assertNotIn("  ", self.string_io.getvalue().rstrip('\n'))
        # 清空StringIO
        self.string_io.truncate(0)
        self.string_io.seek(0)

    def test_log_long_str(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        max_log_string_len = getattr(lib, 'MAX_LOG_STRING_LEN')
        error_log = "test_long_str " * 1024
        logger.info(error_log)
        self.assertLessEqual(len(self.string_io.getvalue().rstrip('\n')), max_log_string_len)
        # 清空StringIO
        self.string_io.truncate(0)
        self.string_io.seek(0)

    def test_log_func(self):
        lib = importlib.import_module('mindiesd.utils.logs.logging')
        logger = getattr(lib, 'logger')
        try:
            logger.critical("Test critical!")
            logger.debug("Test debug!")
            logger.error("Test error!")
            logger.warning("Test warning!")
            logger.info("Test info!")
        except Exception as e:
            self.fail(f"An exception was raised: {e}")


if __name__ == '__main__':
    unittest.main()