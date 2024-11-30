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
import logging
import importlib
from unittest.mock import MagicMock

sys.path.append('../')
sys.modules['torch_npu'] = MagicMock()
sys.modules['torch_npu'].npu.get_device_name.return_value = 'Ascend'
sys.modules['torch_npu'].__spec__ = "None"

MINDIE_LOG_LEVEL = "MINDIE_LOG_LEVEL"


class TestEnvs(unittest.TestCase):
    def test_parser_env_to_dict_case1(self):
        """测试正常配置" sd:info; debug"，解析sd的日志等级功能"""
        lib = importlib.import_module('mindiesd.utils.env')
        parser_env_to_dict = getattr(lib, 'parser_env_to_dict')
        valid_log_levels = getattr(lib, 'VALID_LOG_LEVELS')
        mindie_log_level = " sd:info; debug"
        log_level = parser_env_to_dict(mindie_log_level, valid_log_levels)
        self.assertEqual(log_level.get("sd"), "info")
    
    def test_parser_env_to_dict_case2(self):
        """测试正常配置"sd : info   "，解析sd的日志等级功能"""
        lib = importlib.import_module('mindiesd.utils.env')
        parser_env_to_dict = getattr(lib, 'parser_env_to_dict')
        valid_log_levels = getattr(lib, 'VALID_LOG_LEVELS')
        mindie_log_level = "sd : info   "
        log_level = parser_env_to_dict(mindie_log_level, valid_log_levels)
        self.assertEqual(log_level.get("sd"), "info")
    
    def test_parser_env_to_dict_case3(self):
        """测试重复配置"sd : info;sd:debug "，解析sd的日志等级功能"""
        lib = importlib.import_module('mindiesd.utils.env')
        parser_env_to_dict = getattr(lib, 'parser_env_to_dict')
        valid_log_levels = getattr(lib, 'VALID_LOG_LEVELS')
        mindie_log_level = "sd : info;sd:debug "
        log_level = parser_env_to_dict(mindie_log_level, valid_log_levels)
        self.assertEqual(log_level.get("sd"), "debug")
    
    def test_parser_env_to_dict_invalid_case1(self):
        """测试异常配置等级为不支持字符，字符串解析过滤功能"""
        lib = importlib.import_module('mindiesd.utils.env')
        parser_env_to_dict = getattr(lib, 'parser_env_to_dict')
        valid_log_levels = getattr(lib, 'VALID_LOG_LEVELS')
        mindie_log_level = "sd : dinfo   "
        log_level = parser_env_to_dict(mindie_log_level, valid_log_levels)
        self.assertIsNone(log_level.get("sd", None))
    
    def test_parser_env_to_dict_invalid_case2(self):
        """测试异常配置等级为不支持字符，字符串解析过滤功能"""
        lib = importlib.import_module('mindiesd.utils.env')
        parser_env_to_dict = getattr(lib, 'parser_env_to_dict')
        valid_log_levels = getattr(lib, 'VALID_LOG_LEVELS')
        mindie_log_level = "dinfo   "
        log_level = parser_env_to_dict(mindie_log_level, valid_log_levels)
        self.assertIsNone(log_level.get("*", None))

    def test_valid_env_log_level(self):
        """测试正常log_level配置"""
        lib = importlib.import_module('mindiesd.utils.env')
        env_var = getattr(lib, 'EnvVar')
        test_envs = ["critical", "debug", "error", "info", "warn"]
        for log_level in test_envs:
            os.environ[MINDIE_LOG_LEVEL] = log_level
            env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
            self.assertEqual(env.component_log_level, log_level)

            os.environ[MINDIE_LOG_LEVEL] = "sd:" + log_level
            env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
            self.assertEqual(env.component_log_level, log_level)

            os.environ[MINDIE_LOG_LEVEL] = "other:" + log_level
            env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
            self.assertEqual(env.component_log_level, "info")
    
    def test_valid_env_disable_log_level(self):
        """测试日志级别设置为null关掉所有日志"""
        lib = importlib.import_module('mindiesd.utils.env')
        env_var = getattr(lib, 'EnvVar')
        disable_log_level = "null"
        os.environ[MINDIE_LOG_LEVEL] = disable_log_level
        env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
        self.assertTrue(env.disable_log)

        os.environ[MINDIE_LOG_LEVEL] = "sd:  " + disable_log_level
        env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
        self.assertTrue(env.disable_log)

        os.environ[MINDIE_LOG_LEVEL] = "other:  " + disable_log_level
        env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))
        self.assertFalse(env.disable_log)

    def test_invalid_env_log_level(self):
        lib = importlib.import_module('mindiesd.utils.env')
        env_var = getattr(lib, 'EnvVar')
        long_string = "invalid env \n" * 50
        os.environ[MINDIE_LOG_LEVEL] = long_string
        with self.assertRaises(ValueError):
            env = env_var(os.getenv(MINDIE_LOG_LEVEL, ""))


if __name__ == '__main__':
    unittest.main()