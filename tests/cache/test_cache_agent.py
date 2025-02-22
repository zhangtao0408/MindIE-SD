#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2025. Huawei Technologies Co.,Ltd. All rights reserved.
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

sys.path.append('../')

from mindiesd.runtime.cache_agent.cache_agent import CacheAgent, CacheConfig
from mindiesd.utils.exception import ConfigError, ParametersInvalid


class TestCacheConfig(unittest.TestCase):
    def test_valid_config(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=8,
            step_interval=3,
            block_start=2,
            block_end=1000)
        agent = CacheAgent(config)
        self.assertIsNotNone(agent)

    def test_invalid_method(self):
        config = CacheConfig(
            method="cache",
            blocks_count=10,
            steps_count=10,
            step_start=3,
            step_end=8,
            step_interval=3)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("not supported", str(context.exception))

    def test_invalid_steps_count(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=0,
            step_start=3,
            step_end=8,
            step_interval=3)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'steps_count' in config must > 0", str(context.exception))
    
    def test_invalid_blocks_count(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=0,
            steps_count=10,
            step_start=3,
            step_end=8,
            step_interval=3)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'blocks_count' in config must > 0", str(context.exception))
    
    def test_invalid_step_start(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=-1,
            step_end=8,
            step_interval=3)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'step_start' in config must >= 0", str(context.exception))
    
    def test_invalid_step_interval(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=8,
            step_interval=0)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'step_interval' in config must > 0", str(context.exception))
    
    def test_invalid_step_end(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=1,
            step_interval=3)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'step_end' must >= 'step_start'", str(context.exception))
    
    def test_invalid_block_start(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=8,
            step_interval=3,
            block_start=-1,
            block_end=1000)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'block_start' in config must >= 0", str(context.exception))
    
    def test_invalid_block_end(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=8,
            step_interval=3,
            block_start=10,
            block_end=8)
        with self.assertRaises(ConfigError) as context:
            CacheAgent(config)
        self.assertIn("The 'block_end' must >= 'block_start'", str(context.exception))
    
    def test_invalid_cache_function(self):
        config = CacheConfig(
            method="attention_cache",
            blocks_count=10,
            steps_count=10,
            step_start=2,
            step_end=8,
            step_interval=3,
            block_start=2,
            block_end=1000)
        agent = CacheAgent(config)
        invalid_func = ""
        with self.assertRaises(ParametersInvalid) as context:
            agent.apply(invalid_func)
        self.assertIn("Input function must be callable.", str(context.exception))


if __name__ == '__main__':
    unittest.main()