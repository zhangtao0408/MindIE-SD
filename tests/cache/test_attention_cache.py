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


class TestAttentionCache(unittest.TestCase):
    def test_cache_func(self):
        result = [0, 1, 2, 3, 4,
                  5, 6, 7, 8, 9,
                  5, 6, 7, 8, 9,
                  5, 6, 7, 8, 9,
                  20, 21, 22, 23, 24,
                  20, 21, 22, 23, 24,
                  30, 31, 32, 33, 34]
        steps_count = 7
        blocks_count = 5

        config = CacheConfig(
            method="attention_cache",
            blocks_count=blocks_count,
            steps_count=steps_count,
            step_start=1,
            step_end=5,
            step_interval=3)
        agent = CacheAgent(config)

        def test_cache_func(i):
            return i

        for _ in range(5):  # 多次运行测试
            cache_result = []
            for step in range(steps_count):
                for block in range(blocks_count):
                    res = agent.apply(test_cache_func, step * blocks_count + block)
                    cache_result.append(res)
            self.assertEqual(cache_result, result)
    
    def test_cache_func_two_result(self):
        result = [
            (0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
            (4, 0), (4, 1), (4, 2), (4, 3), (4, 4),
            (6, 0), (6, 1), (6, 2), (6, 3), (6, 4)]
        steps_count = 7
        blocks_count = 5
        
        config = CacheConfig(
            method="attention_cache",
            blocks_count=blocks_count,
            steps_count=steps_count,
            step_start=1,
            step_end=5,
            step_interval=3)
        agent = CacheAgent(config)

        def test_cache_func(i, j):
            return i, j

        for _ in range(5):  # 多次运行测试
            cache_result = []
            for step in range(steps_count):
                for block in range(blocks_count):
                    res = agent.apply(test_cache_func, step, block)
                    cache_result.append(res)
            self.assertEqual(cache_result, result)


if __name__ == '__main__':
    unittest.main()