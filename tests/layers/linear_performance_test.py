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
from time import time
import logging
import torch
import torch.nn as nn


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)

sys.path.append('../')
from mindiesd import Linear
OUT_FEATURES = 1152
IN_FEATURES = 1280
BATCH = 2
SEQLEN = 16
HIDDEN_SIZE = 1152


class TestLinearModes(unittest.TestCase):
    results = []  # 用于存储每个测试用例的执行时间和配置

    @classmethod
    def tearDownClass(cls):
        # 找出执行时间最短的算子及配置
        fastest_test = min(cls.results, key=lambda x: x[2])
        logging.info("\nExecution Times:")
        for test_name, op_type, execution_time in cls.results:
            logging.info(f"{test_name} ({op_type}): {execution_time:.6f} seconds")
        logging.info(
            f"\nFastest Operator: {fastest_test[0]} ({fastest_test[1]}) with time {fastest_test[2]:.6f} seconds")

    def setUp(self):

        self.q = nn.Linear(OUT_FEATURES, IN_FEATURES, device="npu", dtype=torch.bfloat16)
        self.x = torch.randn(BATCH, SEQLEN, HIDDEN_SIZE, device="npu", dtype=torch.float16)

    def run_test_and_measure_time(self, test_name, op_type, transpose_weight=True):
        """通用函数，用于运行测试并测量时间"""
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, device="npu", dtype=torch.bfloat16, op_type=op_type)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        if transpose_weight:
            self.q_sd.weight.transpose(0, 1)
        start_time = time()
        result_sd = self.q_sd(self.x)
        end_time = time()

        execution_time = end_time - start_time
        self.results.append((test_name, op_type, execution_time))

        logging.info(f"{test_name} ({op_type}) completed in {execution_time:.6f} seconds.")

    def test_linear_mmv3(self):
        self.run_test_and_measure_time("test_linear_mmv3", "matmulv3", transpose_weight=True)

    def test_linear_mmv3_no_t(self):
        self.run_test_and_measure_time("test_linear_mmv3_no_t", "matmulv3", transpose_weight=False)

    def test_linear_bmmv3(self):
        self.run_test_and_measure_time("test_linear_bmmv3", "batchmatmulv3", transpose_weight=True)

    def test_linear_bmmv3_no_t(self):
        self.run_test_and_measure_time("test_linear_bmmv3_no_t", "batchmatmulv3", transpose_weight=False)

    def test_linear_mmv2(self):
        self.run_test_and_measure_time("test_linear_mmv2", "matmulv2", transpose_weight=True)

    def test_linear_mmv2_no_t(self):
        self.run_test_and_measure_time("test_linear_mmv2_no_t", "matmulv2", transpose_weight=False)

    def test_linear_bmmv2(self):
        self.run_test_and_measure_time("test_linear_bmmv2", "batchmatmulv2", transpose_weight=True)

    def test_linear_bmmv2_no_t(self):
        self.run_test_and_measure_time("test_linear_bmmv2_no_t", "batchmatmulv2", transpose_weight=False)


if __name__ == "__main__":
    unittest.main()