# !/usr/bin/env python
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
from mindiesd import RMSNorm

sys.path.append('../')


class TestRMSNorm(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

        self.batch_size = 2
        self.sequence_length = 5
        self.hidden_dim = 4
        self.eps = 1e-6
        self.rmsnorm = RMSNorm(hidden_size=self.hidden_dim, eps=self.eps).to("npu")
        self.hidden_states = torch.randn(self.batch_size, self.sequence_length, self.hidden_dim).to("npu")

    def test_fused_vs_non_fused(self):
        output_non_fused = self.rmsnorm(self.hidden_states, if_fused=False)
        output_fused = self.rmsnorm(self.hidden_states, if_fused=True)

        self.assertTrue(
            torch.allclose(output_non_fused, output_fused, atol=1e-6),
            "Fused and Non-Fused outputs do not match!"
        )


if __name__ == "__main__":
    unittest.main()