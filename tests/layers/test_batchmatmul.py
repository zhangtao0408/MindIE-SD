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
import torch
import torch.nn.functional as F

sys.path.append('../')
from mindiesd.layers.batchmatmul_forward import batchmatmul_forward


class TestBatchMatMulForward(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("npu:10")
        torch.npu.set_device(self.device)

        self.batch_size = 2
        self.m = 75888
        self.k = 6144
        self.n = 9216

        self.x1 = torch.randn((self.batch_size, self.m, self.k), device=self.device, dtype=torch.float16)
        self.x2 = torch.randn((self.batch_size, self.k, self.n), device=self.device, dtype=torch.float16)

        self.reference_result = torch.bmm(self.x1, self.x2)

    def test_batchmatmul_forward_v3(self):
        y_matmulv3 = batchmatmul_forward(self.x1, self.x2, version="v3")

        y_matmulv3_cpu = y_matmulv3.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        reference_cpu = self.reference_result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(y_matmulv3_cpu, reference_cpu)[0]

        self.assertGreater(cosine_sim.item(), 0.99, "Cosine similarity is too low for version v3!")

        delta = (y_matmulv3_cpu - reference_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

    def test_batchmatmul_forward_v3duo(self):
        y_matmulv3duo = batchmatmul_forward(self.x1, self.x2, version="v3duo")

        y_matmulv3duo_cpu = y_matmulv3duo.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        reference_cpu = self.reference_result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(y_matmulv3duo_cpu, reference_cpu)[0]

        self.assertGreater(cosine_sim.item(), 0.99, "Cosine similarity is too low for version v3!")

        delta = (y_matmulv3duo_cpu - reference_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

    def test_batchmatmul_forward_other(self):
        y_matmulv3 = batchmatmul_forward(self.x1, self.x2, version="111")

        y_matmulv3_cpu = y_matmulv3.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        reference_cpu = self.reference_result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(y_matmulv3_cpu, reference_cpu)[0]

        self.assertGreater(cosine_sim.item(), 0.99, "Cosine similarity is too low for version v3!")

        delta = (y_matmulv3_cpu - reference_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

    def test_batchmatmul_forward_v2(self):
        y_matmulv2 = batchmatmul_forward(self.x1, self.x2, version="v2")

        y_matmulv2_cpu = y_matmulv2.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        reference_cpu = self.reference_result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(y_matmulv2_cpu, reference_cpu)[0]

        self.assertGreater(cosine_sim.item(), 0.99, "Cosine similarity is too low for version v2!")

        delta = (y_matmulv2_cpu - reference_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()


if __name__ == "__main__":
    unittest.main()