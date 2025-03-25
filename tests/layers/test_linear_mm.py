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
import torch_npu
import torch.nn as nn

sys.path.append('../')
from mindiesd.layers import Linear

OUT_FEATURES = 1152
IN_FEATURES = 1280
BATCH = 2
SEQLEN = 16
HIDDEN_SIZE = 1152


class TestLinearModes(unittest.TestCase):
    def setUp(self):
        self.q = nn.Linear(OUT_FEATURES, IN_FEATURES).to("npu").to(torch.float16)
        self.x = torch.randn(BATCH, SEQLEN, HIDDEN_SIZE, dtype=torch.float16).to("npu")
        self.result = self.q(self.x)
        self.result_cpu = self.result.to("cpu").to(dtype=torch.float32).reshape(1, -1)

    def test_linear_mmv3(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_mmv3_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)
        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv3(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv3_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv3").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_mmv2(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_mmv2_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="matmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv2(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        self.q_sd.weight.transpose(0, 1)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")

    def test_linear_bmmv2_no_t(self):
        self.q_sd = Linear(OUT_FEATURES, IN_FEATURES, op_type="batchmatmulv2").to("npu").to(torch.float16)
        self.q_sd.weight.data.copy_(self.q.weight.data)
        self.q_sd.bias.data.copy_(self.q.bias.data)
        result_sd = self.q_sd(self.x)
        result_sd_cpu = result_sd.to("cpu").to(dtype=torch.float32).reshape(1, -1)

        cosine_sim = torch.cosine_similarity(self.result_cpu, result_sd_cpu)[0]

        delta = (self.result_cpu - result_sd_cpu).abs()
        max_error = delta.max().item()
        mean_error = delta.mean().item()

        self.assertGreater(cosine_sim, 0.999, f"Cosine similarity too low.")


if __name__ == "__main__":
    unittest.main()