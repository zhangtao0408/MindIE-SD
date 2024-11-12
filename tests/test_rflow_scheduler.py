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
import logging
import sys
import torch
from unittest.mock import MagicMock

sys.path.append('../')
from mindiesd.schedulers.rectified_flow import RFlowScheduler, validate_add_noise
from mindiesd.utils import ConfigError, ModelInitError, ParametersInvalid
logger = logging.getLogger()
logger.setLevel(logging.INFO)


class TestRFlowScheduler(unittest.TestCase):
    def setUp(self):
        self.scheduler = RFlowScheduler(num_timesteps=500, num_sampling_steps=20)

    def test_step(self):
        pred = torch.randn([2, 4, 9, 90, 160], dtype=torch.float32)
        timesteps = [(1.0 - i / self.scheduler.num_sampling_steps) * self.scheduler.num_timesteps
                     for i in range(self.scheduler.num_sampling_steps)]
        timesteps = [torch.tensor([t]) for t in timesteps]
        i = 9
        noise = torch.randn([1, 4, 9, 90, 160], dtype=torch.float16)
        result = self.scheduler.step(pred, timesteps, i, noise)
        self.assertEqual(result.shape, (1, 4, 9, 90, 160))

class TestValidateAddNoise(unittest.TestCase):

    def setUp(self):
        @validate_add_noise
        def add_noise(self, original_samples, noise, timesteps):
            return original_samples + noise

    def test_valid_parameters(self):
        original_samples = torch.randn(3, 3).float()
        noise = torch.randn(3, 3).float()
        timesteps = torch.tensor(5).int()

        result = self.add_noise(self, original_samples, noise, timesteps)
        self.assertIsInstance(result, torch.FloatTensor)

    def test_invalid_original_samples(self):
        original_samples = torch.randn(3, 3).int()  # 错误类型
        noise = torch.randn(3, 3).float()
        timesteps = torch.tensor(5).int()

        with self.assertRaises(ParametersInvalid):
            self.add_noise(self, original_samples, noise, timesteps)

    def test_invalid_noise(self):
        original_samples = torch.randn(3, 3).float()
        noise = torch.randn(3, 3).int()  # 错误类型
        timesteps = torch.tensor(5).int()

        with self.assertRaises(ParametersInvalid):
            self.add_noise(self, original_samples, noise, timesteps)

    def test_invalid_timesteps(self):
        original_samples = torch.randn(3, 3).float()
        noise = torch.randn(3, 3).float()
        timesteps = torch.tensor(5).float()  # 错误类型

        with self.assertRaises(ParametersInvalid):
            self.add_noise(self, original_samples, noise, timesteps)

    def test_timesteps_zero(self):
        original_samples = torch.randn(3, 3).float()
        noise = torch.randn(3, 3).float()
        timesteps = torch.tensor(0).int()

        with self.assertRaises(ParametersInvalid):
            self.add_noise(self, original_samples, noise, timesteps)

if __name__ == '__main__':
    unittest.main()
