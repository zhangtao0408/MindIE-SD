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

import logging
import sys
import unittest
from typing import List

import torch

sys.path.append('../')
from mindiesd.schedulers.rectified_flow import RFlowScheduler, validate_add_noise, validate_init_params, validate_step
from mindiesd.utils import ModelInitError, ParametersInvalid

logger = logging.getLogger()
logger.setLevel(logging.INFO)


class TestValidateInitParams(unittest.TestCase):
    @validate_init_params
    def init_func(self, num_timesteps, num_sampling_steps):
        pass

    def test_invalid_timesteps_type(self):
        num_timesteps = "1000"
        num_sampling_steps = 30

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)

    def test_invalid_sampling_steps_type(self):
        num_timesteps = 1000
        num_sampling_steps = "30"

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)

    def test_wrong_timesteps_nagative_value(self):
        num_timesteps = -1000
        num_sampling_steps = 30

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)
    
    def test_wrong_timesteps_greater_value(self):
        num_timesteps = 2000
        num_sampling_steps = 30

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)

    def test_wrong_sampling_steps_nagative_value(self):
        num_timesteps = 1000
        num_sampling_steps = -30

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)
    
    def test_wrong_sampling_steps_greater_value(self):
        num_timesteps = 1000
        num_sampling_steps = 600

        with self.assertRaises(ModelInitError):
            self.init_func(num_timesteps, num_sampling_steps)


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
        self.scheduler = RFlowScheduler(num_timesteps=500, num_sampling_steps=20)

    @validate_add_noise
    def add_noise(self, original_samples, noise, timesteps):
        return original_samples + noise

    def test_valid_parameters(self):
        original_samples = torch.randn(3, 3, 3, 3, 3)
        noise = torch.randn(3, 3, 3, 3, 3)
        timesteps = torch.randn(5)

        result = self.add_noise(original_samples, noise, timesteps)
        self.assertIsInstance(result, torch.Tensor)

    def test_invalid_original_samples(self):
        original_samples = torch.randn(3, 3, 3, 3, 3).detach().numpy()  # 错误类型
        noise = torch.randn(3, 3, 3, 3, 3).detach().numpy()
        timesteps = torch.randn(5).detach().numpy()

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)
    
    def test_invalid_dim_original_samples(self):
        original_samples = torch.randn(3, 3, 3, 3)  # 错误维度
        noise = torch.randn(3, 3, 3, 3, 3)
        timesteps = torch.randn(5)

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)

    def test_invalid_noise(self):
        original_samples = torch.randn(3, 3, 3, 3, 3).detach().numpy()
        noise = torch.randn(3, 3, 3, 3, 3).detach().numpy()  # 错误类型
        timesteps = torch.randn(5).detach().numpy()

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)
    
    def test_invalid_dim_noise(self):
        original_samples = torch.randn(3, 3, 3, 3, 3)
        noise = torch.randn(3, 3, 3, 3)  # 错误维度
        timesteps = torch.randn(5)

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)

    def test_invalid_timesteps(self):
        original_samples = torch.randn(3, 3, 3, 3, 3).detach().numpy()
        noise = torch.randn(3, 3, 3, 3, 3).detach().numpy()
        timesteps = torch.randn(5).detach().numpy()  # 错误类型

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)
    
    def test_invalid_dim_timesteps(self):
        original_samples = torch.randn(3, 3, 3, 3, 3)
        noise = torch.randn(3, 3, 3, 3, 3)
        timesteps = torch.randn(5, 5)  # 错误维度

        with self.assertRaises(ParametersInvalid):
            _ = self.add_noise(original_samples, noise, timesteps)


class TestValidateStep(unittest.TestCase):
    def setUp(self):
        self.rflowscheduler = RFlowScheduler(1000, 30)

    @validate_step
    def step(self, pred: torch.Tensor,
             timesteps: List[float],
             i: int,
             noise: torch.Tensor,
             guidance_scale: float = 7.0):
        pass

    def test_invalid_pred_type(self):
        pred = [1.0, 1.0, 1.0, 1.0, 1.0]
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)

    def test_invalid_pred_dim(self):
        pred = torch.randn(3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)

    def test_invalid_timesteps_type(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = "0.0, 1.0, 2.0, 3.0, 4.0"
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)
    
    def test_invalid_timesteps_dim(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0]
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)

    def test_invalid_i_type(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = "1"
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)
    
    def test_invalid_i_range(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = 5
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)

    def test_invalid_noise_type(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3).detach().numpy()
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)

    def test_invalid_guidance_scale_type(self):
        pred = torch.randn(3, 3, 3, 3, 3)
        timesteps = [0.0, 1.0, 2.0, 3.0, 4.0]
        i = 1
        noise = torch.randn(3, 3, 3, 3, 3)
        guidance_scale = 7.0

        with self.assertRaises(ParametersInvalid):
            self.rflowscheduler.step(pred, timesteps, i, noise, guidance_scale)


if __name__ == '__main__':
    unittest.main()
