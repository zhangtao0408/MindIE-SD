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

import sys
import unittest
from unittest.mock import MagicMock

import torch

from mindiesd.utils import ParametersInvalid, ConfigError
from mindiesd.models.vae import check_init_params, check_get_latent_size, check_decode

sys.path.append('../')


class TestCheckInitParams(unittest.TestCase):

    def setUp(self):
        self.mock_config = MagicMock()

    @check_init_params
    def init_func(self, config):
        pass

    def test_invalid_param_types(self):
        self.mock_config.vae_2d = ["from_pretrained", "subfolder", "micro_batch_size"]
        self.mock_config.freeze_vae_2d = "False"
        self.mock_config.micro_frame_size = "17"
        self.mock_config.shift = [-0.10, 0.34, 0.27, 0.98]
        self.mock_config.scale = "3.85, 2.32, 2.33, 3.06"
        self.mock_config.set_patch_parallel = "False"

        with self.assertRaises(ConfigError):
            self.init_func(self.mock_config)


class TestCheckGetLatentSize(unittest.TestCase):

    @check_get_latent_size
    def forward_func(self, input_size):
        pass

    def test_valid_parameters(self):
        input_size = (32, 720, 1280)

        try:
            self.forward_func(input_size)
        except ParametersInvalid:
            self.fail("Invalid parameters raised unexpectedly!")

    def test_invalid_input_size_type(self):
        input_size = [32, 720, 1280]

        with self.assertRaises(ParametersInvalid):
            self.forward_func(input_size)

    def test_invalid_input_size_dimension(self):
        input_size = (720, 1280)

        with self.assertRaises(ParametersInvalid):
            self.forward_func(input_size)

    def test_wrong_input_size_value(self):
        input_size = (0, -720, -1280)

        with self.assertRaises(ParametersInvalid):
            self.forward_func(input_size) 


class TestCheckDecode(unittest.TestCase):

    @check_decode
    def forward_func(self, z, num_frames):
        pass

    def test_valid_parameters(self):
        z = torch.randn(1, 4, 9, 90, 160)
        num_frames = 32

        try:
            self.forward_func(z, num_frames)
        except ParametersInvalid:
            self.fail("Invalid parameters raised unexpectedly!")

    def test_invalid_z_type(self):
        z = (1, 4, 9, 90, 160)
        num_frames = 32

        with self.assertRaises(ParametersInvalid):
            self.forward_func(z, num_frames)

    def test_invalid_num_frames_type(self):
        z = torch.randn(1, 4, 9, 90, 160)
        num_frames = "32"

        with self.assertRaises(ParametersInvalid):
            self.forward_func(z, num_frames)

    def test_wrong_z_dimension(self):
        z = torch.randn(1, 4, 9, 90)
        num_frames = 32

        with self.assertRaises(ParametersInvalid):
            self.forward_func(z, num_frames) 

    def test_wrong_num_frames_value(self):
        z = torch.randn(1, 4, 9, 90, 160)
        num_frames = -32

        with self.assertRaises(ParametersInvalid):
            self.forward_func(z, num_frames) 


if __name__ == '__main__':
    unittest.main()