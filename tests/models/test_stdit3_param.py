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
from mindiesd.utils import ConfigError, ModelInitError, ParametersInvalid
from mindiesd.models.stdit3 import check_init_params, check_forward_params

class TestCheckInitParams(unittest.TestCase):

    def setUp(self):
        self.mock_config = MagicMock()

    @check_init_params
    def init_func(self, config):
        pass

    def test_incorrect_param_types(self):
        self.mock_config.input_size = [1, 2]
        self.mock_config.in_channels = '3'
        self.mock_config.caption_channels = '4'
        self.mock_config.enable_flash_attn = 'True'
        self.mock_config.enable_sequence_parallelism = 'False'
        self.mock_config.use_cache = 'True'
        self.mock_config.cache_interval = '5'
        self.mock_config.cache_start = '6'
        self.mock_config.num_cache_layer = '7'
        self.mock_config.cache_start_steps = '8'

        with self.assertRaises(ModelInitError):
            self.init_func(self.mock_config)

    def test_wrong_int_params(self):
        # Set up the mock config with negative int values
        self.mock_config.input_size = (1, 2)
        self.mock_config.in_channels = -3
        self.mock_config.caption_channels = -4
        self.mock_config.enable_flash_attn = True
        self.mock_config.enable_sequence_parallelism = False
        self.mock_config.use_cache = True
        self.mock_config.cache_interval = -5
        self.mock_config.cache_start = 0
        self.mock_config.num_cache_layer = -7
        self.mock_config.cache_start_steps = -8

        with self.assertRaises(ModelInitError):
            self.init_func(self.mock_config)

class TestCheckForwardParams(unittest.TestCase):

    @check_forward_params
    def forward_func(self, x, timestep, y, mask=None, x_mask=None, fps=None, height=None, width=None, t_idx=0):
        pass

    def test_valid_parameters(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        try:
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)
        except ParametersInvalid:
            self.fail("ParametersInvalid raised unexpectedly!")

    def test_invalid_x_dimension(self):
        x = torch.randn(1, 2, 3, 4)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_timestep_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1, 2)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_y_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_mask_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2, 3)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_x_mask_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2, 3)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_height_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1, 2)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_width_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1, 2)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_fps_type(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = "30"
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_t_idx_type(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = "0"

        with self.assertRaises(ParametersInvalid):
            self.forward_func(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

if __name__ == '__main__':
    unittest.main()