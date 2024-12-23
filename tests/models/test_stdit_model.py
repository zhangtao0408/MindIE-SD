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

import os
import logging
import sys
import unittest
from unittest.mock import patch
sys.path.append('../')

import torch
import torch.nn as nn
import torch_npu
from safetensors.torch import save_file

from mindiesd.models.model_utils import DiffusionModel
from mindiesd.config_utils import ConfigMixin
from mindiesd.models import STDiT3, STDiT3Config
from mindiesd.utils.file_utils import MODELDATA_FILE_PERMISSION
from mindiesd.utils import ModelInitError

logger = logging.getLogger()
logger.setLevel(logging.INFO)
torch.npu.set_device(0)
NPU = "npu"


class ModelConfig(STDiT3Config):
    config_name = "ditconfig.json"

    def __init__(self, use_cache):
        super().__init__(use_cache=use_cache)


class TestModelInvalidPth(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./invalid_ditmodel.pth"

    def __init__(self, config):
        super().__init__(config)
        self.dit = STDiT3(config)
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)


class TestModelInvalidSafetensors(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./invalid_ditmodel.safetensors"

    def __init__(self, config):
        super().__init__(config)
        self.dit = STDiT3(config)
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)


class ModelConfigInvalid(ConfigMixin):
    config_name = "invalid_ditconfig.json"

    def __init__(self, use_cache):
        super().__init__(use_cache=use_cache)


class TestModelConfigInvalid(DiffusionModel):
    config_class = ModelConfigInvalid
    weigths_name = "./ditmodel.pth"

    def __init__(self, config):
        super().__init__(config)
        self.dit = STDiT3(config)
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)



class TestSTDiT3(unittest.TestCase):
    def test_init(self):
        with patch.dict('sys.modules', {'opensora': None}):
            with self.assertRaises(ModelInitError) as context:
                STDiT3(STDiT3Config())
            self.assertIn("opensora library not found", str(context.exception))


class TestDiffusionModel(unittest.TestCase):
    def test_from_pretrained_invalid_config(self):
        try:
            test_model = TestModelConfigInvalid.from_pretrained("./test_models", dtype=torch.bfloat16)
        except Exception as e:
            logger.error(e)
            test_model = None
            torch.npu.empty_cache()
        self.assertIsNone(test_model)

    @torch.no_grad()
    def test_from_pretrained_invalid_pth(self):
        try:
            test_model = TestModelInvalidPth.from_pretrained("./test_models", dtype=torch.bfloat16)
        except Exception as e:
            logger.error(e)
            test_model = None
            torch.npu.empty_cache()
        self.assertIsNone(test_model)

    @torch.no_grad()
    def test_from_pretrained_invalid_safetensors(self):
        try:
            test_model = TestModelInvalidSafetensors.from_pretrained("./test_models", dtype=torch.bfloat16)
        except Exception as e:
            logger.error(e)
            test_model = None
            torch.npu.empty_cache()
        self.assertIsNone(test_model)


if __name__ == '__main__':
    unittest.main()