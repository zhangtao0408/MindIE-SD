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
import os
import logging
import sys
sys.path.append('../')

import torch
import torch.nn as nn
import torch_npu
from safetensors.torch import save_file

from mindiesd.models.model_utils import DiffusionModel
from mindiesd.config_utils import ConfigMixin
from mindiesd.models import STDiT3, STDiT3Config
from mindiesd.utils.file_utils import MODELDATA_FILE_PERMISSION

logger = logging.getLogger()
logger.setLevel(logging.INFO)
torch.npu.set_device(0)
NPU = "npu"


class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.dit = STDiT3(STDiT3Config())
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)


class ModelConfig(STDiT3Config):
    config_name = "ditconfig.json"

    def __init__(self, use_cache):
        super().__init__(use_cache=use_cache)


class TestModelPth(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./ditmodel.pth"

    def __init__(self, config):
        super().__init__(config)
        self.dit = STDiT3(config)
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)


class TestModelSafetensors(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./ditmodel.safetensors"

    def __init__(self, config):
        super().__init__(config)
        self.dit = STDiT3(config)
    
    def forward(self, x, timestep, y, fps, width, height):
        return self.dit(x, timestep, y, fps=fps, width=width, height=height)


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


class TestDiffusionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234) # 1234: rand seed
        self.model = TestModel().to(torch.bfloat16)
        torch.save(self.model.state_dict(), "./test_models/ditmodel.pth")
        os.chmod("./test_models/ditmodel.pth", MODELDATA_FILE_PERMISSION)
        torch.save(self.model.state_dict(), "./test_models/invalid_ditmodel.safetensors")
        os.chmod("./test_models/invalid_ditmodel.safetensors", MODELDATA_FILE_PERMISSION)
        save_file(self.model.state_dict(), "./test_models/ditmodel.safetensors")
        os.chmod("./test_models/ditmodel.safetensors", MODELDATA_FILE_PERMISSION)
        save_file(self.model.state_dict(), "./test_models/invalid_ditmodel.pth")
        os.chmod("./test_models/invalid_ditmodel.pth", MODELDATA_FILE_PERMISSION)

    @torch.no_grad()
    def test_from_pretrained_pth(self):
        test_model = TestModelPth.from_pretrained("./test_models", dtype=torch.bfloat16)
        x = torch.randn([2, 4, 9, 90, 160], dtype=torch.bfloat16)
        timestep = torch.randint(0, 1000, [2], dtype=torch.float32)
        y = torch.randn([2, 1, 300, 4096], dtype=torch.bfloat16)
        device = NPU
        test_model.to(device).eval()
        self.model.to(device).eval()
        x = x.to(device)
        y = y.to(device)
        timestep = timestep.to(device)
        fps = torch.tensor([8], device=NPU, dtype=torch.bfloat16)
        height = torch.tensor([720], device=NPU, dtype=torch.bfloat16)
        width = torch.tensor([1280], device=NPU, dtype=torch.bfloat16)
        test_result = test_model.forward(x, timestep, y, fps=fps, width=width, height=height).reshape(1, -1)
        result = self.model.forward(x, timestep, y, fps=fps, width=width, height=height).reshape(1, -1)
        self.assertGreater(torch.cosine_similarity(test_result, result)[0], 0.999)
        test_model = None
        torch.npu.empty_cache()
    
    @torch.no_grad()
    def test_from_pretrained_safetensors(self):
        test_model = TestModelSafetensors.from_pretrained("./test_models", dtype=torch.bfloat16)
        x = torch.randn([2, 4, 9, 90, 160], dtype=torch.bfloat16)
        timestep = torch.randint(0, 1000, [2], dtype=torch.float32)
        y = torch.randn([2, 1, 300, 4096], dtype=torch.bfloat16)
        device = NPU
        test_model.to(device)
        self.model.to(device)
        x = x.to(device)
        y = y.to(device)
        timestep = timestep.to(device)
        fps = torch.tensor([8], device=NPU, dtype=torch.bfloat16)
        height = torch.tensor([720], device=NPU, dtype=torch.bfloat16)
        width = torch.tensor([1280], device=NPU, dtype=torch.bfloat16)
        test_result = test_model.forward(x, timestep, y, fps=fps, width=width, height=height).reshape(1, -1)
        result = self.model.forward(x, timestep, y, fps=fps, width=width, height=height).reshape(1, -1)
        self.assertGreater(torch.cosine_similarity(test_result, result)[0], 0.999)
        test_model = None
        torch.npu.empty_cache()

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
    
    @torch.no_grad()
    def test_default_param_none(self):
        x = torch.randn([2, 4, 9, 90, 160], dtype=torch.bfloat16)
        timestep = torch.randint(0, 1000, [2], dtype=torch.float32)
        y = torch.randn([2, 1, 300, 4096], dtype=torch.bfloat16)
        device = NPU
        self.model.to(device).eval()
        x = x.to(device)
        y = y.to(device)
        timestep = timestep.to(device)
        fps = None
        height = None
        width = None
        result = self.model.forward(x, timestep, y, fps=fps, width=width, height=height).reshape(1, -1)
        result = self.model.forward(x, timestep, y).reshape(1, -1)
        self.assertIsInstance(result, torch.Tensor)


if __name__ == '__main__':
    unittest.main()