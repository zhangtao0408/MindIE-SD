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
import sys
sys.path.append('../')

import torch
import torch.nn as nn
from safetensors.torch import save_file
from device import DEVICE_ID
from mindiesd.models.model_utils import DiffusionModel
from mindiesd.config_utils import ConfigMixin
from mindiesd.layers.attention import Attention
from mindiesd.utils.file_utils import MODELDATA_FILE_PERMISSION
from mindiesd.utils.logs.logging import logger


class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention(1280, 16, False, False)
    
    def forward(self, x):
        return self.attention(x)


class ModelConfig(ConfigMixin):
    config_name = "config.json"

    def __init__(self, dimension, num_heads, qkv_bias, qk_norm):
        self.dimension = dimension
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm


class TestModelPth(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./model.pth"

    def __init__(self, config):
        super().__init__(config)
        self.attention = Attention(
            config.dimension, config.num_heads, config.qkv_bias, config.qk_norm)
    
    def forward(self, x):
        return self.attention(x)

    def load_weights(self, state_dict, shard=False):
        with torch.no_grad():
            if not shard:
                self.load_state_dict(state_dict)
                return {}
            else:
                self.load_state_dict(state_dict, strict=False)
                return state_dict.keys()


class TestModelSafetensors(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./model.safetensors"

    def __init__(self, config):
        super().__init__(config)
        self.attention = Attention(
            config.dimension, config.num_heads, config.qkv_bias, config.qk_norm)
    
    def forward(self, x):
        return self.attention(x)

    def load_weights(self, state_dict, shard=False):
        with torch.no_grad():
            if not shard:
                self.load_state_dict(state_dict)
                return {}
            else:
                self.load_state_dict(state_dict, strict=False)
                return state_dict.keys()


class TestModelInvalidPth(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./invalid_model.pth"

    def __init__(self, config):
        super().__init__(config)
        self.attention = Attention(
            config.dimension, config.num_heads, config.qkv_bias, config.qk_norm)
    
    def forward(self, x):
        return self.attention(x)


class TestModelInvalidSafetensors(DiffusionModel):
    config_class = ModelConfig
    weigths_name = "./invalid_model.safetensors"

    def __init__(self, config):
        super().__init__(config)
        self.attention = Attention(
            config.dimension, config.num_heads, config.qkv_bias, config.qk_norm)
    
    def forward(self, x):
        return self.attention(x)


class ModelConfigInvalid(ConfigMixin):
    config_name = "invalid_config.json"

    def __init__(self, dimension, num_heads, qkv_bias, qk_norm):
        self.dimension = dimension
        self.num_heads = num_heads
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm


class TestModelConfigInvalid(DiffusionModel):
    config_class = ModelConfigInvalid
    weigths_name = "./model.pth"

    def __init__(self, config):
        super().__init__(config)
        self.attention = Attention(
            config.dimension, config.num_heads, config.qkv_bias, config.qk_norm)
    
    def forward(self, x):
        return self.attention(x)


class TestDiffusionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234) # 1234: rand seed
        self.model = TestModel()
        torch.save(self.model.state_dict(), "./test_models/model.pth")
        os.chmod("./test_models/model.pth", MODELDATA_FILE_PERMISSION)
        torch.save(self.model.state_dict(), "./test_models/invalid_model.safetensors")
        os.chmod("./test_models/invalid_model.safetensors", MODELDATA_FILE_PERMISSION)
        save_file(self.model.state_dict(), "./test_models/model.safetensors")
        os.chmod("./test_models/model.safetensors", MODELDATA_FILE_PERMISSION)
        save_file(self.model.state_dict(), "./test_models/invalid_model.pth")
        os.chmod("./test_models/invalid_model.pth", MODELDATA_FILE_PERMISSION)

    def test_from_pretrained_pth(self):
        test_model = TestModelPth.from_pretrained("./test_models", dtype=torch.float16)
        inputs = torch.randn([1, 64, 1280], dtype=torch.float16)
        import torch_npu
        torch_npu.npu.set_device(DEVICE_ID)
        device = "npu"
        test_model.to(device)
        self.model.to(device)
        inputs = inputs.to(device)
        test_result = test_model.forward(inputs).reshape(1, -1)
        result = self.model.forward(inputs).reshape(1, -1)
        self.assertGreater(torch.cosine_similarity(test_result, result)[0], 0.999)
    
    def test_from_pretrained_safetensors(self):
        test_model = TestModelSafetensors.from_pretrained("./test_models", dtype=torch.float16)
        inputs = torch.randn([1, 64, 1280], dtype=torch.float16)
        import torch_npu
        torch_npu.npu.set_device(DEVICE_ID)
        device = "npu"
        test_model.to(device)
        self.model.to(device)
        inputs = inputs.to(device)
        test_result = test_model.forward(inputs).reshape(1, -1)
        result = self.model.forward(inputs).reshape(1, -1)
        self.assertGreater(torch.cosine_similarity(test_result, result)[0], 0.999)

    def test_from_pretrained_invalid_config(self):
        try:
            test_model = TestModelConfigInvalid.from_pretrained("./test_models", dtype=torch.float16)
        except Exception as e:
            logger.error(e)
            test_model = None
        self.assertIsNone(test_model)

    def test_from_pretrained_invalid_pth(self):
        try:
            test_model = TestModelInvalidPth.from_pretrained("./test_models", dtype=torch.float16)
        except Exception as e:
            logger.error(e)
            test_model = None
        self.assertIsNone(test_model)

    def test_from_pretrained_invalid_safetensors(self):
        try:
            test_model = TestModelInvalidSafetensors.from_pretrained("./test_models", dtype=torch.float16)
        except Exception as e:
            logger.error(e)
            test_model = None
        self.assertIsNone(test_model)


if __name__ == '__main__':
    unittest.main()