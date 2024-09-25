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
import importlib
import logging

import torch
import torch.nn as nn
import safetensors.torch
from .model_load_utils import load_state_dict
from ..config_utils import ConfigMixin

logger = logging.getLogger(__name__) # init python log

DIFFUSER_SAFETENSORS_WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
WEIGHTS_NAME = "diffusion_pytorch_model.bin"

class DiffusionModel(nn.Module):
    config_class = ConfigMixin
    weigths_name = DIFFUSER_SAFETENSORS_WEIGHTS_NAME

    def __init__(self, config):
        super().__init__()
        self.config = config
    
    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        dtype = kwargs.pop('dtype', None) # get dtype from inputs
        real_path = os.path.abspath(model_path)
        if not (os.path.exists(real_path) and os.path.isdir(real_path)):
            raise ValueError(f"{real_path} is invalid!")

        if not issubclass(cls.config_class, ConfigMixin):
            raise ValueError("config_class is not subclass of ConfigMixin.")
        
        init_dict, _ = cls.config_class.load_config(real_path, **kwargs)
        config = cls.config_class(**init_dict) # loading ModelConfig

        model = cls(config) # laoding model with config

        if cls.weigths_name is None:
            raise ValueError("weigths_name is not defined.")
        weights_path = os.path.join(real_path, cls.weigths_name)
        if not (os.path.exists(weights_path) and os.path.isfile(weights_path)):
            raise ValueError(f"'{cls.weigths_name}' is not found in '{model_path}'!")
        state_dict = load_state_dict(weights_path)
        model._load_weights(state_dict)

        if dtype is not None:
            model.to(dtype)
        return model
    
    def _load_weights(self, state_dict):
        with torch.no_grad():
           self.load_state_dict(state_dict)