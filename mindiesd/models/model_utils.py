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
import json

import torch
import torch.nn as nn

from .model_load_utils import load_state_dict
from ..config_utils import ConfigMixin, QuantConfig
from ..utils import file_utils

from ..utils import ModelInitError

DIFFUSER_SAFETENSORS_WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
WEIGHTS_NAME = "diffusion_pytorch_model.bin"


class DiffusionModel(nn.Module):
    config_class = ConfigMixin
    weigths_name = DIFFUSER_SAFETENSORS_WEIGHTS_NAME

    def __init__(self, config):
        super().__init__()
        self.config = config

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device


    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        dtype = kwargs.pop('dtype', None) # get dtype from kwargs
        model_path = file_utils.standardize_path(model_path)
        file_utils.check_dir_safety(model_path, permission_mode=file_utils.MODELDATA_DIR_PERMISSION)
        if not issubclass(cls.config_class, ConfigMixin):
            raise ModelInitError("config_class is not subclass of ConfigMixin.")

        # 2. load config_class from json
        init_dict, _ = cls.config_class.load_config(model_path, **kwargs)
        config = cls.config_class(**init_dict)

        # 3. init model with config
        model = cls(config)
        if hasattr(model, "init_quantize"):
            model.init_quantize()
        if hasattr(model, "quant_config") and isinstance(model.quant_config, QuantConfig):
            cls.weigths_name = f'quant_model_weight_{model.quant_config.quant_algo}.safetensors'
            cls.weigths_name = cls.weigths_name.lower()

        weights_path = os.path.join(model_path, cls.weigths_name)

        is_sharded = weights_path.endswith(".index.json")
        # 1. check weights_path and weight file

        if not is_sharded:
            weights_path = weights_path
            weights_path = file_utils.standardize_path(weights_path)
            file_utils.check_file_safety(weights_path)

        else:
            index_filename = weights_path
            with open(index_filename) as f:
                index = json.loads(f.read())
            if "weight_map" in index:
                index = index["weight_map"]
            weights_path = sorted(list(set(index.values())))
            weights_path = [os.path.join(model_path, f) for f in weights_path]
            for i, weight_file in enumerate(weights_path.copy()):
                weight_file = file_utils.standardize_path(weight_file)
                file_utils.check_file_safety(weight_file)
                weights_path[i] = weight_file
        # 4. load model weights
        model = cls._load_model(model, weights_path, is_sharded)
        # 5. model to dtype
        if dtype is not None:
            model.to(dtype)
        return model

    @classmethod
    def _load_model(cls, model, weights_path, is_sharded):
        if not is_sharded:
            state_dict = load_state_dict(weights_path)
            model.load_weights(state_dict)
        else:
            need_key = set(model.state_dict().keys())
            state_dict = {}
            cache = {}
            for weight_file in weights_path:
                state_dict = load_state_dict(weight_file)
                state_dict.update(cache)
                loadkey_cache = model.load_weights(state_dict)
                if loadkey_cache :
                    if isinstance(loadkey_cache, tuple):
                        loaded_keys, cache = loadkey_cache
                    else:
                        loaded_keys = loadkey_cache
                need_key = need_key.symmetric_difference(set(loaded_keys))

            if len(need_key) > 0:
                raise ModelInitError(f"The weight miss key: {need_key}")
        return model

    def load_weights(self, state_dict, shard=False):
        with torch.no_grad():
            if not shard:
                self.load_state_dict(state_dict)
                return {}
            else:
                self.load_state_dict(state_dict, strict=False)
                return state_dict.keys()
