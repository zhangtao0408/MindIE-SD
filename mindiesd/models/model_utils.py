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


def weight_switch(weights, prefix_key, new_weight, old_weight):
    if prefix_key + old_weight in weights:
        weights[prefix_key + new_weight] = weights.pop(prefix_key + old_weight)


def get_attn_weight(weights, prefix_key, cross_attention, fuse=True):
    cache_weights = {}
    # If self attention, fuse the qkv, crcoss attention fuse the kv
    qkv = ["q", "k", "v"] if not cross_attention else ["k", "v"]
    for wb in ["weight", "bias"]:
        if fuse:
            weight_name = [prefix_key + f'to_{i}.' + wb for i in qkv]
            conds = [w in weights for w in weight_name]
            # If weights do not contain all the q,k,v, put them in the cache_weights
            # And the cache_weights will be added in the next shard weights
            if not all(conds) and any(conds):
                for w in weight_name:
                    if w in weights:
                        cache_weights[w] = weights.pop(w)
            # weights contain all the q k v weight
            if all(conds):
                qkv_weight = []
                for w in weight_name:
                    qkv_weight.append(weights.pop(w))
                mid_key = "".join(qkv) + "_" if cross_attention else ""
                if wb == "weight":
                    weights[prefix_key + "qkv_proj." + mid_key + wb] = torch.cat(
                        qkv_weight, dim=0).transpose(-1, 0).contiguous()
                else:
                    weights[prefix_key + "qkv_proj." + mid_key + wb] = torch.cat(qkv_weight, dim=0)

        else:
            for q in qkv:
                weight_switch(weights, prefix_key, q + '_proj.' + wb, f'to_{q}.' + wb)
        if cross_attention:
            weight_switch(weights, prefix_key, 'qkv_proj.q_' + wb, 'to_q.' + wb)
        # switch out linear
        weight_switch(weights, prefix_key, 'out_proj.' + wb, 'to_out.0.' + wb)
    return cache_weights