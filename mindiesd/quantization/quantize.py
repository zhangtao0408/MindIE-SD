#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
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
# limitations under the License.
from typing import Union

import torch
import torch.nn as nn
from mindiesd.layers.norm import AdaLayerNorm
from mindiesd.quantization.mode import QuantMode

from .layer import QuantLinear, QuantAdaLayerNorm
from .mode import W8A8_SQ_PLUGIN_LIST
from ..config_utils import QuantConfig, LayerQuantConfig
from ..utils import get_init_params


def smooth_quantize_atb_mode(name, layer, cfg, dtype):
    quant_map = {
        AdaLayerNorm: QuantAdaLayerNorm,
        nn.Linear: QuantLinear,
    }

    quant_cls = None
    for cls in quant_map:
        if isinstance(layer, cls):
            quant_cls = quant_map[cls]
            break
    if quant_cls is None:
        return layer, False
    init_params = get_init_params(layer, quant_cls)
    bias = 'bias'
    if bias in init_params and isinstance(init_params[bias], nn.Parameter):
        init_params[bias] = True
    init_params['dtype'] = dtype
    if hasattr(layer, 'fuse_algo'):
        init_params['fuse_algo'] = layer.fuse_algo

    quant_layer = quant_cls(**init_params)
    if name == "context_embedder":
        setattr(quant_layer, 'mul_scale', nn.Parameter(torch.tensor(1.0, dtype=torch.float32), requires_grad=False))
    return quant_layer, True


def smooth_quantize(name, layer, cfg, dtype):
    if cfg.quant_algo in W8A8_SQ_PLUGIN_LIST:
        return smooth_quantize_atb_mode(name, layer, cfg, dtype)
    return layer, False


def quantize(model, cfg: Union[QuantConfig, LayerQuantConfig], dtype=torch.float16):
    if not isinstance(cfg, QuantConfig):
        return model

    modified_layers = []

    for name, layer in model.named_modules():
        if not cfg.layer_quant_mode:
            continue

        if cfg.exclude_layers is not None and f'{name}.weight' in cfg.exclude_layers:
            continue

        if hasattr(layer, 'fuse_algo'):
            layer_quant_cfg = QuantConfig(quant_algo=layer.fuse_algo)
        else:
            layer_quant_cfg = cfg.get_quant_cfg(name)
        if layer_quant_cfg is None:
            continue

        if hasattr(layer, 'fuse_algo'):
            layer_quant_mode = QuantMode.from_quant_algo(layer.fuse_algo)
        elif f'{name}.linear.weight' in cfg.layer_quant_mode.keys():
            layer_quant_mode = cfg.layer_quant_mode[f'{name}.linear.weight']
        elif f'{name}.weight' in cfg.layer_quant_mode.keys():
            layer_quant_mode = cfg.layer_quant_mode[f'{name}.weight']
        elif name in cfg.layer_quant_mode.keys():
            layer_quant_mode = cfg.layer_quant_mode[name]
        else:
            continue

        if layer_quant_mode.has_act_and_weight_quant():
            quant_layer, is_modified = smooth_quantize(name, layer, layer_quant_cfg, dtype)
            if is_modified:
                modified_layers.append((name, quant_layer))
        else:
            continue

    for name, layer in modified_layers:
        submodules = name.split('.')[:-1]
        layer_name = name.split('.')[-1]
        setattr(model.get_submodule('.'.join(submodules)), layer_name, layer)

    setattr(model, 'quant_mode', cfg.quant_mode)

    return model
