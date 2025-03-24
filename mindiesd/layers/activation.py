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

import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from ..utils import ParametersInvalid


class GEGLU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, hidden_states):

        return torch_npu.npu_geglu(hidden_states, dim=-1, approximate=1)[0]


class GELU(nn.Module):
    def __init__(self, approximate="none"):
        super().__init__()
        self.approximate = approximate
    
    def forward(self, hidden_states):
        if self.approximate == "none" or self.approximate == "tanh":
            return F.gelu(hidden_states, approximate=self.approximate)
        elif self.approximate == "fast":
            return torch_npu.npu_fast_gelu(hidden_states)
        else:
            raise ParametersInvalid(f"The approximate only support 'none', 'tanh' and 'fast', "
                                    f"but got {self.approximate}")

ACTIVATION_FUNCTIONS = {
    "swish": nn.SiLU(),
    "silu": nn.SiLU(),
    "mish": nn.Mish(),
    "gelu": GELU(),
    "relu": nn.ReLU(),
    "gelu-tanh": GELU(approximate="tanh"),
    "gelu-fast": GELU(approximate="fast")
}


def approx_gelu():
    return nn.GELU(approximate="tanh")


def get_activation_layer(act_type: str) -> nn.Module:
    """
    Get activation function act_type.

    Args:
        act_type (str): Name of activation function.
            Support 'swish', 'silu', 'mish', 'gelu', 'relu', 'gelu-tanh', 'gelu-fast'.

    Returns:
        nn.Module: Activation function.
    """

    act_type = act_type.lower()
    if act_type in ACTIVATION_FUNCTIONS:
        return ACTIVATION_FUNCTIONS[act_type]
    else:
        raise ParametersInvalid(f"Unsupported activation function: {act_type}")