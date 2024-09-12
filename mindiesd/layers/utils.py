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

import importlib
import torch
import torch.nn as nn


def rearrange(x: torch.Tensor, datatype, t, s):
    rearrange_function = {
        'B (T S) C -> (B S) T C': rearrange_b_ts_c_2_bs_t_c,
        '(B S) T C -> B (T S) C': rearrange_bs_t_c_2_b_ts_c,
        'B (T S) C -> (B T) S C': rearrange_b_ts_c_2_bt_s_c,
        '(B T) S C -> B (T S) C': rearrange_bt_s_c_2_b_ts_c,
        'B (T S) C -> B T S C': rearrange_b_ts_c_2_b_t_s_c,
        'B T S C -> B (T S) C': rearrange_b_t_s_c_2_b_ts_c,
    }
    rearrange_func = rearrange_function.get(datatype, None)
    if rearrange_func is None:
        raise ValueError(f"Unsupported rearrange type: {datatype}")
    return rearrange_func(x, t, s)


def rearrange_b_ts_c_2_bs_t_c(x, t, s):
    # 2, 32400, 1152]
    shape = x.shape
    x = x.view(shape[0], t, s, shape[-1])
    x = x.transpose(1, 2)
    return x.reshape(shape[0] * s, t, shape[-1])


def rearrange_bs_t_c_2_b_ts_c(x, t, s):
    shape = x.shape
    x = x.view(-1, s, t, shape[-1])
    x = x.transpose(1, 2)
    return x.reshape(-1, t * s, shape[-1])


def rearrange_b_ts_c_2_bt_s_c(x, t, s):
    shape = x.shape
    return x.reshape(-1, s, shape[-1])


def rearrange_bt_s_c_2_b_ts_c(x, t, s):
    shape = x.shape
    return x.reshape(-1, t * s, shape[-1])


def rearrange_b_ts_c_2_b_t_s_c(x, t, s):
    shape = x.shape
    return x.reshape(shape[0], t, s, shape[-1])


def rearrange_b_t_s_c_2_b_ts_c(x, t, s):
    shape = x.shape
    return x.reshape(shape[0], t * s, shape[-1])


def rearrange_flatten_t(x):
    x_shape = x.shape
    x = x.transpose(1, 2)
    return x.view((x_shape[0] * x_shape[2]), x_shape[1], x_shape[3], x_shape[4])


def rearrange_unflatten_t(x, b):
    x_shape = x.shape
    x = x.view(b, x_shape[0] // b, x_shape[1], x_shape[2], x_shape[3])
    return x.transpose(1, 2)