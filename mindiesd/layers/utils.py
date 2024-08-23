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

import torch

def rearrange(x: torch.Tensor, type, T, S):
    return {
        'B (T S) C -> (B S) T C': rearrange_b_ts_c_2_bs_t_c,
        '(B S) T C -> B (T S) C': rearrange_bs_t_c_2_b_ts_c,
        'B (T S) C -> (B T) S C': rearrange_b_ts_c_2_bt_s_c,
        '(B T) S C -> B (T S) C': rearrange_bt_s_c_2_b_ts_c,
        'B (T S) C -> B T S C': rearrange_b_ts_c_2_b_t_s_c,
        'B T S C -> B (T S) C': rearrange_b_t_s_c_2_b_ts_c,
    }[type](x, T, S)


def rearrange_b_ts_c_2_bs_t_c(x, T, S):
    shape = x.shape
    x = x.view(shape[0], T, S, shape[-1])
    x = x.transpose(1, 2)
    return x.view(shape[0] * S, T, shape[-1])


def rearrange_bs_t_c_2_b_ts_c(x, T, S):
    shape = x.shape
    x = x.view(-1, S, T, shape[-1])
    x = x.transpose(1, 2)
    return x.view(-1, T * S, shape[-1])


def rearrange_b_ts_c_2_bt_s_c(x, T, S):
    shape = x.shape
    return x.view(-1, S, shape[-1])


def rearrange_bt_s_c_2_b_ts_c(x, T, S):
    shape = x.shape
    return x.view(-1, T * S, shape[-1])


def rearrange_b_ts_c_2_b_t_s_c(x, T, S):
    shape = x.shape
    return x.view(shape[0], T, S, shape[-1])


def rearrange_b_t_s_c_2_b_ts_c(x, T, S):
    shape = x.shape
    return x.view(shape[0], T * S, shape[-1])


def t2i_modulate(x, shift, scale):
    return x * (1 + scale) + shift