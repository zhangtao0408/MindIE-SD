#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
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

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from pathlib import Path
import warnings

import torch
import torch_npu

MAX_TOKEN = 2147483647
current_path = Path(__file__).resolve()
parent_path = os.path.dirname(str(current_path))
parent_path = os.path.dirname(parent_path)
ops_path = os.path.join(parent_path, 'plugin', 'libPTAExtensionOPS.so')
torch.ops.load_library(ops_path)


def batchmatmul_forward(x1, x2, bias=None, offset_w=None, adj_x1=False, adj_x2=False, offset_x=0,
                        enable_hf32=False, version="v3"):
    """
    统一接口封装 batchmatmulv3_mindie_sd、batchmatmulv3duo_mindie_sd 和 batchmatmulv2_mindie_sd。

    参数:
        x1 (Tensor): 输入张量1。
        x2 (Tensor): 输入张量2。
        bias (Tensor, optional): 偏置张量，默认为 None。
        offset_w (Tensor, optional): 权重偏移量，默认为 None。
        adj_x1 (bool, optional): 是否转置 x, 默认为 False。
        adj_x2 (bool, optional): 是否转置 x2, 默认为 False。
        offset_x (int, optional): 输入偏移量，默认为 0。
        enable_hf32 (bool, optional): 是否启用 hf32, 默认为 False(仅 v3 支持）。
        version (str, optional): 使用的版本 ("v2"、"v3" 或 "v3duo")，默认为 "v3"。
    返回:
        Tensor: 计算结果。
    """
    if version == "v3":
        # 调用 batchmatmulv3_mindie_sd
        return torch.ops.mindie.batchmatmulv3_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            offset_w=offset_w,
            adj_x1=adj_x1,
            adj_x2=adj_x2,
            offset_x=offset_x,
            enable_hf32=enable_hf32
        )

    elif version == "v3duo":
        # 检查 v3duo 不支持的参数
        unspoorted_params = adj_x1 or adj_x2 or offset_x != 0 or enable_hf32
        if unspoorted_params:
            warnings.warn(
                "batchmatmulv3duo_mindie_sd only supports the x1, x2, bias, \
                 and offset_w parameters. Other parameters will be ignored.",
                UserWarning
            )

        # 调用 batchmatmulv3duo_mindie_sd
        return torch.ops.mindie.batchmatmulv3duo_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            offset_w=offset_w
        )

    elif version == "v2":
        # 检查 v2 不支持的参数
        if enable_hf32:
            warnings.warn(
                "The enable_hf32 parameter is not supported in batchmatmulv2_mindie_sd and will be ignored.",
                UserWarning
            )

        # 调用 batchmatmulv2_mindie_sd
        return torch.ops.mindie.batchmatmulv2_mindie_sd(
            input_x1=x1,
            input_x2=x2,
            bias=bias,
            offset_w=offset_w,
            adj_x1=adj_x1,
            adj_x2=adj_x2,
            offset_x=offset_x
        )

    else:
        warnings.warn(
            f"Unsupported version: {version}. Defaulting to 'v3'.",
            UserWarning
        )

        # 默认使用 v3 版本
        return torch.ops.mindie.batchmatmulv3_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            offset_w=offset_w,
            adj_x1=adj_x1,
            adj_x2=adj_x2,
            offset_x=offset_x,
            enable_hf32=enable_hf32
        )