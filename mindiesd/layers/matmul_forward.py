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


def matmul_forward(x1, x2, bias=None, transpose_x1=False, transpose_x2=False, offset_x=0, enable_hf32=False,
                   offset_w=None, version="v3", ):
    """
    统一接口封装 matmulv3_mindie_sd、matmulv3duo_mindie_sd 和 matmulv2_mindie_sd。

    参数:
        x1 (Tensor): 输入张量1。
        x2 (Tensor): 输入张量2。
        bias (Tensor, optional): 偏置张量，默认为 None。
        transpose_x1 (bool, optional): 是否转置 x1, 默认为 False。
        transpose_x2 (bool, optional): 是否转置 x2, 默认为 False。
        offset_x (int, optional): 输入偏移量，默认为 0。
        enable_hf32 (bool, optional): 是否启用 hf32, 默认为 False(仅 v3 支持）。
        offset_w (Tensor, optional): 权重偏移量，默认为 None(仅 v2 支持）。
        version (str, optional): 使用的版本 ("v2"、"v3" 或 "v3duo")，默认为 "v3"。

    返回:
        Tensor: 计算结果。
    """
    if version == "v3":
        # 检查 v3 不支持的参数
        if offset_w is not None:
            raise ValueError("The offset_w parameter is not supported in matmulv3_mindie_sd. Please use version='v2'.")

        # 调用 matmulv3_mindie_sd
        return torch.ops.mindie.matmulv3_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            offset_x=offset_x,
            enable_hf32=enable_hf32
        )

    elif version == "v3duo":
        # 检查 v3duo 不支持的参数
        unspoorted_params = transpose_x1 or transpose_x2 or offset_x != 0 or enable_hf32 or offset_w is not None
        if unspoorted_params:
            raise ValueError("matmulv3duo_mindie_sd only supports the x1, x2, and bias parameters.")

        # 调用 matmulv3duo_mindie_sd
        return torch.ops.mindie.matmulv3duo_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias
        )

    elif version == "v2":
        # 调用 matmulv2_mindie_sd
        return torch.ops.mindie.matmulv2_mindie_sd(
            input_x1=x1,
            input_x2=x2,
            bias=bias,
            offset_w=offset_w,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            offset_x=offset_x
        )

    else:
        warnings.warn(
            f"Unsupported version: {version}. Please use 'v2', 'v3', or 'v3duo'.",
            UserWarning
        )

        return torch.ops.mindie.matmulv3_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            offset_x=offset_x,
            enable_hf32=enable_hf32
        )