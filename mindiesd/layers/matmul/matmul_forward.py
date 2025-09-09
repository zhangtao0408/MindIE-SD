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

import torch
from ...utils.get_platform import get_npu_device, NPUDevice
from ...utils.exception import ParametersInvalid
from ...utils import logger, file_utils

MATMUL_V2 = "matmulv2"
MATMUL_V3 = "matmulv3"

current_path = Path(__file__).resolve()
if len(current_path.parents) < 3:
    raise ParametersInvalid("The parents level is insufficient.")
ops_path = current_path.parents[2] / "plugin"
ops_path = file_utils.standardize_path(str(ops_path))
file_utils.check_dir_safety(ops_path, permission_mode=file_utils.MODELDATA_DIR_PERMISSION)
ops_path = os.path.join(ops_path, "libPTAExtensionOPS.so")
torch.ops.load_library(ops_path)


def matmul_forward(x1, x2, bias=None, transpose_x1=False, transpose_x2=False, offset_x=0, offset_w=None,
                   enable_hf32=False, op_type=MATMUL_V2):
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
        op_type (str, optional): 使用的版本 ("matmulv2"、"matmulv3")，默认为 "matmulv2"。

    返回:
        Tensor: 计算结果。
    """
    if op_type not in [MATMUL_V2, MATMUL_V3]:
        logger.warning(f"Unsupported op_type: {op_type}. Please use 'matmulv2', 'matmulv3'. Defaulting to 'matmulv2'.")
        op_type = MATMUL_V2

    if op_type == MATMUL_V3:
        return _matmulv3_forward(x1, x2, bias, transpose_x1, transpose_x2, offset_x, offset_w, enable_hf32)
    else:
        return _matmulv2_forward(x1, x2, bias, transpose_x1, transpose_x2, offset_x, offset_w, enable_hf32)


def _matmulv2_forward(x1, x2, bias=None, transpose_x1=False, transpose_x2=False,
                      offset_x=0, offset_w=None, enable_hf32=False):
    return torch.ops.mindie.matmulv2_mindie_sd(
        input_x1=x1,
        input_x2=x2,
        bias=bias,
        offset_w=offset_w,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        offset_x=offset_x
    )


def _matmulv3_forward(x1, x2, bias=None, transpose_x1=False, transpose_x2=False,
                      offset_x=0, offset_w=None, enable_hf32=False):
    npu_device = get_npu_device()
    if npu_device == NPUDevice.A2:
        if offset_w is not None:
            raise ValueError("The offset_w parameter is not supported in matmulv3_mindie_sd. Please use op_type='v2'.")

        # use matmulv3_mindie_sd
        return torch.ops.mindie.matmulv3_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            offset_x=offset_x,
            enable_hf32=enable_hf32
        )

    elif npu_device == NPUDevice.Duo:
        unspoorted_params = transpose_x1 or transpose_x2 or offset_x != 0 or enable_hf32 or offset_w is not None
        if unspoorted_params:
            raise ValueError("matmulv3duo_mindie_sd only supports the x1, x2, and bias parameters.")

        # use matmulv3duo_mindie_sd
        return torch.ops.mindie.matmulv3duo_mindie_sd(
            x1=x1,
            x2=x2,
            bias=bias
        )
    else:
        raise ParametersInvalid("Platform invalid. Please check env.")