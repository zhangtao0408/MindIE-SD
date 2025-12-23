#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import torch
from ..passes.register_pattern_to_pass import PatternBase

if hasattr(torch.npu, "is_available"):
    npu_available = torch.npu.is_available()
if npu_available:
    import torch_npu
    import mindiesd


class RMSNormPatternFunctional(PatternBase):
    @staticmethod
    def inputs():
        hidden_states = torch.empty(2, 2, 2, 2, dtype=torch.bfloat16, device="meta")
        weight = torch.empty(2, dtype=torch.bfloat16, device="meta")
        return [hidden_states, weight]

    @staticmethod
    def pattern(hidden_states, weight):
        def func(hidden_states, weight):
            input_dtype = hidden_states.dtype
            hidden_states = torch.ops.npu._npu_dtype_cast.default(hidden_states, torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + 1e-6)
            hidden_states = hidden_states * weight

            return torch.ops.aten._to_copy.default(hidden_states, dtype = input_dtype, layout = torch.strided, device = 'meta')
            
        return func(hidden_states, weight)

    @staticmethod
    def replacement(hidden_states, weight):
        def func(hidden_states, weight):
            return torch_npu.npu_rms_norm(hidden_states, weight, epsilon=1e-6)[0]
        return func(hidden_states, weight)

class RMSNormPatternManual(RMSNormPatternFunctional):
    @staticmethod
    def pattern(hidden_states, weight):
        def func(hidden_states, weight):
            input_dtype = hidden_states.dtype
            hidden_states = torch.ops.npu._npu_dtype_cast.default(hidden_states, torch.float32)
            variance = hidden_states.pow(2).mean(-1, keepdim=True)
            hidden_states = hidden_states * torch.rsqrt(variance + 1e-6)
            hidden_states = hidden_states * weight

            return torch.ops.npu._npu_dtype_cast.default(hidden_states, dtype = input_dtype)
            
        return func(hidden_states, weight)

RMSNormPatternList = [RMSNormPatternFunctional, RMSNormPatternManual]