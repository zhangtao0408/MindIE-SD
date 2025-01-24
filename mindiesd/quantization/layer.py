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

import torch
import torch.nn as nn
import torch_atb
import torch_npu


class QuantAdaLayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, dtype=torch.float16, fuse_algo=None):
        super(QuantAdaLayerNorm, self).__init__()
        self.input_scale = nn.Parameter(torch.empty(1, dtype=dtype), requires_grad=False)
        self.input_offset = nn.Parameter(torch.empty(1, dtype=torch.int8), requires_grad=False)
        self.hidden_size = hidden_size
        self.eps = eps
        layernorm_param = torch_atb.LayerNormParam()
        layernorm_param.layer_type = torch_atb.LayerNormParam.LayerNormType.LAYER_NORM_NORM
        norm_param = torch_atb.LayerNormParam.NormParam()
        norm_param.quant_type = torch_atb.QuantType.QUANT_INT8
        norm_param.epsilon = self.eps
        layernorm_param.norm_param = norm_param
        self.norm = torch_atb.Operation(layernorm_param)

    def forward(self, x, shift, scale):
        return self.norm.forward([x, shift[0], scale, self.input_scale, self.input_offset])[0]


class QuantLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, dtype=torch.float16, device=None, fuse_algo=None,
                 is_dynamic=False):
        super(QuantLinear, self).__init__()
        # 根据入参作为可选属性
        self.weight_scale = None
        self.input_offset = None
        self.input_scale = None
        self.linear = None
        self.deq_scale = None
        self.quant_bias = None
        self.quant = None

        self.fuse_algo = fuse_algo
        self.is_dynamic = is_dynamic
        self.dtype = dtype
        self.input_feature = in_features
        self.output_feature = out_features

        if not self.is_dynamic:
            self.init_static_quant_param()
        else:
            self.init_dynamic_quant_param()

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)

    def forward(self, x):
        # dynamic场景算子虽然也支持3维，但性能会劣化，这里展平做运算
        if x.ndim > 3 or (x.ndim == 3 and self.is_dynamic):
            return self.flatten_linear(x)
        output = self.quant_matmul(x)
        return output

    def flatten_linear(self, x):
        flattend_dim = 1
        for i in range(x.ndim - 1):
            flattend_dim = flattend_dim * x.shape[i]
        x_reshpe = x.reshape(flattend_dim, -1)
        output = self.quant_matmul(x_reshpe)
        new_size = list(x.shape)[:-1]
        new_size.append(output.shape[1])
        return output.view(*new_size)

    def quant_matmul(self, x, scale=None):
        if not self.is_dynamic:
            if not self.fuse_algo:
                if hasattr(self, 'mul_scale'):
                    x_int8 = \
                    self.quant.forward([x * self.mul_scale, self.input_scale, self.input_offset.to(torch.int8)])[0]
                else:
                    x_int8 = self.quant.forward([x, self.input_scale, self.input_offset.to(torch.int8)])[0]
            else:
                x_int8 = x
            output = self.linear.forward([x_int8, self.weight, self.quant_bias, self.deq_scale])[0]
        else:
            if not self.fuse_algo:
                x_int8, input_scale = self.quant.forward([x])

            else:
                x_int8 = x
            output = torch_npu.npu_quant_matmul(x_int8, self.weight, self.weight_scale,
                                                pertoken_scale=input_scale, output_dtype=self.dtype)
        return output

    def init_static_quant_param(self):
        if not self.fuse_algo:
            self.init_static_no_fuse_param()

        self.quant_bias = nn.Parameter(torch.empty(self.output_feature, dtype=torch.int32), requires_grad=False)
        deq_scale_type = torch.int64 if self.dtype == torch.float16 else torch.float32
        self.deq_scale = nn.Parameter(torch.empty(self.output_feature, dtype=deq_scale_type), requires_grad=False)

        linear_param = torch_atb.LinearParam()
        linear_param.has_bias = True
        linear_param.out_data_type = torch_atb.ACL_FLOAT16 if self.dtype == torch.float16 else torch_atb.ACL_BF16
        linear_param.transpose_a = False
        linear_param.transpose_b = True
        self.linear = torch_atb.Operation(linear_param)
        self.weight = nn.Parameter(torch.empty((self.output_feature, self.input_feature), dtype=torch.int8),
            requires_grad=False)

    def init_dynamic_quant_param(self):
        if not self.fuse_algo:
            self.init_dynamic_no_fuse_param()
        self.weight_scale = nn.Parameter(torch.empty(self.output_feature, dtype=torch.float), requires_grad=False)
        self.weight = nn.Parameter(torch.empty((self.input_feature, self.output_feature), dtype=torch.int8),
                                   requires_grad=False)

    def init_static_no_fuse_param(self):
        self.input_scale = nn.Parameter(torch.empty(1, dtype=self.dtype), requires_grad=False)
        self.input_offset = nn.Parameter(torch.empty(1, dtype=self.dtype), requires_grad=False)

        elewise_param = torch_atb.ElewiseParam()
        elewise_param.elewise_type = torch_atb.ElewiseParam.ElewiseType.ELEWISE_QUANT_PER_CHANNEL
        elewise_param.out_tensor_type = torch_atb.ACL_INT8
        self.quant = torch_atb.Operation(elewise_param)

    def init_dynamic_no_fuse_param(self):
        elewise_param = torch_atb.ElewiseParam()
        elewise_param.elewise_type = torch_atb.ElewiseParam.ElewiseType.ELEWISE_DYNAMIC_QUANT;
        elewise_param.out_tensor_type = torch_atb.ACL_INT8
        self.quant = torch_atb.Operation(elewise_param)