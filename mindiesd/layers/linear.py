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
import torch.nn as nn
from torch import Tensor
from .matmul import matmul_forward, batchmatmul_forward
from ..utils.exception import ParametersInvalid


class Linear(nn.Module):

    def __init__(
            self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None,
            op_type="matmulv2") -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        self.op_type = op_type

    def forward(self, input: Tensor) -> Tensor:
        if input.dim() < 2:
            raise ParametersInvalid("The input dimension should be greater than 1.")
        flattened_input, transpose_x2, original_shape = self._process_input(input)

        result = self._apply_matmul(flattened_input, self.weight, self.bias, self.op_type, transpose_x2)

        # If the input was originally not a 2D tensor, restore its original shape
        if original_shape is not None:
            result = result.view(*original_shape, -1)
        return result

    def _process_input(self, input_tensor: torch.Tensor):
        """
        Process the input tensor:
        - If it is a 3D tensor and "batch" is not in op_type, flatten it to 2D.
        - Return the flattened tensor and the original shape information.
        """
        input_shape = input_tensor.shape
        weight_shape = self.weight.shape

        input_last_dim = input_shape[-1]
        weight_last_dim = weight_shape[-1]
        transpose_x2 = (input_last_dim == weight_last_dim)

        if (input_tensor.ndim != 2) and ("batch" not in self.op_type):
            flattened_input = input_tensor.view(-1, input_last_dim)
            return flattened_input, transpose_x2, input_shape[:-1]
        else:
            return input_tensor, transpose_x2, None

    def _apply_matmul(self, input_tensor: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, op_type: str,
                      transpose_x2: bool):
        """
        Apply matrix multiplication:
        - Depending on `op_type` and `transpose_x2`, call different implementations.
        """
        if "batch" in op_type:
            return batchmatmul_forward(input_tensor, weight, bias, transpose_x2=transpose_x2, op_type=op_type)
        else:
            return matmul_forward(input_tensor, weight, bias, transpose_x2=transpose_x2, op_type=op_type)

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
import torch.distributed as dist
from mindiesd.parallel.distributed.parallel_state import get_tensor_parallel_mesh

class TensorParallelColumnLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, tp_group=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.tp_group = tp_group
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features // tp_group.size(), in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features // tp_group.size(), **factory_kwargs))
        else:
            self.register_parameter("bias", None)
    
    def forward(self, x):
        output = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            output += self.bias
        return output
        
    @classmethod
    def from_native_module(cls, native_module):
        """从普通的nn.Linear创建TensorParallelColumnLinear实例"""
        # 从原生Linear层获取参数
        tp_group = get_tensor_parallel_mesh().device_group
        in_features = native_module.in_features
        out_features = native_module.out_features
        bias = native_module.bias is not None
        device = native_module.weight.device
        dtype = native_module.weight.dtype
        
        # 创建并行层实例
        tp_layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            tp_group=tp_group
        )
        
        # 分割并复制权重
        tp_size = tp_group.size() if tp_group is not None else 1
        rank = dist.get_rank(tp_group) if tp_group is not None else 0
        
        # 按输出特征维度分割权重
        split_weights = torch.split(native_module.weight.data, out_features // tp_size, dim=0)
        tp_layer.weight.data.copy_(split_weights[rank])
        
        # 分割并复制偏置（如果存在）
        if bias:
            split_biases = torch.split(native_module.bias.data, out_features // tp_size, dim=0)
            tp_layer.bias.data.copy_(split_biases[rank])
            
        return tp_layer

class TensorParallelRowLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, tp_group=None):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.tp_group = tp_group
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features // tp_group.size()), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        output = torch.matmul(x, self.weight.t())
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=self.tp_group)
        if self.bias is not None:
            output += self.bias

        return output

    @classmethod
    def from_native_module(cls, native_module):
        """从普通的nn.Linear创建TensorParallelRowLinear实例"""
        # 从原生Linear层获取参数
        tp_group = get_tensor_parallel_mesh().device_group
        in_features = native_module.in_features
        out_features = native_module.out_features
        bias = native_module.bias is not None
        device = native_module.weight.device
        dtype = native_module.weight.dtype
        
        # 创建并行层实例
        tp_layer = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            device=device,
            dtype=dtype,
            tp_group=tp_group
        )
        
        # 分割并复制权重
        tp_size = tp_group.size() if tp_group is not None else 1
        rank = dist.get_rank(tp_group) if tp_group is not None else 0
        
        # 按输入特征维度分割权重（注意需要转置后再分割）
        transposed_weight = native_module.weight.data.t()
        split_weights = torch.split(transposed_weight, in_features // tp_size, dim=0)
        tp_layer.weight.data.copy_(split_weights[rank].t())
        
        # 复制偏置（行并行中偏置不需要分割）
        if bias:
            tp_layer.bias.data.copy_(native_module.bias.data)
            
        return tp_layer

class TensorParallelRMSNorm(nn.Module):
    def __init__(self, hidden_size, tp_group, eps=1e-6):
        """
        RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.tp_group = tp_group
        self.variance_epsilon = eps
        self.weight = nn.Parameter(torch.ones(hidden_size // tp_group.size()))

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        dist.all_reduce(variance, op=dist.ReduceOp.SUM, group=self.tp_group)
        variance /= self.tp_group.size()
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)

        return self.weight * hidden_states.to(input_dtype)
