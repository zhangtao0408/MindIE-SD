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


class QKVLinear(nn.Module):
    def __init__(self, attention_dim, hidden_size, qkv_bias=True, cross_attention_dim=None, cross_hidden_size=None,
                 device=None, dtype=None):
        super(QKVLinear, self).__init__()
        self.attention_dim = attention_dim
        self.hidden_size = hidden_size

        self.cross_attention_dim = cross_attention_dim
        self.cross_hidden_size = self.hidden_size if cross_hidden_size is None else cross_hidden_size
        self.qkv_bias = qkv_bias

        factory_kwargs = {"device": device, "dtype": dtype}

        if cross_attention_dim is None:
            self.weight = nn.Parameter(torch.empty([self.attention_dim, 3 * self.hidden_size], **factory_kwargs))
            if self.qkv_bias:
                self.bias = nn.Parameter(torch.empty([3 * self.hidden_size], **factory_kwargs))
        else:
            self.q_weight = nn.Parameter(torch.empty([self.attention_dim, self.hidden_size], **factory_kwargs))
            self.kv_weight = nn.Parameter(
                torch.empty([self.cross_attention_dim, 2 * self.cross_hidden_size], **factory_kwargs))

            if self.qkv_bias:
                self.q_bias = nn.Parameter(torch.empty([self.hidden_size], **factory_kwargs))
                self.kv_bias = nn.Parameter(torch.empty([2 * self.cross_hidden_size], **factory_kwargs))

    def forward(self, hidden_states, encoder_hidden_states=None):

        if self.cross_attention_dim is None:
            if not self.qkv_bias:
                qkv = torch.matmul(hidden_states, self.weight)
            else:
                qkv = torch.addmm(
                    self.bias,
                    hidden_states.view(hidden_states.size(0) * hidden_states.size(1), hidden_states.size(2)),
                    self.weight,
                    beta=1,
                    alpha=1
                )

            batch, seqlen, _ = hidden_states.shape
            qkv_shape = (batch, seqlen, 3, -1)
            qkv = qkv.view(qkv_shape)
            q, k, v = qkv.unbind(2)

        else:
            if not self.qkv_bias:
                q = torch.matmul(hidden_states, self.q_weight)
                kv = torch.matmul(encoder_hidden_states, self.kv_weight)
            else:
                q = torch.addmm(
                    self.q_bias,
                    hidden_states.view(hidden_states.size(0) * hidden_states.size(1), hidden_states.size(2)),
                    self.q_weight,
                    beta=1,
                    alpha=1
                )
                kv = torch.addmm(
                    self.kv_bias,
                    encoder_hidden_states.view(
                        encoder_hidden_states.size(0) * encoder_hidden_states.size(1),
                        encoder_hidden_states.size(2)),
                    self.kv_weight,
                    beta=1,
                    alpha=1
                )

            batch, q_seqlen, _ = hidden_states.shape
            q = q.view(batch, q_seqlen, -1)

            batch, kv_seqlen, _ = encoder_hidden_states.shape
            kv_shape = (batch, kv_seqlen, 2, -1)

            kv = kv.view(kv_shape)
            k, v = kv.unbind(2)

        return q, k, v
