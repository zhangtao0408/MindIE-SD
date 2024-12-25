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
from dataclasses import dataclass, field
from enum import IntFlag, auto
from typing import Optional

from strenum import StrEnum


class QuantAlgo(StrEnum):
    W8A8 = auto()
    W8A16 = auto()
    W4A16 = auto()
    W4A16_AWQ = auto()
    W4A8_AWQ = auto()
    W8A16_GPTQ = auto()
    W4A16_GPTQ = auto()
    W8A8_SQ_PER_CHANNEL = auto()
    W8A8_SQ_PER_TENSOR = auto()
    W8A8_SQ_PER_CHANNEL_PER_TOKEN = auto()
    W8A8_SQ_PER_CHANNEL_PER_TENSOR = auto()
    W8A8_SQ_PER_TENSOR_PER_TOKEN = auto()
    FP8 = auto()
    FP8_PER_CHANNEL_PER_TOKEN = auto()
    INT8 = auto()
    MINXED_PERCISION = auto()
    NO_QUANT = auto()


W8A8_SQ_PLUGIN_LIST = [
    QuantAlgo.W8A8,
    QuantAlgo.W8A8_SQ_PER_CHANNEL,
    QuantAlgo.W8A8_SQ_PER_TENSOR,
    QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN,
    QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TENSOR,
    QuantAlgo.W8A8_SQ_PER_TENSOR_PER_TOKEN
]


@dataclass
class QuantModeDescriptor:
    quantize_weights: bool = field(default=False)
    quantize_activations: bool = field(default=False)
    per_token: bool = field(default=False)
    per_channel: bool = field(default=False)
    per_group: bool = field(default=False)
    use_int4_weights: bool = field(default=False)
    use_int8_kv_cache: bool = field(default=False)
    use_fp8_kv_cache: bool = field(default=False)
    use_fp8_qdq: bool = field(default=False)
    use_fp8_rowwise: bool = field(default=False)


class QuantMode(IntFlag):
    INT4_WEIGHTS = auto()

    INT8_WEIGHTS = auto()

    ACTIVATION = auto()

    PER_CHANNEL = auto()

    PER_TENSOR = auto()

    PER_TOKEN = auto()

    PER_GROUP = auto()

    INT8_KV_CACHE = auto()

    FP8_KV_CACHE = auto()

    FP8_QDQ = auto()

    FP8_ROWWISE = auto()

    # 注意：这里是last auto， 后面不要添加auto
    COUNT = auto()

    WEIGHTS_AND_ACTIVATION = INT4_WEIGHTS | INT8_WEIGHTS | ACTIVATION

    # mask作用
    VALID_FLAG = COUNT - 1

    def __deepcopy__(self, memodict=None):
        return self

    @staticmethod
    def from_descriptor(desc: QuantModeDescriptor):

        def raise_error(info: str):
            raise ValueError(f"Invalid quantization mode descriptor {desc}, err info:{info}")

        if desc.quantize_activations and not desc.quantize_weights:
            raise_error("When quantize activations, must quantize weight")

        if (desc.per_token or desc.per_channel) and not (desc.quantize_activations and desc.quantize_activations):
            raise_error("When set per_token or per_channel, must quantize activations and weight")

        mode = QuantMode(0)

        if desc.quantize_weights and desc.use_int4_weights:
            mode |= QuantMode.INT4_WEIGHTS
        elif desc.quantize_weights:
            mode |= QuantMode.INT8_WEIGHTS

        if desc.quantize_activations:
            mode |= QuantMode.ACTIVATION

        if desc.per_channel:
            mode |= QuantMode.PER_CHANNEL
        if desc.per_token:
            mode |= QuantMode.PER_TOKEN
        if desc.per_group:
            mode |= QuantMode.PER_GROUP

        if desc.use_int8_kv_cache:
            mode |= QuantMode.INT8_KV_CACHE

        if desc.use_fp8_kv_cache:
            mode |= QuantMode.FP8_KV_CACHE
        if desc.use_fp8_qdq:
            mode |= QuantMode.FP8_QDQ
        if desc.use_fp8_rowwise:
            mode |= QuantMode.FP8_ROWWISE | QuantMode.PER_TOKEN | QuantMode.PER_CHANNEL
        return mode

    @staticmethod
    def use_smooth_quant(per_token=False, per_channel=False):
        desc = QuantModeDescriptor()
        desc.per_token = per_token
        desc.per_channel = per_channel
        desc.quantize_weights = True
        desc.quantize_activations = True
        return QuantMode.from_descriptor(desc)

    @staticmethod
    def use_weight_only(use_int4_weights=False, per_group=False):
        desc = QuantModeDescriptor()
        desc.use_int4_weights = use_int4_weights
        desc.per_group = per_group
        desc.quantize_weights = True
        desc.quantize_activations = False
        desc.per_token = False
        desc.per_channel = False
        return QuantMode.from_descriptor(desc)

    @staticmethod
    def from_quant_algo(quant_algo: Optional[QuantAlgo] = None):
        if quant_algo == QuantAlgo.W8A16:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=False)
        elif quant_algo == QuantAlgo.W4A16:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True)
        elif quant_algo == QuantAlgo.W4A16_AWQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True, per_group=True)
        elif quant_algo == QuantAlgo.W4A8_AWQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True, per_group=True)
        elif quant_algo == QuantAlgo.W4A16_GPTQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=True, per_group=True)
        elif quant_algo == QuantAlgo.W8A16_GPTQ:
            quant_mode = QuantMode.use_weight_only(use_int4_weights=False, per_group=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL:
            quant_mode = QuantMode.use_smooth_quant(per_token=False, per_channel=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_TENSOR:
            quant_mode = QuantMode.use_smooth_quant(per_token=False, per_channel=False)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TENSOR:
            quant_mode = QuantMode.use_smooth_quant(per_token=False, per_channel=True)
        elif quant_algo == QuantAlgo.W8A8:
            quant_mode = QuantMode.use_smooth_quant(per_token=False, per_channel=False)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN:
            quant_mode = QuantMode.use_smooth_quant(per_token=True, per_channel=True)
        elif quant_algo == QuantAlgo.W8A8_SQ_PER_TENSOR_PER_TOKEN:
            quant_mode = QuantMode.use_smooth_quant(per_token=True, per_channel=False)
        elif quant_algo == QuantAlgo.FP8:
            desc = QuantModeDescriptor()
            desc.use_fp8_qdq = True
            quant_mode = QuantMode.from_descriptor(desc)
        elif quant_algo == QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN:
            desc = QuantModeDescriptor()
            desc.use_fp8_rowwise = True
            quant_mode = QuantMode.from_descriptor(desc)
        else:
            quant_mode = QuantMode(0)
        return quant_mode

    def is_int8_weight_only(self):
        return self._all(self.INT8_WEIGHTS, self.WEIGHTS_AND_ACTIVATION)

    def is_int4_weight_only(self):
        return self._all(self.INT4_WEIGHTS, self.WEIGHTS_AND_ACTIVATION)

    def is_weights_only(self):
        return self.is_int8_weight_only() or self.is_int4_weight_only()

    def is_int8_weight_only_per_group(self):
        return self.is_int8_weight_only() and self._any(self.PER_GROUP)

    def is_int4_weight_only_per_group(self):
        return self.is_int4_weight_only() and self._any(self.PER_GROUP)

    def has_act_or_weight_quant(self):
        return self._any(self.INT4_WEIGHTS | self.INT8_WEIGHTS | self.ACTIVATION)

    def has_act_and_weight_quant(self):
        return self._all(self.INT8_WEIGHTS | self.ACTIVATION, self.WEIGHTS_AND_ACTIVATION)

    def has_per_token_dynamic_scaling(self):
        return self._any(self.PER_TOKEN)

    def has_fp8_rowwise(self):
        return self._any(self.FP8_ROWWISE)

    def has_act_static_scaling(self):
        return not self.has_per_token_dynamic_scaling() and not self.has_fp8_rowwise()

    def has_per_channel_scaling(self):
        return self._any(self.PER_CHANNEL)

    def has_per_group_scaling(self):
        return self._any(self.PER_GROUP)

    def has_int8_kv_cache(self):
        return self._any(self.INT8_KV_CACHE)

    def has_fp8_kv_cache(self):
        return self._any(self.FP8_KV_CACHE)

    def has_kv_cache_quant(self):
        return self._any(self.INT8_KV_CACHE | self.FP8_KV_CACHE)

    def has_fp8_qdq(self):
        return self._any(self.FP8_QDQ)

    def has_fp8_rowwise(self):
        return self._any(self.FP8_ROWWISE)

    def has_weight_quant(self):
        return self._any(self.INT4_WEIGHTS | self.INT8_WEIGHTS)

    def set_int_kv_cache(self):
        return self | self.INT8_KV_CACHE

    def set_fp8_kv_cache(self):
        return self | self.FP8_KV_CACHE

    def set_fp8_qdq(self):
        return self | self.FP8_QDQ

    def set_fp8_rowwise(self):
        return self | self.FP8_ROWWISE | self.PER_TOKEN | self.PER_CHANNEL

    def to_dict(self):
        return {
            "use_smooth_quant": self.has_act_and_weight_quant(),
            "per_channel": self.has_per_channel_scaling(),
            "per_token": self.has_per_token_dynamic_scaling(),
            "per_group": self.has_per_group_scaling(),
            "use_fp8_qdq": self.has_fp8_qdq(),
            "use_fp8_rowwise": self.has_fp8_rowwise(),
            "use_int8_kv_cache": self.has_int8_kv_cache(),
            "use_fp8_kv_cache": self.has_fp8_kv_cache(),
            "use_weight_only": self.is_weights_only(),
            "weight_only"
            "_precision": 'int8' if self.is_int8_weight_only() else 'int4',
        }

    def _all(self, bits, mask=VALID_FLAG):
        return (self & mask) == bits

    def _any(self, bits):
        return (self & bits) != 0
