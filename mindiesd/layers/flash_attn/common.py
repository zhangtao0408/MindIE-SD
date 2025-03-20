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
from dataclasses import dataclass
from enum import Enum
from functools import wraps

import torch

from ...utils.logs.logging import logger


attn_cache = {}


def lru_cache_by_attn_param(maxsize=None):
    def decorator(func):
        
        @wraps(func)
        def wrapper(attn_param, *args, **kwargs):
            cache_key = attn_param.to_hash()
            if cache_key in attn_cache:
                return attn_cache[cache_key]

            result = func(attn_param, *args, **kwargs)
            attn_cache[cache_key] = result

            if maxsize is not None and len(attn_cache) > maxsize:
                oldest_key = next(iter(attn_cache))
                del attn_cache[oldest_key]
            return result

        return wrapper
    return decorator


@dataclass
class AttentionParam:
    batch_size: int
    head_num: int
    head_dim: int
    q_seqlen: int
    kv_seqlen: int
    dtype: torch.dtype

    def to_str(self):
        param_str = f"batch_size:{self.batch_size}, head_num:{self.head_num}, head_dim:{self.head_dim}," \
            f" q_seqlen:{self.q_seqlen}, kv_seqlen:{self.kv_seqlen}, dtyep:{self.dtype}"
        return param_str

    def to_hash(self):
        return hash((self.batch_size, self.head_num, self.head_dim, self.q_seqlen, self.kv_seqlen, str(self.dtype)))