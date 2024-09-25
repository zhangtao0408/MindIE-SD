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
import types
from collections import OrderedDict
import logging
import torch
import torch.nn as nn
from ..layers import Attention

logger = logging.getLogger(__name__) # init python log


class CompileRegistry:
    def __init__(self):
        self._registry = OrderedDict()

    def register(self, name, obj):
        self._registry[name] = obj
    
    def get_all(self):
        return self._registry
    
    def get(self, name):
        return self._registry.get(name)


registry = CompileRegistry()

def register(name):
    def decorator(obj):
        registry.register(name, obj)
        return obj
    return decorator


@register('fusion_attention')
def fusion_attention(module: nn.Module, cfg=None):
    for name, module in self.named_modules():
        if isinstance(module, Attention)
            if cfg.get("backend") == 'npu':
                module.forward = types.MethodType(_npu_fusion_attention, module)
            else:
                logger.warning("fusion_attention only support npu backend!")


def _npu_fusion_attention(self, x: torch.Tensor) -> torch.Tensor:
    x_shape0_b, x_shape1_n, x_shape2_c = x.shape
    qkv = self.qkv(x)
    qkv_shape = (x_shape0_b, x_shape1_n, 3, self.num_heads, self.head_dim)

    qkv = qkv.view(qkv_shape).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)

    q, k = self.q_norm(q), self.k_norm(k)
    if self.rope:
        q = self.rotary_emb(q)
        k = self.rotary_emb(k)

    if self.rope:
        x = torch_npu.npu_fusion_attention(
            q, k, v, self.num_heads, input_layout="BNSD",
            pse=None,
            scale=self.scale,
            pre_tockens=MAX_TOKENS,
            next_tockens=MAX_TOKENS,
            keep_prob=1.,
            sync=False,
            inner_precise=0,
        )[0]

        x = x.transpose(1, 2)
    else:
        x = torch_npu.npu_prompt_flash_attention(
            q, k, v, num_heads=self.num_heads,
            input_layout="BNSD",
            scale_value=1.0 / math.sqrt(self.head_dim),
            pre_tokens=MAX_TOKENS,
            next_tokens=MAX_TOKENS,
            sparse_mode=0)
        x = x.transpose(1, 2)
    
    x_output_shape = (x_shape0_b, x_shape1_n, x_shape2_c)
    x = x.reshape(x_output_shape)
    x = self.proj(x)
    return x