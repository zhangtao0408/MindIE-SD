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
import torch_npu
from .norm import LlamaRMSNorm

class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        norm_layer: nn.Module = LlamaRMSNorm,
        enable_flash_attn: bool = False,
        enable_npu: bool = False,
        padding: int = 0,
        rope=None,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.enable_flash_attn = enable_flash_attn
        self.enable_npu = enable_npu
        # Todo: eliminate transposeB, if padding fa, padding linear weights
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)

        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()

        self.proj = nn.Linear(dim, dim)

        self.rope = False
        if rope is not None:
            self.rope = True
            self.rotary_emb = rope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, C = x.shape

        x = x.reshape(B * S, C) # Enable MatmulV2

        qkv = self.qkv(x)

        qkv_shape = (B, S, 3, self.num_heads, self.head_dim)
        qkv = qkv.view(qkv_shape)

        q, k, v = qkv.unbind(2) # B S N D

        if self.rope:
            q = self.rotary_emb(q)
            k = self.rotary_emb(k)

        if self.enable_flash_attn:
            if self.enable_npu:
                x = torch_npu.npu_prompt_flash_attention(q, k, v, num_heads=self.num_heads, scale_value=self.scale, input_layout='BSND')
            else:
                """
                import torch.ops.aie.flash_attention as flash_attention
                x = flash_attention(q, k, v, num_heads=self.num_heads, scale_value=self.scale)
                """
        else:
            q = q.transpose(1, 2) # B N S D
            k = k.transpose(1, 2) # B N S D
            v = v.transpose(1, 2) # B N S D
            dtype = q.dtype
            attn =q @ k.transpose(-2, -1)

            attn = attn.to(torch.float32)
            attn = attn * self.scale
            attn = attn.softmax(dim=-1)
            attn = attn.to(dtype)  # cast back attn to original dtype

            x = attn @ v

        if not self.enable_flash_attn:
            x = x.transpose(1, 2)
        x = x.reshape(B * S, C) # Enable MatmulV2
        x = self.proj(x)
        x = x.reshape(B, S, C)
        return x


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, dim, num_heads, enable_flash_attn=False, enable_npu=False):
        super(MultiHeadCrossAttention, self).__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.enable_flash_attn = enable_flash_attn
        self.enable_npu = enable_npu
        self.scale = self.head_dim**-0.5

        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(dim, dim * 2)

        self.proj = nn.Linear(dim, dim)

    def forward(self, x, cond, mask=None):
        # query/value: img tokens; key: condition; mask: if padding tokens
        B, S, C = x.shape
        # linear q
        x = x.view(B * S, C)
        q = self.q_linear(x).view(B, -1, self.num_heads, self.head_dim)
        # linear kv
        cond = cond.view(-1, self.num_heads * self.head_dim)
        kv = self.kv_linear(cond).view(B, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)
        attn_mask = None
        if mask is not None:
            attn_mask = torch.zeros(B, S, kv.shape[1], dtype=torch.float32) # B, qSeqlen, kvSeqlen
            for i, m in enumerate(mask):
                attn_mask[i, :, m:] = -1e8

        if self.enable_flash_attn:
            if self.enable_npu:
                x = torch_npu.npu_prompt_flash_attention(
                    q, k, v,
                    attn_mask=attn_mask,
                    num_heads=self.num_heads,
                    scale_value=self.scale,
                    input_layout='BSND')
            else:
                """
                import torch.ops.aie.flash_attention as flash_attention
                x = flash_attention(q, k, v, attn_mask=attn_mask, num_heads=self.num_heads, scale_value=self.scale)
                """
        else:
            q = q.transpose(1, 2) # B N S D
            k = k.transpose(1, 2) # B N S D
            v = v.transpose(1, 2) # B N S D
            dtype = q.dtype
            attn =q @ k.transpose(-2, -1)

            attn = attn.to(torch.float32)
            attn = attn * self.scale
            if mask is not None:
                attn = attn + attn_mask.unsqueeze(1)
            attn = attn.softmax(dim=-1)
            attn = attn.to(dtype)  # cast back attn to original dtype

            x = attn @ v
        if not self.enable_flash_attn:
            x = x.transpose(1, 2).contiguous()
        
        x = x.view((B * S, C))
        x = self.proj(x)
        x = x.view(B, S, C)
        return x, attn, v