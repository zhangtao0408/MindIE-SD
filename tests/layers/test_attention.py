#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License

import unittest
import logging
import sys
import types
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F
import torch_npu
from rotary_embedding_torch import RotaryEmbedding
from device import device_id

sys.path.append('./open_sora')
sys.path.append('../')
from mindiesd.layers.attention import ReconstitutionAttention, JointAttnProcessor, HunyuanAttnProcessor


logger = logging.getLogger()
logger.setLevel(logging.INFO)


class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        norm_layer: nn.Module = LlamaRMSNorm,
        enable_flash_attn: bool = False,
        rope=None,
        qk_norm_legacy: bool = False,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.enable_flash_attn = enable_flash_attn

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.qk_norm_legacy = qk_norm_legacy
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope = False
        if rope is not None:
            self.rope = True
            self.rotary_emb = rope
        
        self.is_causal = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_x_shape0, n_x_shape1, c_x_shape2 = x.shape 
        # flash attn is not memory efficient for small sequences, this is empirical
        enable_flash_attn = self.enable_flash_attn and (n_x_shape1 > b_x_shape0)
        qkv = self.qkv(x)
        qkv_shape = (b_x_shape0, n_x_shape1, 3, self.num_heads, self.head_dim)

        qkv = qkv.view(qkv_shape).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.qk_norm_legacy:
            # WARNING: this may be a bug
            if self.rope:
                q = self.rotary_emb(q)
                k = self.rotary_emb(k)
            q, k = self.q_norm(q), self.k_norm(k)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
            if self.rope:
                q = self.rotary_emb(q)
                k = self.rotary_emb(k)

        if enable_flash_attn:
            from flash_attn import flash_attn_func

            # (B, #heads, N, #dim) -> (B, N, #heads, #dim)
            q = q.permute(0, 2, 1, 3)
            k = k.permute(0, 2, 1, 3)
            v = v.permute(0, 2, 1, 3)
            x = flash_attn_func(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
                softmax_scale=self.scale,
                causal=self.is_causal,
            )
        else:
            dtype = q.dtype
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)  # translate attn to float32
            attn = attn.to(torch.float32)
            if self.is_causal:
                causal_mask = torch.tril(torch.ones_like(attn), diagonal=0)
                causal_mask = torch.where(causal_mask.bool(), 0, float('-inf'))
                attn += causal_mask
            attn = attn.softmax(dim=-1)
            attn = attn.to(dtype)  # cast back attn to original dtype
            attn = self.attn_drop(attn)
            x = attn @ v

        x_output_shape = (b_x_shape0, n_x_shape1, c_x_shape2)
        if not enable_flash_attn:
            x = x.transpose(1, 2)
        x = x.reshape(x_output_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads, attn_drop=0.0, proj_drop=0.0):
        super(MultiHeadCrossAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_linear = nn.Linear(d_model, d_model)
        self.kv_linear = nn.Linear(d_model, d_model * 2)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, cond, mask=None):
        """
        open-sora 的cross attention中的forward依赖xformers,只能运行在GPU上,需要改写成cpu计算
        """
        # query/value: img tokens; key: condition; mask: if padding tokens
        b, n, c = x.shape

        q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
        kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask)
        x = x.transpose(1, 2)
        x = x.view(b, -1, c)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


def shift_attn_weights(prefix_dict: Dict, org_attn, res_attn):
    """
    prefix_dict: org_attn与res_attn的权重映射
    """
    attention_dim = res_attn.qkv_proj.attention_dim
    cross_attention_dim = res_attn.qkv_proj.cross_attention_dim
    num_heads = res_attn.num_heads
    head_dim = res_attn.head_dim
    new_head_dim = res_attn.pad_dim
    pad = new_head_dim - head_dim

    for name, param in res_attn.named_parameters():
        for name_raw, param_raw in org_attn.named_parameters():
            if name_raw in prefix_dict and name in prefix_dict[name_raw]:
                if "qkv_proj.weight" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(3, num_heads, head_dim, attention_dim), \
                        (0, 0, 0, pad)).reshape(3 * num_heads * new_head_dim, attention_dim)) \
                        .transpose(0, 1).contiguous()
                
                elif "qkv_proj.bias" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(3, num_heads, head_dim), \
                        (0, pad)).reshape(3 * num_heads * new_head_dim))

                elif "qkv_proj.q_weight" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(num_heads, head_dim, attention_dim), \
                        (0, 0, 0, pad)).reshape(num_heads * new_head_dim, attention_dim)) \
                        .transpose(0, 1).contiguous()
                
                elif "qkv_proj.q_bias" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(num_heads, head_dim), \
                        (0, pad)).reshape(num_heads * new_head_dim))

                elif "qkv_proj.kv_weight" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, num_heads, head_dim, cross_attention_dim), \
                        (0, 0, 0, pad, 0, 0)).reshape(2 * num_heads * new_head_dim, cross_attention_dim)) \
                        .transpose(0, 1).contiguous()
                
                elif "qkv_proj.kv_bias" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(2, num_heads, head_dim), \
                        (0, pad)).reshape(2 * num_heads * new_head_dim))

                elif "out_proj.weight" in name:
                    param.data = torch.nn.Parameter(
                        torch.nn.functional.pad(param_raw.data.reshape(attention_dim, num_heads, head_dim), \
                        (0, pad)).reshape(attention_dim, num_heads * new_head_dim))

                else:
                    param.data = param_raw.data

            else:
                pass
    return res_attn


def cross_attention_forward(self, x, cond, mask=None):
    """
    open-sora 的cross attention中的forward依赖xformers,只能运行在GPU上,需要改写成cpu计算
    """
    # query/value: img tokens; key: condition; mask: if padding tokens
    b, n, c = x.shape

    q = self.q_linear(x).view(1, -1, self.num_heads, self.head_dim)
    kv = self.kv_linear(cond).view(1, -1, 2, self.num_heads, self.head_dim)
    k, v = kv.unbind(2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    x = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask)
    x = x.transpose(1, 2)
    x = x.view(b, -1, c)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


def get_attention_weights_from_diffusers(state_dict):
    weights = state_dict

    def fuse_qkv_linear(weights, org_linear, fuse_linear):
        to_q_weight = weights.pop(f"{org_linear[0]}.weight")
        to_k_weight = weights.pop(f"{org_linear[1]}.weight")
        to_v_weight = weights.pop(f"{org_linear[2]}.weight")
        weights[f"{fuse_linear}.weight"] = torch.cat([to_q_weight, to_k_weight, to_v_weight], dim=0)
        if f"{org_linear[0]}.bias" in weights:
            to_q_bias = weights.pop(f"{org_linear[0]}.bias")
            to_k_bias = weights.pop(f"{org_linear[1]}.bias")
            to_v_bias = weights.pop(f"{org_linear[2]}.bias")
            weights[f"{fuse_linear}.bias"] = torch.cat([to_q_bias, to_k_bias, to_v_bias], dim=0)
    
    fuse_qkv_linear(weights, ['to_q', 'to_k', 'to_v'], 'qkv_proj')
    fuse_qkv_linear(weights, ['add_q_proj', 'add_k_proj', 'add_v_proj'], 'add_qkv_proj')
    
    def prefix_linear(weights, org_linear, new_linear):
        linear_weight = weights.pop(f"{org_linear}.weight")
        weights[f"{new_linear}.weight"] = linear_weight
        if f"{org_linear}.bias" in weights:
            linear_bias = weights.pop(f"{org_linear}.bias")
            weights[f"{new_linear}.bias"] = linear_bias
    
    prefix_linear(weights, 'to_out.0', 'out_proj')
    prefix_linear(weights, 'to_add_out', 'add_out_proj')

    weights["qkv_proj.weight"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["qkv_proj.weight"].reshape(3, 16, 72, 1152), (0, 0, 0, 8)) \
        .reshape(3840, 1152)).transpose(0, 1).contiguous()
    weights["qkv_proj.bias"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["qkv_proj.bias"].reshape(3, 16, 72), (0, 8)).reshape(3840))
    weights["out_proj.weight"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["out_proj.weight"].reshape(1152, 16, 72), (0, 8)).reshape(1152, 1280))
    
    weights["add_qkv_proj.weight"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["add_qkv_proj.weight"].reshape(3, 16, 72, 1152), (0, 0, 0, 8)) \
        .reshape(3840, 1152)).transpose(0, 1).contiguous()
    weights["add_qkv_proj.bias"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["add_qkv_proj.bias"].reshape(3, 16, 72), (0, 8)).reshape(3840))
    weights["add_out_proj.weight"] = torch.nn.Parameter(
        torch.nn.functional.pad(weights["add_out_proj.weight"].reshape(1152, 16, 72), (0, 8)).reshape(1152, 1280))
    
    return weights


def rotate_half(x):
    x_real, x_imag = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)  # [B, S, H, D//2]
    return torch.stack([-x_imag, x_real], dim=-1).flatten(3)


def apply_rotary_emb(
        xq: torch.Tensor,
        xk: Optional[torch.Tensor],
        freqs_cis: Union[torch.Tensor, Tuple[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:

    xk_out = None
    shape = [d if i == 1 or i == xq.ndim - 1 else 1 for i, d in enumerate(xq.shape)]
    cos, sin = freqs_cis[0].view(*shape), freqs_cis[1].view(*shape)
    cos, sin = cos.to(xq.device), sin.to(xq.device)
    xq_out = (xq.float() * cos + rotate_half(xq.float()) * sin).type_as(xq)
    if xk is not None:
        xk_out = (xk.float() * cos + rotate_half(xk.float()) * sin).type_as(xk)
    return xq_out, xk_out


class HunyuanCrossAttention(nn.Module):
    """
    # 构建hunyuandit中用的CrossAttention模块作为UT的精度基线
    """
    def __init__(self,
                 qdim,
                 kdim,
                 num_heads,
                 qkv_bias=True,
                 qk_norm=False,
                 attn_drop=0.0,
                 proj_drop=0.0,
                 device=None,
                 dtype=None,
                 norm_layer=nn.LayerNorm,
                 ):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.qdim = qdim
        self.kdim = kdim
        self.num_heads = num_heads
        assert self.qdim % num_heads == 0, "self.qdim must be divisible by num_heads"
        self.head_dim = self.qdim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(qdim, qdim, bias=qkv_bias, **factory_kwargs)
        self.kv_proj = nn.Linear(kdim, 2 * qdim, bias=qkv_bias, **factory_kwargs)

        self.q_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, elementwise_affine=True, eps=1e-6) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = nn.Linear(qdim, qdim, bias=qkv_bias, **factory_kwargs)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, y, freqs_cis_img=None):

        b, s1, c = x.shape     # [b, s1, D]
        _, s2, c = y.shape     # [b, s2, 1024]

        q = self.q_proj(x).view(b, s1, self.num_heads, self.head_dim)   # [b, s1, h, d]
        kv = self.kv_proj(y).view(b, s2, 2, self.num_heads, self.head_dim)    # [b, s2, 2, h, d]
        k, v = kv.unbind(dim=2) # [b, s, h, d]
        q = self.q_norm(q)
        k = self.k_norm(k)

        # Apply RoPE if needed
        if freqs_cis_img is not None:
            qq, _ = apply_rotary_emb(q, None, freqs_cis_img)
            assert qq.shape == q.shape, f'qq: {qq.shape}, q: {q.shape}'
            q = qq

        q = q * self.scale
        q = q.transpose(-2, -3).contiguous()        # q ->  B, L1, H, C - B, H, L1, C
        k = k.permute(0, 2, 3, 1).contiguous()      # k ->  B, L2, H, C - B, H, C, L2
        attn = q @ k                                # attn -> B, H, L1, L2
        attn = attn.softmax(dim=-1)                 # attn -> B, H, L1, L2
        attn = self.attn_drop(attn)
        x = attn @ v.transpose(-2, -3)              # v -> B, L2, H, C - B, H, L2, C    x-> B, H, L1, C
        context = x.transpose(1, 2)                 # context -> B, H, L1, C - B, L1, H, C

        context = context.contiguous().view(b, s1, -1)
        out = self.out_proj(context)  # context.reshape - B, L1, -1
        out = self.proj_drop(out)
        out_tuple = (out,)
        return out_tuple


class TestAttentionLayer(unittest.TestCase):
    def setUp(self):
        # 构建Open-Sora中用的SelfAttention模块作为UT的精度基线
        self.rope = RotaryEmbedding(72) # 72 is head_dim
        self.attn = Attention(
            dim=1152,
            num_heads=16,
            qkv_bias=True,
            qk_norm=True,
            rope=self.rope.rotate_queries_or_keys
        )

        # 构建Open-Sora中用的CrossAttention模块作为UT的精度基线
        self.cross_attn = MultiHeadCrossAttention(
            d_model=1152,
            num_heads=16,
        )
        # 改写cross attention的forward方法(仅替换attention计算部分)以支持CPU计算
        self.cross_attn.forward = types.MethodType(cross_attention_forward, self.cross_attn)

        self.stream = torch_npu.npu.current_stream()

    def test_self_attention(self):
        """
        测试使用MindIE SD中的Attention实现SelfAttention的功能
        使用Open-Sora中的Attention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        device = "npu"
        # 使用Attention构造 SelfAttention
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
            attention_norm='llama_rms_norm',
            position_embedding='rope',
        )
        # 加载Open-Sora基线Attention使用的权重
        prefix_dict = {
            "qkv.weight": "qkv_proj.weight",
            "qkv.bias": "qkv_proj.bias",
            "q_norm.weight": "norm_q.weight",
            "k_norm.weight": "norm_k.weight",
            "proj.weight": "out_proj.weight",
            "proj.bias": "out_proj.bias",
        }
        attn = shift_attn_weights(prefix_dict, self.attn, attn)
        
        attn.to(torch.float16).to(device)
        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16)
        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device))
        # 基线attention cpu float32推理
        attn_result = self.attn(hidden_states.to(torch.float32))
        self.stream.synchronize()
        # 比较余弦相似度 > 0.99
        csoine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(csoine_sim, 0.99)
    
    def test_cross_attention(self):
        """
        测试使用MindIE SD中的Attention实现CrossAttention的功能
        使用Open-Sora中的MultiHeadCrossAttention cpu计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        # 使用Attention构造 CrossAttention
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=1152, # Cross Attention需要额外配置cross_attention_dim
            num_heads=16,
            head_dim=72,
            qkv_bias=True,
            out_proj_bias=True,
        )
        # 加载Open-Sora基线Attention使用的权重
        prefix_dict = {
            "q_linear.weight": "qkv_proj.q_weight",
            "q_linear.bias": "qkv_proj.q_bias",
            "kv_linear.weight": "qkv_proj.kv_weight",
            "kv_linear.bias": "qkv_proj.kv_bias",
            "proj.weight": "out_proj.weight",
            "proj.bias": "out_proj.bias",
        }
        device = "npu"
        attn = shift_attn_weights(prefix_dict, self.cross_attn, attn)
        attn.to(torch.float16).to(device)
        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16)
        encoder_hidden_states = torch.randn([1, 240, 1152], dtype=torch.float16)
        # npu float16推理
        reconstitution_result = attn(hidden_states.to(device), encoder_hidden_states.to(device))
        # 基线attention cpu float32推理
        attn_result = self.cross_attn(
            hidden_states.to(torch.float32), encoder_hidden_states.to(torch.float32))
        self.stream.synchronize()
        
        # 比较余弦相似度 > 0.99
        csoine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1).to(device))[0]
        self.assertGreaterEqual(csoine_sim, 0.99)
    
    def test_custom_attention(self):
        """
        测试Attention模块设置processor功能,使用自定义Processor来测试Attention能否执行自定义功能
        """
        # 定义自定义processor模块
        class CustomProcessor:
            def __call__(
                self,
                attn: Attention,
                hidden_states: torch.Tensor,
                custom_inputs: torch.Tensor, # 自定义额外输入
                encoder_hidden_states: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                **kwargs,
            ) -> torch.Tensor:
                logger.debug("Runing the %s.__call__ method", type(self).__name__)
                # 自定义attention计算流，此处使用简单的计算类比
                return hidden_states + custom_inputs
        
        # 初始化attention,设置自定义processor
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
        )
        device = "npu"
        attn.set_processor(CustomProcessor())
        attn.to(device)

        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float32).to(device)
        custom_inputs = torch.randn([1, 1024, 1152], dtype=torch.float32).to(device)
        
        # 构造用户自定义输入
        kwargs = {"custom_inputs": custom_inputs}
        attn_result = attn.forward(hidden_states, **kwargs)

        expect_result = hidden_states + custom_inputs
        self.stream.synchronize()
        self.assertTrue((attn_result == expect_result).all())

    def test_invaled_attention_hidden_state(self):
        """
        测试attention forward时异常输入
        """
        attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
        )
        attn.to("npu")

        hidden_states = torch.randn([1, 1024, 16, 72], dtype=torch.float32).to("npu")
        with self.assertRaises(Exception):
            attn.forward(hidden_states)
        with self.assertRaises(Exception):
            attn.forward(None)

    def test_joint_attention(self):
        from diffusers.models.attention_processor import JointAttnProcessor2_0
        from diffusers.models.attention_processor import Attention as Attn
        attn = Attn(
            query_dim=1152,
            cross_attention_dim=None,
            added_kv_proj_dim=1152,
            dim_head=72,
            heads=16,
            out_dim=1152,
            context_pre_only=False,
            bias=True,
            processor=JointAttnProcessor2_0()
        )
        sd_attn = ReconstitutionAttention(
            attention_dim=1152,
            cross_attention_dim=None,
            num_heads=16,
            head_dim=72,
            add_proj_dim=1152,
            qkv_bias=True,
            processor=JointAttnProcessor()
        )
        sd_attn.load_state_dict(get_attention_weights_from_diffusers(attn.state_dict()))
        
        device = 'npu'
        attn.to(torch.float16).to(device)
        sd_attn.to(torch.float16).to(device)

        hidden_states = torch.randn([1, 1024, 1152], dtype=torch.float16).to(device)
        encoder_hidden_states = torch.randn([1, 240, 1152], dtype=torch.float16).to(device)

        attn_hidden_states, attn_encoder_hidden_states = sd_attn(hidden_states, encoder_hidden_states)
        expect_hidden_states, expect_encoder_hidden_states = attn(hidden_states, encoder_hidden_states)

        self.assertGreaterEqual(torch.cosine_similarity(attn_hidden_states.reshape(1, -1).to(torch.float32),
            expect_hidden_states.reshape(1, -1).to(torch.float32)), 0.999)
        self.assertGreaterEqual(torch.cosine_similarity(attn_encoder_hidden_states.reshape(1, -1).to(torch.float32),
            expect_encoder_hidden_states.reshape(1, -1).to(torch.float32)), 0.999)
        
    def test_hunyuan_attention(self):
        """
        使用HunyuanDiT中的CrossAttention计算结果作为精度基线,要求输出结果满足余弦相似度大于0.99
        """
        hydit_cross_attn = HunyuanCrossAttention(
            qdim=1408,
            kdim=1024,
            num_heads=16,
            qkv_bias=True,
            qk_norm=True,
            device="npu",
            dtype=torch.float16,
        )

        # 使用ReconstitutionAttention构造 CrossAttention
        attn = ReconstitutionAttention(
            attention_dim=1408,
            cross_attention_dim=1024,
            num_heads=16,
            head_dim=88,
            qkv_bias=True,
            out_proj_bias=True,
            attention_norm='layer_norm',
            position_embedding='rope',
            eps=1e-6,
            processor=HunyuanAttnProcessor(),
        )
        # 加载HunyuanDiT基线Attention使用的权重
        prefix_dict = {
            "q_proj.weight": "qkv_proj.q_weight",
            "q_proj.bias": "qkv_proj.q_bias",
            "kv_proj.weight": "qkv_proj.kv_weight",
            "kv_proj.bias": "qkv_proj.kv_bias",
            "q_norm.weight": "norm_q.weight",
            "q_norm.bias": "norm_q.bias",
            "k_norm.weight": "norm_k.weight",
            "k_norm.bias": "norm_k.bias",
            "out_proj.weight": "out_proj.weight",
            "out_proj.bias": "out_proj.bias",
        }
        device = "npu"
        attn = shift_attn_weights(prefix_dict, hydit_cross_attn, attn)
        attn.to(torch.float16).to(device)
        hydit_cross_attn.to(torch.float16).to(device)

        # 随机数据测试Attention和基线的输出
        hidden_states = torch.randn([2, 4096, 1408], dtype=torch.float16).to(device)
        encoder_hidden_states = torch.randn([2, 333, 1024], dtype=torch.float16).to(device)
        freqs_cis_img = (torch.randn([4096, 88], dtype=torch.float16).to(device), \
                         torch.randn([4096, 88], dtype=torch.float16).to(device))
        
        # npu推理
        reconstitution_result = attn(hidden_states, encoder_hidden_states, rotary_emb=freqs_cis_img)
        # 基线推理
        attn_result = hydit_cross_attn(
            hidden_states, encoder_hidden_states, freqs_cis_img=freqs_cis_img)[0]
        
        self.stream.synchronize()
        # 比较余弦相似度 > 0.99
        cosine_sim = torch.cosine_similarity(
            reconstitution_result.to(torch.float32).reshape(1, -1), attn_result.reshape(1, -1))[0]
        self.assertGreaterEqual(cosine_sim, 0.99)


if __name__ == '__main__':
    torch.manual_seed(1234) # 1234: rand seed
    torch_npu.npu.set_device(device_id)
    unittest.main()