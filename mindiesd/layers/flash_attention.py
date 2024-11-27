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

import math
import torch
from enum import Enum, auto
import logging
import torch_npu
from mindiesd.utils.get_platform import NPUDevice, get_npu_device

platform = get_npu_device()

logger = logging.getLogger(__name__)

MAX_TOKENS = 2147483647
MAX_BATCH = 64
MAX_HEAD = 64
MAX_SEQLEN = 131072

class FAKind(Enum):
    """The kind of flash attention function.
    FA_SCORE is FlashAttentionScore.
    PFA is PromptFlashAttention.
    FA_TIK is FlashAttentionTik.
    MATH is origin attention method.
    """
    FA_SCORE = auto()
    PFA = auto()
    FA_TIK = auto()
    MATH = auto()

def fa_check(condition, log):
    if not condition:
        logger.error(log)
        raise ValueError(log)

def validate_sdpa_input(query, key, value, attn_mask):
    fa_check(
        query.dtype == key.dtype and query.dtype == value.dtype,
        "Expected query, key, and value to have the same dtype, " \
        f"but got query.dtype: {query.dtype}, key.dtype: {key.dtype}, value.dtype: {value.dtype}."
    )
    fa_check(
        query.device == key.device and query.device == value.device,
        "Expected query, key, and value to have the same device, " \
        f"but got query.device: {query.device}, key.device: {key.device}, value.device: {value.device}."
    )
    fa_check(
        query.dim() == key.dim() and query.dim() == value.dim(),
        "Expected query, key, and value to have the same dim, " \
        f"but got query.dim: {query.dim()}, key.dim: {key.dim()}, value.dim: {value.dim()}."
    )
    fa_check(
        query.dim() == 4 and key.dim() == 4 and value.dim() == 4,
        "Expected query, key, and value to all be 4 dimensional, " \
        f"but got query.dim: {query.dim()}, key.dim: {key.dim()}, value.dim: {value.dim()}."
    )
    if attn_mask is not None:
        fa_check(
            attn_mask.dtype == torch.bool,
            f"Expected attn_mask dtype is bool, bot got {attn_mask.dtype}"
        )

def get_fa_kind_helper(query, key, value, attn_mask=None, enable_flash_attn=True):
    """
    返回flash_attention算子的种类,要求query和key和value的shape为BNSD
    """
    datatype = query.dtype
    batch, head, seqlen, headdim = query.shape
    if (not enable_flash_attn) or (datatype == torch.float32):
        return FAKind.MATH

    def check_fatik_shape(tensor):
        headdim_list = [40, 48, 64, 72, 80, 128, 160, 512]
        if not (1 <= batch <= MAX_BATCH \
                and 1 <= head <= MAX_HEAD \
                and 1 <= seqlen <= MAX_SEQLEN \
                and headdim in headdim_list):
            return False
        else:
            return True
    if platform == NPUDevice.Duo and datatype == torch.float16 and check_fatik_shape(query):
        if attn_mask is not None:
            return FAKind.MATH
        else:
            return FAKind.FA_TIK
    elif platform == NPUDevice.A2 and datatype in (torch.float16, torch.bfloat16):
        if batch > seqlen:
            return FAKind.FA_SCORE
        else:
            return FAKind.PFA
    else:
        return FAKind.MATH
    
def flash_attention_math(query, key, value, attn_mask=None, scale=None):
    dtype = query.dtype
    device = query.device
    L, S = query.size(-2), key.size(-2)
    query = query * scale
    attn = query @ key.transpose(-2, -1)
    attn = attn.to(dtype=torch.float32)
    if attn_mask is not None:
        attn_bias = torch.zeros(L, S, dtype=dtype).to(device)
        attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
        attn += attn_bias
    attn = torch.softmax(attn, dim=-1)
    attn = attn.to(dtype=dtype)
    output = attn @ value
    return output

def flash_attention_fatik(query, key, value, scale=None):
    query = query * scale
    output = torch_npu.npu_flash_attention_tik(query, key, value)
    return output

def flash_attention_pfa(query, key, value, scale=None):
    head = query.shape[1]
    output = torch_npu.npu_prompt_flash_attention(
        query, key, value,
        num_heads=head,
        input_layout="BNSD",
        scale_value=scale,
        pre_tokens=MAX_TOKENS,
        next_tokens=MAX_TOKENS,
        sparse_mode=0)
    return output

def flash_attention_fascore(query, key, value, scale=None):
    head = query.shape[1]
    output = torch_npu.npu_fusion_attention(
        query, key, value, head, input_layout="BNSD",
        pse=None,
        scale=scale,
        pre_tockens=MAX_TOKENS,
        next_tockens=MAX_TOKENS,
        keep_prob=1.,
        sync=False,
        inner_precise=0
    )[0]
    return output

def npu_flash_attn_func(query, key, value, attn_mask=None, scale=None, enable_flash_attn=True):
    """
    实现attention功能
    参数：
        query: torch.Tensor(batch, head, q_seqlen, head_dim)
        key: torch.Tensor(batch, head, kv_seqlen, head_dim)
        value: torch.Tensor(batch, head, kv_seqlen, head_dim)
        attn_mask: torch.Tensor(q_seqlen, kv_seqlen), dtype=torch.bool
        enable_flash_attn: 是否开启FA优化,默认为True开启
    返回：
        output: torch.Tensor(batch, head, q_seqlen, head_dim)
    """
    validate_sdpa_input(query, key, value, attn_mask)
    flash_attn_kind = get_fa_kind_helper(query, key, value, attn_mask, enable_flash_attn)
    scale_factor = 1 / math.sqrt(query.size(-1)) if scale is None else scale

    match flash_attn_kind:
        case FAKind.FA_SCORE:
            output = flash_attention_fascore(query, key, value, scale_factor)
        case FAKind.PFA:
            output = flash_attention_pfa(query, key, value, scale_factor)
        case FAKind.FA_TIK:
            raise Exception("The current scene is not supported to use npu_flash_attn_func, " \
                            "Please set enable_flash_attn to False")
        case FAKind.MATH:
            output = flash_attention_math(query, key, value, attn_mask, scale_factor)
        case _:
            logger.error("The current scene is not supported. Please check!")
            raise Exception("The current scene is not supported. Please check!")
    return output