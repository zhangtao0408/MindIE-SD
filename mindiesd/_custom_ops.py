#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
from pathlib import Path
import os

from typing import Dict, Callable, List
import torch
from torch.library import Library
from .utils import file_utils

# ======================================
# 第一步：核心配置（命名完全对齐 torch.ops.mindie）
# 键 = 算子名（与 torch.ops.mindie.xxx 完全一致）
# 值 = 对应 fake 函数（算子名 + _fake）
# ======================================


MINDIE_NS = "mindie"  # 固定命名空间，与 torch.ops.mindie 对应

current_path = Path(__file__).resolve()
if len(current_path.parents) < 0:
    raise ParametersInvalid("The parents level is insufficient.")
ops_path = current_path.parents[0] / "plugin"
ops_path = file_utils.standardize_path(str(ops_path))
ops_file = os.path.join(ops_path, "libPTAExtensionOPS.so")
file_utils.check_file_safety(ops_file, permission_mode=file_utils.MODELDATA_FILE_PERMISSION)
torch.ops.load_library(ops_file)
# ======================================
# 第二步：工具函数（命名贴合 mindie 算子场景）
# ======================================
def check_mindie_operator_exists(op_name: str) -> bool:
    """校验 mindie 算子是否已被 PyTorch 识别（.so 加载后调用）"""
    try:
        getattr(torch.ops.mindie, op_name)
        return True
    except AttributeError:
        return False

# ======================================
# 第三步：注册工具（命名明确为 mindie 算子服务）
# ======================================
def get_mindie_fake_registerer() -> Callable:
    """获取 mindie 算子的 fake 实现注册函数（适配 PyTorch 2.1+）"""
    lib = Library(MINDIE_NS, "IMPL")
    
    if torch.__version__.startswith("2.1"):
        def register_mindie_fake(op_name: str, fake_func: Callable):
            # 校验算子存在性
            if not check_mindie_operator_exists(op_name):
                raise RuntimeError(
                    f"mindie 算子 {MINDIE_NS}::{op_name} 不存在！"
                    "请先通过 load_mindie_ops_library 加载包含该算子的.so，"
                    "且确保.so 中通过 TORCH_LIBRARY(mindie, m) 注册了算子签名"
                )
            # 2.1 官方标准用法：函数式调用注册 Meta 设备 fake 实现
            lib.impl(op_name, fake_func, "Meta")
            return fake_func
    else:
        # 2.2+ 适配 register_fake/impl_abstract
        try:
            from torch.library import register_fake
        except ImportError:
            from torch.library import impl_abstract as register_fake
        
        def register_mindie_fake(op_name: str, fake_func: Callable):
            if not check_mindie_operator_exists(op_name):
                raise RuntimeError(
                    f"mindie 算子 {MINDIE_NS}::{op_name} 不存在！请先加载对应的.so 文件"
                )
            @register_fake(f"{MINDIE_NS}::{op_name}")
            def wrapper(*args, **kwargs):
                return fake_func(*args, **kwargs)
            return wrapper
    
    return register_mindie_fake

# ======================================
# 第四步：算子 Wrapper 函数（与 torch.ops.mindie 完全对应）
# ======================================
def rope_mindie_sd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Wrapper for torch.ops.mindie.rope_mindie_sd"""
    return torch.ops.mindie.rope_mindie_sd(x, cos, sin, mode)

def la_mindie_sd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_prob: torch.Tensor,
    softmax_scale: torch.Tensor,
    causal: torch.Tensor,
    scale: torch.Tensor,
    head_num: int,
    layout: str,
    softmax_scale_val: float,
    pre_tokens: int,
    use_bf16: int,
    is_training: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrapper for torch.ops.mindie.la_mindie_sd"""
    return torch.ops.mindie.la_mindie_sd(
        query, key, value, dropout_prob, softmax_scale, causal,
        scale, head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training
    )

def la_preprocess_mindie_sd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wrapper for torch.ops.mindie.la_preprocess_mindie_sd"""
    return torch.ops.mindie.la_preprocess_mindie_sd(
        query, key, value, align_len
    )

def batchmatmulv2_mindie_sd(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Wrapper for torch.ops.mindie.batchmatmulv2_mindie_sd"""
    return torch.ops.mindie.batchmatmulv2_mindie_sd(
        input_x1=input_x1,
        input_x2=input_x2,
        bias=bias,
        offset_w=offset_w,
        adj_x1=adj_x1,
        adj_x2=adj_x2,
        offset_x=offset_x
    )

def batchmatmulv3_mindie_sd(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0,
    enable_hf32: bool = False
) -> torch.Tensor:
    """Wrapper for torch.ops.mindie.batchmatmulv3_mindie_sd"""
    return torch.ops.mindie.batchmatmulv3_mindie_sd(
        x1=x1,
        x2=x2,
        bias=bias,
        offset_w=offset_w,
        adj_x1=adj_x1,
        adj_x2=adj_x2,
        offset_x=offset_x,
        enable_hf32=enable_hf32
    )

def batchmatmulv3duo_mindie_sd(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None
) -> torch.Tensor:
    """Wrapper for torch.ops.mindie.batchmatmulv3duo_mindie_sd"""
    return torch.ops.mindie.batchmatmulv3duo_mindie_sd(
        x1=x1,
        x2=x2,
        bias=bias,
        offset_w=offset_w
    )

def matmulv2_mindie_sd(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Wrapper for torch.ops.mindie.matmulv2_mindie_sd"""
    return torch.ops.mindie.matmulv2_mindie_sd(
        input_x1=input_x1,
        input_x2=input_x2,
        bias=bias,
        offset_w=offset_w,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        offset_x=offset_x
    )

# ======================================
# 第五步：Fake 实现函数（命名 = 算子名 + _fake，完全对齐）
# ======================================
def rope_mindie_sd_fake(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Fake implementation for torch.ops.mindie.rope_mindie_sd（彻底修复）"""
    x_in = x
    cos_clone = cos.clone() if cos.requires_grad else cos
    sin_clone = sin.clone() if sin.requires_grad else sin

    # 1. 统一维度为 3D (batch, seq_len, hidden_dim//2)
    if cos_clone.dim() == 2:  # (seq_len, hidden_dim//2)
        cos_clone = cos_clone.unsqueeze(0).expand(x_in.shape[0], -1, -1)  # (B, S, H//2)
        sin_clone = sin_clone.unsqueeze(0).expand(x_in.shape[0], -1, -1)  # (B, S, H//2)
    
    # 2. 修复repeat维度不匹配问题（核心！4D张量用4个repeat参数）
    target_dim = x_in.shape[-1]
    if cos_clone.shape[-1] * 2 == target_dim:
        # unsqueeze后是4D (B, S, H//2, 1) → repeat需要4个维度参数
        cos_clone = cos_clone.unsqueeze(-1).repeat(1, 1, 1, 2).flatten(-2)
        sin_clone = sin_clone.unsqueeze(-1).repeat(1, 1, 1, 2).flatten(-2)

    # 3. 修复mode1维度计算
    if mode == 0:
        x_real, x_imag = x_in.reshape(*x_in.shape[:-1], 2, -1).unbind(-2)
        x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        x_out = x_in * cos_clone + x_rotated * sin_clone
    else:
        half_dim = x_in.shape[-1] // 2
        x_reshaped = x_in.reshape(*x_in.shape[:-1], half_dim, 2)
        x_real = x_reshaped[..., 0]
        x_imag = x_reshaped[..., 1]
        x_rotated = torch.stack([-x_imag, x_real], dim=-1).reshape(*x_in.shape)
        x_out = x_in * cos_clone + x_rotated * sin_clone

    return x_out.type_as(x)

def la_mindie_sd_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    atten_mask: torch.Tensor = None,
    alibi_mask: torch.Tensor = None,
    drop_mask: torch.Tensor = None,
    scale_value: float = 1.0,
    head_num: int = 2,
    input_layout: str = "BNSD",
    keep_prob: float = 1.0,
    pre_tokens: int = 2147483647,
    next_tokens: int = 1,
    is_highPrecision: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation for torch.ops.mindie.la_mindie_sd（匹配算子声明）"""
    q = query
    k = key
    v = value

    # 处理掩码（Fake 实现仅保留形状）
    def apply_mask(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)  # 扩展到 (1,1,seq,seq)
            scores = scores.masked_fill(mask == 0, -torch.inf)
        return scores

    # 计算注意力分数
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale_value
    attn_scores = apply_mask(attn_scores, atten_mask)
    attn_scores = apply_mask(attn_scores, alibi_mask)

    # Softmax + Dropout
    attn_probs = torch.softmax(attn_scores, dim=-1)
    if drop_mask is not None:
        attn_probs = attn_probs * drop_mask * (1.0 / keep_prob)

    # 输出计算
    output = torch.matmul(attn_probs, v)
    return attn_probs, output

def la_preprocess_mindie_sd_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fake implementation for torch.ops.mindie.la_preprocess_mindie_sd（最终修复）"""
    q = query
    k = key
    v = value

    # 对齐处理逻辑
    if align_len > 0:
        for tensor in [q, k, v]:
            if tensor.shape[-2] % align_len != 0:
                pad_len = align_len - (tensor.shape[-2] % align_len)
                q = torch.nn.functional.pad(q, (0, 0, 0, pad_len), mode="constant", value=0.0)
                k = torch.nn.functional.pad(k, (0, 0, 0, pad_len), mode="constant", value=0.0)
                v = torch.nn.functional.pad(v, (0, 0, 0, pad_len), mode="constant", value=0.0)
                break  # 三个张量形状一致，只需检查一次

    return q, k, v

def batchmatmulv2_mindie_sd_fake(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Fake implementation for torch.ops.mindie.batchmatmulv2_mindie_sd（最终修复）"""
    a_clone = input_x1
    b_clone = input_x2

    # 转置处理
    if adj_x1:
        a_clone = a_clone.transpose(-2, -1)
    if adj_x2:
        b_clone = b_clone.transpose(-2, -1)

    # 矩阵乘
    if a_clone.dim() == 3 and b_clone.dim() == 3:
        result = torch.bmm(a_clone, b_clone)
    else:
        result = torch.matmul(a_clone, b_clone)

    # 核心修复：动态调整 bias 形状以匹配 result
    if bias is not None:
        # 扩展 bias 维度到和 result 一致
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        # 调整最后两维以匹配 result
        if bias.shape[-2:] != result.shape[-2:]:
            # fake 实现中直接广播（实际算子应保证维度匹配）
            bias = bias.expand(result.shape)
        result = result + bias

    return result

def batchmatmulv3_mindie_sd_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0,
    enable_hf32: bool = False
) -> torch.Tensor:
    """Fake implementation for torch.ops.mindie.batchmatmulv3_mindie_sd（彻底修复）"""
    # 1. 基础克隆与转置（严格匹配bmm维度要求）
    a_clone = x1.clone() if x1.requires_grad else x1
    b_clone = x2.clone() if x2.requires_grad else x2

    # 2. 转置最后两个维度（确保bmm维度兼容）
    if adj_x1:
        a_clone = a_clone.transpose(-2, -1)  # (B, M, K) → (B, K, M)
    if adj_x2:
        b_clone = b_clone.transpose(-2, -1)  # (B, N, K) → (B, K, N)

    # 3. 安全的矩阵乘（强制检查维度兼容性）
    assert a_clone.shape[-1] == b_clone.shape[-2], \
        f"维度不匹配：a_clone最后一维{a_clone.shape[-1]} != b_clone倒数第二维{b_clone.shape[-2]}"
    result = torch.matmul(a_clone, b_clone)

    # 4. 处理bias和offset（Fake实现保留逻辑）
    if bias is not None:
        result = result + bias
    if offset_w is not None:
        result = result + offset_w
    if offset_x != 0:
        result = result[:, offset_x:] if offset_x > 0 else result[:, :offset_x]

    return result.type_as(x1)

# 其余 Fake 函数保持不变
def batchmatmulv3duo_mindie_sd_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None
) -> torch.Tensor:
    """Fake implementation for torch.ops.mindie.batchmatmulv3duo_mindie_sd"""
    result = torch.matmul(x1, x2)
    if bias is not None:
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        bias = bias.expand(result.shape)
        result = result + bias
    return result

def matmulv2_mindie_sd_fake(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Fake implementation for torch.ops.mindie.matmulv2_mindie_sd"""
    a_clone = input_x1
    b_clone = input_x2
    if transpose_x1:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_x2:
        b_clone = b_clone.transpose(-2, -1)
    result = torch.matmul(a_clone, b_clone)
    if bias is not None:
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        bias = bias.expand(result.shape)
        result = result + bias
    return result

# ======================================
# 第六步：批量注册函数（命名明确，仅用于 mindie 算子）
# ======================================

MINDIE_OPERATOR_FAKE_MAP: Dict[str, Callable] = {
    "rope_mindie_sd": rope_mindie_sd_fake,
    "la_mindie_sd": la_mindie_sd_fake,
    "la_preprocess_mindie_sd": la_preprocess_mindie_sd_fake,
    "batchmatmulv2_mindie_sd": batchmatmulv2_mindie_sd_fake,
    "batchmatmulv3_mindie_sd": batchmatmulv3_mindie_sd_fake,
    "batchmatmulv3duo_mindie_sd": batchmatmulv3duo_mindie_sd_fake,
    "matmulv2_mindie_sd": matmulv2_mindie_sd_fake,
}

def register_all_mindie_fake_implementations() -> None:
    """
    批量注册所有 mindie 算子的 fake 实现（需手动调用）
    调用前必须先执行 load_mindie_ops_library 加载.so！
    """
    register_func = get_mindie_fake_registerer()
    for op_name, fake_func in MINDIE_OPERATOR_FAKE_MAP.items():
        register_func(op_name, fake_func)
        print(f"✅ 已注册 mindie 算子 fake 实现：{MINDIE_NS}::{op_name}（适配 PyTorch {torch.__version__}）")