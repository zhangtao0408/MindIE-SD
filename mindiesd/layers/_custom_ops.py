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
from functools import wraps
import os
from typing import Dict, Callable, List, Tuple
import torch
from torch.library import Library
from ..utils import file_utils, ParametersInvalid


MINDIE_NS = "mindie"  # 固定命名空间，与 torch.ops.mindie 对应
_REGISTERED_MINDIE_FAKE_OPS: List[Tuple[str, Callable]] = []  # 装饰器收集的fake算子映射

_OP_NAME_MAPPING = {
    "rope": "rope_mindie_sd",
    "laser_attention": "la_mindie_sd",
    "laser_attention_preprocess": "la_preprocess_mindie_sd",
    "batch_matmul_v2": "batchmatmulv2_mindie_sd",
    "batch_matmul_v3": "batchmatmulv3_mindie_sd",
    "batch_matmul_v3_duo": "batchmatmulv3duo_mindie_sd",
    "matmul_v2": "matmulv2_mindie_sd"
}


def _load_mindie_ops_library() -> None:
    """Load the MindIE custom operator shared library.
    
    Raises:
        ParametersInvalid: If the parent directory level is insufficient.
        FileNotFoundError: If the operator SO file is not found.
        PermissionError: If the SO file has invalid permissions.
    """
    current_path = Path(__file__).resolve()
    if len(current_path.parents) < 2:
        raise ParametersInvalid("Insufficient parent directory levels to locate plugin folder.")
    
    ops_path = current_path.parents[1] / "plugin"
    ops_path = file_utils.standardize_path(str(ops_path))
    ops_file = os.path.join(ops_path, "libPTAExtensionOPS.so")
    
    file_utils.check_file_safety(
        ops_file,
        permission_mode=file_utils.MODELDATA_FILE_PERMISSION
    )
    torch.ops.load_library(ops_file)

# 自动加载算子库
_load_mindie_ops_library()


def check_mindie_operator_exists(op_alias: str) -> bool:
    """Check if a MindIE operator is registered in PyTorch.
    
    Args:
        op_alias: Short alias of the operator (e.g. "rope", "attention")
    
    Returns:
        True if the operator exists, False otherwise.
    
    Raises:
        KeyError: If the operator alias is not in the mapping.
    """
    try:
        op_name = _OP_NAME_MAPPING[op_alias]
        getattr(torch.ops.mindie, op_name)
        return True
    except AttributeError:
        return False
    except KeyError as e:
        raise KeyError(f"Unknown operator alias: {op_alias}. Valid aliases: {list(_OP_NAME_MAPPING.keys())}") from e


def get_mindie_fake_registerer() -> Callable:
    """Get a function to register fake implementations for MindIE operators.
    
    Compatibility:
        - PyTorch 2.1: Uses Library.impl with Meta device handling
        - PyTorch 2.2+: Uses register_fake/impl_abstract
    
    Returns:
        A function that registers fake implementations for a given operator.
    """
    lib = Library(MINDIE_NS, "IMPL")
    
    if torch.__version__.startswith("2.1"):
        def register_fake_impl(op_alias: str, fake_func: Callable):
            op_name = _OP_NAME_MAPPING[op_alias]
            if not check_mindie_operator_exists(op_alias):
                raise RuntimeError(
                    f"MindIE operator {MINDIE_NS}::{op_name} not found! "
                    "Ensure the SO library is loaded and the operator is registered with TORCH_LIBRARY."
                )
            
            def wrapper(*args, **kwargs):
                # Ensure all tensor inputs are on Meta device (required for PyTorch 2.1)
                args = [
                    a.to(device="meta") if isinstance(a, torch.Tensor) else a
                    for a in args
                ]
                kwargs = {
                    k: v.to(device="meta") if isinstance(v, torch.Tensor) else v
                    for k, v in kwargs.items()
                }
                return fake_func(*args, **kwargs)
            
            lib.impl(op_name, wrapper, "Meta")
            return wrapper
    else:
        # PyTorch 2.2+ uses register_fake/impl_abstract
        try:
            from torch.library import register_fake
        except ImportError:
            from torch.library import impl_abstract as register_fake
        
        def register_fake_impl(op_alias: str, fake_func: Callable):
            op_name = _OP_NAME_MAPPING[op_alias]
            if not check_mindie_operator_exists(op_alias):
                raise RuntimeError(
                    f"MindIE operator {MINDIE_NS}::{op_name} not found! Load the SO library first."
                )
            
            @register_fake(f"{MINDIE_NS}::{op_name}")
            def wrapper(*args, **kwargs):
                return fake_func(*args, **kwargs)
            return wrapper
    
    return register_fake_impl


def register_mindie_fake_op(op_alias: str):
    """Decorator to register a fake implementation for a MindIE operator.
    
    Usage:
        @register_mindie_fake_op("rope")
        def rope_fake(x, cos, sin, mode):
            ...
    
    Args:
        op_alias: Short alias of the operator (e.g. "rope", "attention")
    
    Returns:
        Decorator function that registers the fake implementation.
    """
    def decorator(fake_func: Callable) -> Callable:
        # 用wraps装饰wrapper，保留原函数元信息
        @wraps(fake_func)
        def wrapper(*args, **kwargs):
            # 若需要在调用原函数前后加逻辑（如日志、参数校验），可在此实现
            # 原逻辑仅注册，直接调用原函数即可
            return fake_func(*args, **kwargs)
        
        # 注册包装后的函数（而非原函数，保证一致性）
        _REGISTERED_MINDIE_FAKE_OPS.append((op_alias, wrapper))
        return wrapper  # 返回包装后的函数
    return decorator


def rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Rotary Position Embedding (RoPE) operator for MindIE.
    
    Applies rotary position embedding to the input tensor using cos/sin embeddings.
    
    Args:
        x: Input tensor with shape [batch, seq_len, hidden_dim]
        cos: Cosine embedding tensor with shape [seq_len, hidden_dim//2] or [batch, seq_len, hidden_dim//2]
        sin: Sine embedding tensor with shape matching cos
        mode: RoPE calculation mode (0 or 1)
    
    Returns:
        Tensor with the same shape as input x, after applying RoPE.
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    # Use fake implementation for Meta device (shape inference)
    if any(t.device.type == "meta" for t in [x, cos, sin]):
        return rope_fake(x, cos, sin, mode)
    
    # Call the actual operator
    op_name = _OP_NAME_MAPPING["rope"]
    return getattr(torch.ops.mindie, op_name)(x, cos, sin, mode)


def laser_attention(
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multi-head attention operator for MindIE.
    
    Computes scaled dot-product attention with optional causal masking, dropout, and precision control.
    
    Args:
        query: Query tensor with shape matching layout (e.g. BNSD for [batch, num_heads, seq_len, dim])
        key: Key tensor with shape matching query
        value: Value tensor with shape matching query
        dropout_prob: Dropout probability tensor
        softmax_scale: Softmax scaling factor tensor
        causal: Causal masking flag (1 for enabled, 0 for disabled)
        scale: General scaling factor tensor
        head_num: Number of attention heads
        layout: Tensor layout string (e.g. "BNSD", "BSND")
        softmax_scale_val: Softmax scaling value (float)
        pre_tokens: Number of pre-processed tokens
        use_bf16: Whether to use BF16 precision (1 for yes, 0 for no)
        is_training: Training mode flag (1 for training, 0 for inference)
    
    Returns:
        Tuple containing:
            - attention_probs: Attention probabilities tensor
            - output: Attention output tensor with shape matching query
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    if query.device.type == "meta":
        return attention_fake(
            query, key, value, dropout_prob, softmax_scale, causal, scale,
            head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training
        )
    
    op_name = _OP_NAME_MAPPING["laser_attention"]
    return getattr(torch.ops.mindie, op_name)(
        query, key, value, dropout_prob, softmax_scale, causal, scale,
        head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training
    )


def laser_attention_preprocess(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Attention preprocessing operator for MindIE.
    
    Pads query/key/value tensors to align with the specified length for optimized computation.
    
    Args:
        query: Query tensor with shape [batch, num_heads, seq_len, dim]
        key: Key tensor with shape matching query
        value: Value tensor with shape matching query
        align_len: Target alignment length (pads to multiple of this value)
    
    Returns:
        Tuple of padded query, key, value tensors (same shape if no padding needed)
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    if query.device.type == "meta":
        return attention_preprocess_fake(query, key, value, align_len)
    
    op_name = _OP_NAME_MAPPING["laser_attention_preprocess"]
    return getattr(torch.ops.mindie, op_name)(query, key, value, align_len)


def batch_matmul_v2(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Batch matrix multiplication (v2) for MindIE.
    
    Performs batch matrix multiplication with optional transposition, bias, and offset.
    
    Args:
        input_x1: First input tensor (3D for batch matmul: [batch, m, k])
        input_x2: Second input tensor (3D for batch matmul: [batch, k, n])
        bias: Optional bias tensor (broadcastable to output shape)
        offset_w: Optional weight offset tensor
        adj_x1: Whether to transpose last two dims of input_x1 (False/True)
        adj_x2: Whether to transpose last two dims of input_x2 (False/True)
        offset_x: Sequence offset for slicing the output
    
    Returns:
        Batch matrix multiplication result with shape [batch, m, n]
    
    Notes:
        - Uses torch.bmm for 3D tensors, torch.matmul for higher dimensions
        - Automatically uses fake implementation for Meta device tensors
    """
    if input_x1.device.type == "meta":
        return batch_matmul_v2_fake(input_x1, input_x2, bias, offset_w, adj_x1, adj_x2, offset_x)
    
    op_name = _OP_NAME_MAPPING["batch_matmul_v2"]
    return getattr(torch.ops.mindie, op_name)(
        input_x1=input_x1,
        input_x2=input_x2,
        bias=bias,
        offset_w=offset_w,
        adj_x1=adj_x1,
        adj_x2=adj_x2,
        offset_x=offset_x
    )


def batch_matmul_v3(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0,
    enable_hf32: bool = False
) -> torch.Tensor:
    """Batch matrix multiplication (v3) for MindIE.
    
    Enhanced batch matrix multiplication with high-precision support (HF32) and strict dimension checks.
    
    Args:
        x1: First input tensor (3D for batch matmul: [batch, m, k])
        x2: Second input tensor (3D for batch matmul: [batch, k, n])
        bias: Optional bias tensor (broadcastable to output shape)
        offset_w: Optional weight offset tensor
        adj_x1: Whether to transpose last two dims of x1 (False/True)
        adj_x2: Whether to transpose last two dims of x2 (False/True)
        offset_x: Sequence offset for slicing the output
        enable_hf32: Whether to enable high-precision float32 computation (False/True)
    
    Returns:
        Batch matrix multiplication result with shape [batch, m, n]
    
    Raises:
        AssertionError: If last dim of x1 doesn't match second-last dim of x2
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    if x1.device.type == "meta":
        return batch_matmul_v3_fake(x1, x2, bias, offset_w, adj_x1, adj_x2, offset_x, enable_hf32)
    
    op_name = _OP_NAME_MAPPING["batch_matmul_v3"]
    return getattr(torch.ops.mindie, op_name)(
        x1=x1,
        x2=x2,
        bias=bias,
        offset_w=offset_w,
        adj_x1=adj_x1,
        adj_x2=adj_x2,
        offset_x=offset_x,
        enable_hf32=enable_hf32
    )


def batch_matmul_v3_duo(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None
) -> torch.Tensor:
    """Dual batch matrix multiplication (v3) for MindIE.
    
    Simplified batch matmul with bias and offset support (optimized for paired inputs).
    
    Args:
        x1: First input tensor (3D for batch matmul: [batch, m, k])
        x2: Second input tensor (3D for batch matmul: [batch, k, n])
        bias: Optional bias tensor (broadcastable to output shape)
        offset_w: Optional weight offset tensor
    
    Returns:
        Batch matrix multiplication result with shape [batch, m, n]
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    if x1.device.type == "meta":
        return batch_matmul_v3_duo_fake(x1, x2, bias, offset_w)
    
    op_name = _OP_NAME_MAPPING["batch_matmul_v3_duo"]
    return getattr(torch.ops.mindie, op_name)(
        x1=x1,
        x2=x2,
        bias=bias,
        offset_w=offset_w
    )


def matmul_v2(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Matrix multiplication (v2) for MindIE.
    
    General matrix multiplication with optional transposition, bias, and offset.
    
    Args:
        input_x1: First input tensor (2D+ for matmul)
        input_x2: Second input tensor (2D+ for matmul)
        bias: Optional bias tensor (broadcastable to output shape)
        offset_w: Optional weight offset tensor
        transpose_x1: Whether to transpose last two dims of input_x1 (False/True)
        transpose_x2: Whether to transpose last two dims of input_x2 (False/True)
        offset_x: Sequence offset for slicing the output
    
    Returns:
        Matrix multiplication result with shape determined by input dimensions
    
    Notes:
        Automatically uses fake implementation for Meta device tensors to support shape inference.
    """
    if input_x1.device.type == "meta":
        return matmul_v2_fake(input_x1, input_x2, bias, offset_w, transpose_x1, transpose_x2, offset_x)
    
    op_name = _OP_NAME_MAPPING["matmul_v2"]
    return getattr(torch.ops.mindie, op_name)(
        input_x1=input_x1,
        input_x2=input_x2,
        bias=bias,
        offset_w=offset_w,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        offset_x=offset_x
    )


@register_mindie_fake_op("rope")
def rope_fake(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Fake implementation of RoPE for shape inference.
    
    Matches the mathematical behavior of the actual RoPE operator but only computes shapes.
    
    Args:
        x: Input tensor (Meta device) with shape [batch, seq_len, hidden_dim]
        cos: Cosine embedding tensor (Meta device)
        sin: Sine embedding tensor (Meta device)
        mode: RoPE calculation mode (0 or 1)
    
    Returns:
        Tensor (Meta device) with the same shape as input x.
    """
    x_in = x
    cos_clone = cos.clone() if cos.requires_grad else cos
    sin_clone = sin.clone() if sin.requires_grad else sin

    # Standardize to 3D shape [batch, seq_len, hidden_dim//2]
    if cos_clone.dim() == 2:
        cos_clone = cos_clone.unsqueeze(0).expand(x_in.shape[0], -1, -1)
        sin_clone = sin_clone.unsqueeze(0).expand(x_in.shape[0], -1, -1)
    
    # Fix repeat dimension mismatch for 4D tensors
    target_dim = x_in.shape[-1]
    if cos_clone.shape[-1] * 2 == target_dim:
        cos_clone = cos_clone.unsqueeze(-1).repeat(1, 1, 1, 2).flatten(-2)
        sin_clone = sin_clone.unsqueeze(-1).repeat(1, 1, 1, 2).flatten(-2)

    # RoPE calculation (two modes)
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


@register_mindie_fake_op("laser_attention")
def attention_fake(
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
    is_high_precision: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation of attention for shape inference.
    
    Matches the output shape of the actual attention operator without computing real values.
    
    Args:
        query: Query tensor (Meta device)
        key: Key tensor (Meta device)
        value: Value tensor (Meta device)
        atten_mask: Optional attention mask tensor (Meta device)
        alibi_mask: Optional ALiBi mask tensor (Meta device)
        drop_mask: Optional dropout mask tensor (Meta device)
        scale_value: Softmax scaling factor
        head_num: Number of attention heads
        input_layout: Tensor layout string
        keep_prob: Dropout keep probability
        pre_tokens: Number of pre-processed tokens
        next_tokens: Number of next tokens
        is_high_precision: High precision flag
    
    Returns:
        Tuple of (attention_probs, output) tensors (Meta device) with correct shapes.
    """
    q = query
    k = key
    v = value

    def apply_mask(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply mask to attention scores (shape-only)."""
        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(mask == 0, -torch.inf)
        return scores

    attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale_value
    attn_scores = apply_mask(attn_scores, atten_mask)
    attn_scores = apply_mask(attn_scores, alibi_mask)

    attn_probs = torch.softmax(attn_scores, dim=-1)
    if drop_mask is not None:
        attn_probs = attn_probs * drop_mask * (1.0 / keep_prob)

    # Attention output
    output = torch.matmul(attn_probs, v)
    return attn_probs, output


@register_mindie_fake_op("laser_attention_preprocess")
def attention_preprocess_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    align_len: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fake implementation of attention preprocessing for shape inference.
    
    Matches the padding behavior of the actual operator for shape alignment.
    
    Args:
        query: Query tensor (Meta device)
        key: Key tensor (Meta device)
        value: Value tensor (Meta device)
        align_len: Target alignment length
    
    Returns:
        Tuple of padded query, key, value tensors (Meta device) with aligned shapes.
    """

    # Apply alignment padding (shape-only)
    if align_len > 0:
        for tensor in [query, key, value]:
            if tensor.shape[-2] % align_len != 0:
                pad_len = align_len - (tensor.shape[-2] % align_len)
                query = torch.nn.functional.pad(query, (0, 0, 0, pad_len), mode="constant", value=0.0)
                key = torch.nn.functional.pad(key, (0, 0, 0, pad_len), mode="constant", value=0.0)
                value = torch.nn.functional.pad(value, (0, 0, 0, pad_len), mode="constant", value=0.0)
                break

    return query, key, value


@register_mindie_fake_op("batch_matmul_v2")
def batch_matmul_v2_fake(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Fake implementation of batch matmul (v2) for shape inference.
    
    Matches the output shape of the actual batch matmul operator with bias support.
    
    Args:
        input_x1: First input tensor (Meta device)
        input_x2: Second input tensor (Meta device)
        bias: Optional bias tensor (Meta device)
        offset_w: Optional weight offset tensor (Meta device)
        adj_x1: Transpose flag for input_x1
        adj_x2: Transpose flag for input_x2
        offset_x: Sequence offset
    
    Returns:
        Batch matmul result tensor (Meta device) with correct shape.
    """
    a_clone = input_x1
    b_clone = input_x2

    # Apply transposition
    if adj_x1:
        a_clone = a_clone.transpose(-2, -1)
    if adj_x2:
        b_clone = b_clone.transpose(-2, -1)

    # Batch matmul calculation
    if a_clone.dim() == 3 and b_clone.dim() == 3:
        result = torch.bmm(a_clone, b_clone)
    else:
        result = torch.matmul(a_clone, b_clone)

    # Apply bias with dynamic shape adjustment
    if bias is not None:
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        if bias.shape[-2:] != result.shape[-2:]:
            bias = bias.expand(result.shape)
        result = result + bias

    return result


@register_mindie_fake_op("batch_matmul_v3")
def batch_matmul_v3_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    adj_x1: bool = False,
    adj_x2: bool = False,
    offset_x: int = 0,
    enable_hf32: bool = False
) -> torch.Tensor:
    """Fake implementation of batch matmul (v3) for shape inference.
    完全抛弃matmul，纯计算shape，兼容所有分支逻辑，仅返回MetaTensor
    """
    a_clone = x1.clone() if x1.requires_grad else x1
    b_clone = x2.clone() if x2.requires_grad else x2

    # 先获取原始shape（不实际转置，仅计算转置后的维度）
    a_shape = list(a_clone.shape)
    b_shape = list(b_clone.shape)
    
    # 处理adj_x1（仅调整shape，不实际转置tensor）
    if adj_x1:
        # 转置最后两个维度：(..., m, k) → (..., k, m)
        a_shape[-2], a_shape[-1] = a_shape[-1], a_shape[-2]
    # 处理adj_x2（仅调整shape，不实际转置tensor）
    if adj_x2:
        # 转置最后两个维度：(..., k, n) → (..., n, k)
        b_shape[-2], b_shape[-1] = b_shape[-1], b_shape[-2]


    batch_dims = a_shape[:-2]  # 批量维度（前N-2维）
    m_dim = a_shape[-2]        # a的倒数第二维（M）
    n_dim = b_shape[-1]        # b的最后一维（N）
    base_output_shape = batch_dims + [m_dim, n_dim]

    if bias is not None:
        bias_last_dim = bias.shape[-1]
        assert bias_last_dim == base_output_shape[-1], \
            f"Bias last dim ({bias_last_dim}) mismatch with output last dim ({base_output_shape[-1]})"
    if offset_w is not None:
        offset_w_last_dim = offset_w.shape[-1]
        assert offset_w_last_dim == base_output_shape[-1], \
            f"Offset_w last dim ({offset_w_last_dim}) mismatch with output last dim ({base_output_shape[-1]})"

    final_output_shape = base_output_shape.copy()
    if offset_x != 0 and len(final_output_shape) >= 2:
        m_dim_after_offset = abs(final_output_shape[-2] - abs(offset_x))
        final_output_shape[-2] = max(m_dim_after_offset, 0)

    final_tensor = torch.empty(
        tuple(final_output_shape),
        device=x1.device,
        dtype=x1.dtype if not enable_hf32 else torch.float32,
        requires_grad=x1.requires_grad
    )

    return final_tensor


@register_mindie_fake_op("batch_matmul_v3_duo")
def batch_matmul_v3_duo_fake(
    x1: torch.Tensor,
    x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None
) -> torch.Tensor:
    """Fake implementation of dual batch matmul (v3) for shape inference.
    
    Matches the output shape of the actual dual batch matmul operator.
    
    Args:
        x1: First input tensor (Meta device)
        x2: Second input tensor (Meta device)
        bias: Optional bias tensor (Meta device)
        offset_w: Optional weight offset tensor (Meta device)
    
    Returns:
        Batch matmul result tensor (Meta device) with correct shape.
    """
    result = torch.matmul(x1, x2)
    if bias is not None:
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        bias = bias.expand(result.shape)
        result = result + bias
    return result


@register_mindie_fake_op("matmul_v2")
def matmul_v2_fake(
    input_x1: torch.Tensor,
    input_x2: torch.Tensor,
    bias: torch.Tensor = None,
    offset_w: torch.Tensor = None,
    transpose_x1: bool = False,
    transpose_x2: bool = False,
    offset_x: int = 0
) -> torch.Tensor:
    """Fake implementation of matmul (v2) for shape inference.
    
    Matches the output shape of the actual matmul operator with transposition support.
    
    Args:
        input_x1: First input tensor (Meta device)
        input_x2: Second input tensor (Meta device)
        bias: Optional bias tensor (Meta device)
        offset_w: Optional weight offset tensor (Meta device)
        transpose_x1: Transpose flag for input_x1
        transpose_x2: Transpose flag for input_x2
        offset_x: Sequence offset
    
    Returns:
        Matmul result tensor (Meta device) with correct shape.
    """
    a_clone = input_x1
    b_clone = input_x2

    # Apply transposition
    if transpose_x1:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_x2:
        b_clone = b_clone.transpose(-2, -1)

    # Matmul calculation
    result = torch.matmul(a_clone, b_clone)

    # Apply bias
    if bias is not None:
        while bias.dim() < result.dim():
            bias = bias.unsqueeze(0)
        bias = bias.expand(result.shape)
        result = result + bias

    return result


def register_all_mindie_fake_implementations() -> None:
    """Register all fake implementations for MindIE operators.
    
    Call this function after loading the SO library to enable shape inference
    for Meta device tensors.
    
    Prints:
        Confirmation messages for each registered operator.
    
    Raises:
        RuntimeError: If an operator is not found in the loaded SO library.
    """
    register_func = get_mindie_fake_registerer()
    for op_alias, fake_func in _REGISTERED_MINDIE_FAKE_OPS:
        register_func(op_alias, fake_func)
        op_name = _OP_NAME_MAPPING[op_alias]

register_all_mindie_fake_implementations()