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

from typing import TYPE_CHECKING
import torch

# Import register_fake based on torch version
if TYPE_CHECKING:
    def register_fake(fn):
        return lambda name: fn
else:
    try:
        from torch.library import register_fake
    except ImportError:
        from torch.library import impl_abstract as register_fake


def rope_mindie_sd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Wrapper for the rope_mindie_sd custom operator.
    
    Args:
        x: Input tensor to apply rotary embeddings
        cos: Cosine frequency tensor
        sin: Sine frequency tensor
        mode: Rotation mode (0 for rotated_half, 1 for rotated_interleaved)
        
    Returns:
        Tensor with rotary embeddings applied
    """
    return torch.ops.mindie.rope_mindie_sd(x, cos, sin, mode)


def la_mindie_sd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_prob: float,
    softmax_scale: float,
    causal: bool,
    use_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wrapper for the la_mindie_sd custom operator.
    
    Args:
        query: Query tensor
        key: Key tensor
        value: Value tensor
        dropout_prob: Dropout probability
        softmax_scale: Softmax scale
        causal: Whether to use causal attention
        use_bf16: Whether to use bf16 precision
        
    Returns:
        Tuple of (softmax output, attention output)
    """
    return torch.ops.mindie.la_mindie_sd(
        query, key, value, dropout_prob, softmax_scale, causal, use_bf16
    )


def la_preprocess_mindie_sd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    query_scale: float,
    use_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wrapper for the la_preprocess_mindie_sd custom operator.
    
    Args:
        query: Query tensor
        key: Key tensor
        value: Value tensor
        head_dim: Head dimension
        num_heads: Number of heads
        num_kv_heads: Number of key-value heads
        query_scale: Query scale
        use_bf16: Whether to use bf16 precision
        
    Returns:
        Tuple of (processed query, processed key, processed value)
    """
    return torch.ops.mindie.la_preprocess_mindie_sd(
        query, key, value, head_dim, num_heads, num_kv_heads, query_scale, use_bf16
    )


def batchmatmulv2_mindie_sd(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Wrapper for the batchmatmulv2_mindie_sd custom operator.
    
    Args:
        a: First input tensor
        b: Second input tensor
        transpose_a: Whether to transpose a
        transpose_b: Whether to transpose b
        
    Returns:
        Batch matrix multiplication result
    """
    return torch.ops.mindie.batchmatmulv2_mindie_sd(a, b, transpose_a, transpose_b)


def batchmatmulv3_mindie_sd(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Wrapper for the batchmatmulv3_mindie_sd custom operator.
    
    Args:
        a: First input tensor
        b: Second input tensor
        transpose_a: Whether to transpose a
        transpose_b: Whether to transpose b
        
    Returns:
        Batch matrix multiplication result
    """
    return torch.ops.mindie.batchmatmulv3_mindie_sd(a, b, transpose_a, transpose_b)


def batchmatmulv3duo_mindie_sd(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Wrapper for the batchmatmulv3duo_mindie_sd custom operator.
    
    Args:
        a: First input tensor
        b: Second input tensor
        transpose_a: Whether to transpose a
        transpose_b: Whether to transpose b
        
    Returns:
        Batch matrix multiplication result
    """
    return torch.ops.mindie.batchmatmulv3duo_mindie_sd(a, b, transpose_a, transpose_b)


def matmulv2_mindie_sd(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Wrapper for the matmulv2_mindie_sd custom operator.
    
    Args:
        a: First input tensor
        b: Second input tensor
        transpose_a: Whether to transpose a
        transpose_b: Whether to transpose b
        
    Returns:
        Matrix multiplication result
    """
    return torch.ops.mindie.matmulv2_mindie_sd(a, b, transpose_a, transpose_b)


# Register fake implementations for torch.compile support
@register_fake("mindie::rope_mindie_sd")
def _rope_mindie_sd_fake(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mode: int
) -> torch.Tensor:
    """Fake implementation of rope_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    x_in = x.clone()
    cos_clone = cos.clone()
    sin_clone = sin.clone()
    
    if mode == 0:  # rotated_half
        # Implementation for rotated_half mode
        x_real, x_imag = x_in.reshape(*x_in.shape[:-1], 2, -1).unbind(-2)
        x_rotated = torch.cat([-x_imag, x_real], dim=-1)
        x_out = x_in * cos_clone + x_rotated * sin_clone
    else:  # rotated_interleaved
        # Implementation for rotated_interleaved mode
        x_real, x_imag = x_in.reshape(*x_in.shape[:-1], -1, 2).unbind(-1)
        x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        x_out = x_in * cos_clone + x_rotated * sin_clone
    
    return x_out.type_as(x)


@register_fake("mindie::la_mindie_sd")
def _la_mindie_sd_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dropout_prob: float,
    softmax_scale: float,
    causal: bool,
    use_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation of la_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    q = query.clone()
    k = key.clone()
    v = value.clone()
    
    # Compute attention scores
    attn_scores = torch.matmul(q, k.transpose(-2, -1)) * softmax_scale
    
    # Apply causal mask if needed
    if causal:
        mask = torch.ones_like(attn_scores, dtype=torch.bool).tril_()
        attn_scores = attn_scores.masked_fill(~mask, -torch.inf)
    
    # Apply softmax
    attn_probs = torch.softmax(attn_scores, dim=-1)
    
    # Apply dropout
    if dropout_prob > 0:
        attn_probs = torch.nn.functional.dropout(attn_probs, p=dropout_prob)
    
    # Compute output
    output = torch.matmul(attn_probs, v)
    
    return attn_probs, output


@register_fake("mindie::la_preprocess_mindie_sd")
def _la_preprocess_mindie_sd_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    head_dim: int,
    num_heads: int,
    num_kv_heads: int,
    query_scale: float,
    use_bf16: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fake implementation of la_preprocess_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    q = query.clone()
    k = key.clone()
    v = value.clone()
    
    # Scale query if needed
    if query_scale != 1.0:
        q = q * query_scale
    
    return q, k, v


@register_fake("mindie::batchmatmulv2_mindie_sd")
def _batchmatmulv2_mindie_sd_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Fake implementation of batchmatmulv2_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    a_clone = a.clone()
    b_clone = b.clone()
    
    # Apply transposes if needed
    if transpose_a:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_b:
        b_clone = b_clone.transpose(-2, -1)
    
    # Perform batch matrix multiplication
    return torch.bmm(a_clone, b_clone)


@register_fake("mindie::batchmatmulv3_mindie_sd")
def _batchmatmulv3_mindie_sd_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Fake implementation of batchmatmulv3_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    a_clone = a.clone()
    b_clone = b.clone()
    
    # Apply transposes if needed
    if transpose_a:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_b:
        b_clone = b_clone.transpose(-2, -1)
    
    # Perform batch matrix multiplication
    return torch.matmul(a_clone, b_clone)


@register_fake("mindie::batchmatmulv3duo_mindie_sd")
def _batchmatmulv3duo_mindie_sd_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Fake implementation of batchmatmulv3duo_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    a_clone = a.clone()
    b_clone = b.clone()
    
    # Apply transposes if needed
    if transpose_a:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_b:
        b_clone = b_clone.transpose(-2, -1)
    
    # Perform batch matrix multiplication
    return torch.matmul(a_clone, b_clone)


@register_fake("mindie::matmulv2_mindie_sd")
def _matmulv2_mindie_sd_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: bool = False,
    transpose_b: bool = False
) -> torch.Tensor:
    """Fake implementation of matmulv2_mindie_sd for torch.compile.
    
    This provides a pure PyTorch implementation that mimics the behavior
    of the custom operator for compilation purposes.
    """
    # Clone inputs to avoid in-place modification warnings
    a_clone = a.clone()
    b_clone = b.clone()
    
    # Apply transposes if needed
    if transpose_a:
        a_clone = a_clone.transpose(-2, -1)
    if transpose_b:
        b_clone = b_clone.transpose(-2, -1)
    
    # Perform matrix multiplication
    return torch.matmul(a_clone, b_clone)
