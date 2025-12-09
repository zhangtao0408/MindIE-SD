#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from typing import Dict, List, Optional, Union, Tuple, Any

import torch
import torch.distributed as dist
from torch.nn import Module


class ContextParallelInput:
    """
    Data structure for context parallel input configuration.
    """
    def __init__(
        self,
        split_dim: int = -1,
        expected_dims: Optional[int] = None,
        split_output: bool = False,
    ):
        """
        Args:
            split_dim: The dimension along which to split the input tensor.
            expected_dims: Expected number of dimensions for the input tensor.
            split_output: Whether to split the output instead of the input.
        """
        self.split_dim = split_dim
        self.expected_dims = expected_dims
        self.split_output = split_output


class ContextParallelOutput:
    """
    Data structure for context parallel output configuration.
    """
    def __init__(
        self,
        gather_dim: int = -1,
        expected_dims: Optional[int] = None,
    ):
        """
        Args:
            gather_dim: The dimension along which to gather the output tensor.
            expected_dims: Expected number of dimensions for the output tensor.
        """
        self.gather_dim = gather_dim
        self.expected_dims = expected_dims


class ContextParallelModelPlan:
    """
    Data structure for context parallel model plan.
    """
    pass


class EquipartitionSharder:
    """
    Utility class for sharding and unsharding tensors.
    """
    
    @classmethod
    def shard(cls, tensor: torch.Tensor, dim: int, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
        """
        Shard a tensor along the specified dimension.
        
        Args:
            tensor: The tensor to shard.
            dim: The dimension along which to shard.
            group: The process group to use.
            
        Returns:
            The sharded tensor.
        """
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return tensor
        
        # Check if tensor size is divisible by world size
        assert tensor.size(dim) % world_size == 0, (
            f"Tensor size along dimension {dim} ({tensor.size(dim)}) is not divisible by world size ({world_size}), "
            f"cannot split tensor evenly"
        )
        
        # Split the tensor and get the local shard
        tensor_list = torch.split(tensor, tensor.size(dim) // world_size, dim=dim)
        rank = dist.get_rank(group)
        output = tensor_list[rank].contiguous()
        
        return output
    
    @classmethod
    def unshard(cls, tensor: torch.Tensor, dim: int, group: Optional[dist.ProcessGroup] = None) -> torch.Tensor:
        """
        Unshard a tensor along the specified dimension.
        
        Args:
            tensor: The sharded tensor.
            dim: The dimension along which to unshard.
            group: The process group to use.
            
        Returns:
            The unsharded tensor.
        """
        world_size = dist.get_world_size(group)
        if world_size == 1:
            return tensor
        
        # All gather the sharded tensors
        tensor = tensor.contiguous()
        tensor_list = [torch.empty_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensor_list, tensor, group=group)
        
        # Concatenate the gathered tensors
        output = torch.cat(tensor_list, dim=dim).contiguous()
        
        return output


def split_context_parallel_input(
    tensor: torch.Tensor,
    cp_input: ContextParallelInput,
    group: Optional[dist.ProcessGroup] = None
) -> torch.Tensor:
    """
    Split a tensor according to ContextParallelInput configuration.
    
    Args:
        tensor: The input tensor to split.
        cp_input: The ContextParallelInput configuration.
        group: The process group to use.
        
    Returns:
        The split tensor.
    """
    if cp_input.expected_dims is not None and tensor.dim() != cp_input.expected_dims:
        return tensor
    
    return EquipartitionSharder.shard(tensor, cp_input.split_dim, group)


def gather_context_parallel_output(
    tensor: torch.Tensor,
    cp_output: ContextParallelOutput,
    group: Optional[dist.ProcessGroup] = None
) -> torch.Tensor:
    """
    Gather a tensor according to ContextParallelOutput configuration.
    
    Args:
        tensor: The input tensor to gather.
        cp_output: The ContextParallelOutput configuration.
        group: The process group to use.
        
    Returns:
        The gathered tensor.
    """
    if cp_output.expected_dims is not None and tensor.dim() != cp_output.expected_dims:
        return tensor
    
    return EquipartitionSharder.unshard(tensor, cp_output.gather_dim, group)


def split_context_parallel_inputs(
    inputs: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor]],
    cp_inputs: Union[ContextParallelInput, List[ContextParallelInput], Tuple[ContextParallelInput]],
    group: Optional[dist.ProcessGroup] = None
) -> Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor]]:
    """
    Split tensors according to ContextParallelInput configurations.
    
    Args:
        inputs: The input tensors to split.
        cp_inputs: The ContextParallelInput configurations.
        group: The process group to use.
        
    Returns:
        The split tensors.
    """
    if isinstance(inputs, torch.Tensor):
        if not isinstance(cp_inputs, ContextParallelInput):
            raise ValueError(f"Expected cp_inputs to be ContextParallelInput, got {type(cp_inputs)}")
        return split_context_parallel_input(inputs, cp_inputs, group)
    
    if len(inputs) != len(cp_inputs):
        raise ValueError(f"Expected inputs and cp_inputs to have the same length, got {len(inputs)} and {len(cp_inputs)}")
    
    split_inputs = []
    for input_tensor, cp_input in zip(inputs, cp_inputs):
        if torch.is_tensor(input_tensor) and not cp_input.split_output:
            input_tensor = split_context_parallel_input(input_tensor, cp_input, group)
        split_inputs.append(input_tensor)
    
    return type(inputs)(split_inputs) if isinstance(inputs, (list, tuple)) else split_inputs


def gather_context_parallel_outputs(
    outputs: Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor]],
    cp_outputs: Union[ContextParallelOutput, List[ContextParallelOutput], Tuple[ContextParallelOutput]],
    group: Optional[dist.ProcessGroup] = None
) -> Union[torch.Tensor, List[torch.Tensor], Tuple[torch.Tensor]]:
    """
    Gather tensors according to ContextParallelOutput configurations.
    
    Args:
        outputs: The input tensors to gather.
        cp_outputs: The ContextParallelOutput configurations.
        group: The process group to use.
        
    Returns:
        The gathered tensors.
    """
    if isinstance(outputs, torch.Tensor):
        if not isinstance(cp_outputs, ContextParallelOutput):
            raise ValueError(f"Expected cp_outputs to be ContextParallelOutput, got {type(cp_outputs)}")
        return gather_context_parallel_output(outputs, cp_outputs, group)
    
    if len(outputs) != len(cp_outputs):
        raise ValueError(f"Expected outputs and cp_outputs to have the same length, got {len(outputs)} and {len(cp_outputs)}")
    
    gathered_outputs = []
    for output_tensor, cp_output in zip(outputs, cp_outputs):
        if cp_output is not None:
            output_tensor = gather_context_parallel_output(output_tensor, cp_output, group)
        gathered_outputs.append(output_tensor)
    
    return type(outputs)(gathered_outputs) if isinstance(outputs, (list, tuple)) else gathered_outputs
