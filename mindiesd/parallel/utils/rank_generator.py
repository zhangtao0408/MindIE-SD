#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from typing import List, Dict, Union, Optional


def _calculate_prefix_products(sizes: List[int]) -> List[int]:
    """Calculate prefix products for a list of sizes.
    
    Args:
        sizes: List of integers representing parallel sizes
    
    Returns:
        List of prefix products, where prefix_products[i] = product(sizes[:i])
    """
    prefix = [1]
    current_product = 1
    for size in sizes:
        current_product *= size
        prefix.append(current_product)
    return prefix


def _compute_inner_product(values: List[int], weights: List[int]) -> int:
    """Compute weighted sum of values with given weights.
    
    Args:
        values: List of values to multiply with weights
        weights: List of weights
    
    Returns:
        Weighted sum of values
    """
    return sum(v * w for v, w in zip(values, weights))


def _decompose_index(index: int, shape: List[int]) -> List[int]:
    """Decompose an index into components based on given shape.
    
    Args:
        index: Integer index to decompose
        shape: List of dimensions that define the decomposition
    
    Returns:
        List of components corresponding to each dimension
    """
    prefix_products = _calculate_prefix_products(shape)
    components = []
    
    # Decompose index into components
    temp_index = index
    for i in range(len(shape)):
        dimension = shape[i]
        prefix = prefix_products[i]
        component = (temp_index // prefix) % dimension
        components.append(component)
        temp_index -= component * prefix
    
    # Validate decomposition
    reconstructed = _compute_inner_product(components, prefix_products[:-1])
    assert reconstructed == index, f"Decomposition failed: index={index}, shape={shape}, components={components}, reconstructed={reconstructed}"
    
    return components


def create_orthogonal_rank_groups(
    world_size: int, parallel_sizes: List[int], group_mask: List[bool]
) -> List[List[int]]:
    """Generate orthogonal parallel rank groups based on sizes and mask.

    Args:
        world_size: Total number of processes
        parallel_sizes: List of parallel sizes for each orthogonal dimension
        group_mask: Mask indicating which dimensions to include in the groups

    Returns:
        List of rank groups, each containing ranks that share the same group
    """
    # Extract masked and unmasked sizes based on group mask
    grouped_sizes = [size for size, include in zip(parallel_sizes, group_mask) if include]
    non_grouped_sizes = [size for size, include in zip(parallel_sizes, group_mask) if not include]
    
    # Calculate stride information
    global_strides = _calculate_prefix_products(parallel_sizes)
    grouped_strides = [stride for stride, include in zip(global_strides, group_mask) if include]
    non_grouped_strides = [stride for stride, include in zip(global_strides, group_mask) if not include]
    
    # Calculate group properties
    group_rank_count = _calculate_prefix_products(grouped_sizes)[-1]
    total_groups = world_size // group_rank_count
    
    # Generate rank groups
    rank_groups = []
    for group_idx in range(total_groups):
        # Decompose group index into non-grouped components
        group_components = _decompose_index(group_idx, non_grouped_sizes)
        
        # Generate ranks for this group
        current_group = []
        for rank_in_group in range(group_rank_count):
            # Decompose rank_in_group into grouped components
            rank_components = _decompose_index(rank_in_group, grouped_sizes)
            
            # Calculate global rank using components and strides
            global_rank = (
                _compute_inner_product(rank_components, grouped_strides) +
                _compute_inner_product(group_components, non_grouped_strides)
            )
            
            current_group.append(global_rank)
        
        rank_groups.append(current_group)
    
    return rank_groups


class DistributedRankGenerator:
    """Generator for creating distributed rank groups based on parallel configurations."""
    
    def __init__(
        self,
        tp_size: int = 1,
        sp_size: int = 1,
        pp_size: int = 1,
        cfg_size: int = 1,
        dp_size: int = 1,
        order: str = "tp-sp-pp-cfg-dp",
        rank_offset: int = 0,
    ) -> None:
        """Initialize rank generator with parallel configurations.
        
        Args:
            tp_size: Tensor parallel size
            sp_size: Sequence parallel size
            pp_size: Pipeline parallel size
            cfg_size: Config parallel size
            dp_size: Data parallel size
            order: Order of parallel dimensions
            rank_offset: Offset to add to all generated ranks
        """
        # Store parallel sizes
        self.parallel_sizes = {
            "tp": tp_size,
            "sp": sp_size,
            "pp": pp_size,
            "cfg": cfg_size,
            "dp": dp_size,
        }
        
        # Calculate world size
        self.world_size = tp_size * sp_size * pp_size * cfg_size * dp_size
        self.rank_offset = rank_offset
        
        # Process and validate order
        processed_order = order.lower()
        
        # Ensure all non-1 sizes are in the order
        for name, size in self.parallel_sizes.items():
            if size != 1 and name not in processed_order:
                processed_order += f"-{name}"
        
        self.parallel_order = processed_order
        
        # Create ordered list of sizes based on order string
        self.ordered_sizes = []
        for token in processed_order.split("-"):
            if token in self.parallel_sizes:
                self.ordered_sizes.append(self.parallel_sizes[token])
    
    def _create_group_mask(self, group_type: str) -> List[bool]:
        """Create a mask indicating which dimensions to include in the group.
        
        Args:
            group_type: String specifying which dimensions to include, e.g., "tp-dp"
        
        Returns:
            List of booleans indicating which dimensions to include
        """
        # Split group type into individual dimensions
        requested_dims = group_type.split("-")
        
        # Create mask based on parallel order
        order_tokens = self.parallel_order.split("-")
        mask = [dim in requested_dims for dim in order_tokens]
        
        return mask
    
    def generate_rank_groups(self, group_type: str) -> List[List[int]]:
        """Generate rank groups for specified parallel type.
        
        Args:
            group_type: String specifying group type, e.g., "tp", "tp-dp", "pp"
        
        Returns:
            List of rank groups
        """
        # Create mask for the requested group type
        group_mask = self._create_group_mask(group_type)
        
        # Generate rank groups using orthogonal algorithm
        rank_groups = create_orthogonal_rank_groups(
            self.world_size, self.ordered_sizes, group_mask
        )
        
        # Apply rank offset if specified
        if self.rank_offset > 0:
            for group in rank_groups:
                for i in range(len(group)):
                    group[i] += self.rank_offset
        
        return rank_groups


# Backward compatibility wrappers
def generate_masked_orthogonal_rank_groups(*args, **kwargs):
    return create_orthogonal_rank_groups(*args, **kwargs)


class RankGenerator(DistributedRankGenerator):
    def get_mask(self, order: str, token: str):
        """Backward compatibility method for get_mask."""
        return self._create_group_mask(token)
    
    def get_ranks(self, token):
        """Backward compatibility method for get_ranks."""
        return self.generate_rank_groups(token)