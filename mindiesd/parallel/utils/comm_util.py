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

import torch
from typing import Any, Dict, List, Tuple, Union


class TensorMetadata:
    """
    Simple metadata container for tensors.
    """
    def __init__(self, dev_type: str, dtype: torch.dtype, size: torch.Size):
        self.dev_type = dev_type
        self.dtype = dtype
        self.size = size


def split_tensor_dict(
    tensor_dict: Dict[str, Union[torch.Tensor, Any]], parent_key: str = ""
) -> Tuple[List[Tuple[str, Any]], List[torch.Tensor]]:
    """Split tensor dictionary into metadata and tensors using a unique algorithm.
    
    This implementation uses a hybrid approach combining dictionary comprehensions
    and generator expressions for efficient processing.
    
    Args:
        tensor_dict: Dictionary containing tensors and other values
        parent_key: Optional parent key prefix for nested dictionaries
        
    Returns:
        Tuple containing:
        - List of (key_path, metadata) tuples for tensors
        - List of actual tensors extracted from the dictionary
    """
    def process_item(key_path: str, item: Any):
        """Recursive helper function using generators for lazy evaluation."""
        if isinstance(item, torch.Tensor):
            # Extract tensor metadata
            dev_type = item.device.type
            meta = TensorMetadata(dev_type, item.dtype, item.size())
            yield (key_path, meta), item
        elif isinstance(item, dict):
            # Validate keys in nested dict
            for nested_key in item:
                if "." in nested_key:
                    raise ValueError(
                        f"Nested key '{nested_key}' contains '.', which is reserved as a separator."
                    )
            # Process nested dictionary items
            for nested_key, nested_item in item.items():
                full_key = f"{key_path}.{nested_key}" if key_path else nested_key
                yield from process_item(full_key, nested_item)
        # Non-tensor, non-dict items are skipped for metadata
    
    # Validate top-level keys
    for key in tensor_dict:
        if "." in key:
            raise ValueError(
                f"Top-level key '{key}' contains '.', which is reserved as a separator."
            )
    
    # Use generator to collect results efficiently
    metadata_items = []
    tensors = []
    
    for meta_entry, tensor in process_item(parent_key, tensor_dict):
        metadata_items.append(meta_entry)
        tensors.append(tensor)
    
    return metadata_items, tensors


def update_nested_dict(target_dict: Dict, flat_key: str, value: Any) -> None:
    """Update nested dictionary using a path-based approach with unique error handling.
    
    This implementation uses a different algorithm that validates each step
    and provides detailed error information.
    
    Args:
        target_dict: Dictionary to update
        flat_key: Dot-separated key path (e.g., "a.b.c")
        value: Value to set at the specified path
    """
    if not isinstance(target_dict, dict):
        raise TypeError(f"target_dict must be a dictionary, got {type(target_dict).__name__}")
    
    if not flat_key:
        raise ValueError("flat_key cannot be empty")
    
    # Split key path and validate
    key_parts = flat_key.split(".")
    if not key_parts:
        raise ValueError("flat_key must contain at least one key")
    
    # Traverse to the parent of the target key
    current = target_dict
    for i, key_part in enumerate(key_parts[:-1]):
        if key_part not in current:
            # Create nested dict if it doesn't exist
            current[key_part] = {}
        elif not isinstance(current[key_part], dict):
            raise TypeError(
                f"Path segment '{'.'.join(key_parts[:i+1])}' points to a {type(current[key_part]).__name__}, "
                f"expected a dictionary"
            )
        current = current[key_part]
    
    # Set the final value
    final_key = key_parts[-1]
    current[final_key] = value