def split_tensor_dict(
    tensor_dict: Dict[str, Union[torch.Tensor, Any]], parent_key: str = ""
) -> Tuple[List[Tuple[str, Any]], List[torch.Tensor]]:
    """Split the tensor dictionary into two parts using iterative depth-first traversal:
    1. A list of (key, value) pairs. If the value is a tensor, it is replaced
         by its metadata.
    2. A list of tensors.

    If the Tensor is nested under `tensor_dict["key1"]["key2"]`, the key of its
    metadata will be "key1.key2".
    """
    metadata_items = []
    tensor_list = []
    
    # Use iterative DFS instead of recursion
    stack = [(tensor_dict, parent_key)]
    
    while stack:
        current_dict, current_prefix = stack.pop()
        
        for key, value in current_dict.items():
            # Validate key format first
            if "." in key:
                raise ValueError(
                    f"Key '{key}' contains '.', which is reserved as a separator. "
                    "Please use keys without dots."
                )
            
            # Build full key path
            full_key = f"{current_prefix}.{key}" if current_prefix else key
            
            if isinstance(value, torch.Tensor):
                # Process tensor: create metadata and add to collections
                device_type = value.device.type
                metadata = TensorMetadata(device_type, value.dtype, value.size())
                metadata_items.append((full_key, metadata))
                tensor_list.append(value)
            elif isinstance(value, dict):
                # Process nested dictionary: add to stack for iterative processing
                if value:  # Only process non-empty dicts
                    stack.append((value, full_key))
                else:  # Preserve empty dicts in metadata
                    metadata_items.append((full_key, value))
            else:
                # Non-tensor, non-dict values are added to metadata
                metadata_items.append((full_key, value))
    
    return metadata_items, tensor_list


def update_nested_dict(target_dict: Dict, flat_key: str, value: Any) -> None:
    """Update a nested dictionary with a flattened key and value using a different traversal approach.
    
    Args:
        target_dict: The nested dictionary to update.
        flat_key: The flattened key using dots as separators, e.g., "key1.key2.key3".
        value: The value to set at the specified key path.
    """
    from collections import deque
    
    # Handle empty key case
    if not flat_key:
        raise ValueError("Flat key cannot be empty")
    
    # Parse key components
    keys = deque(flat_key.split("."))
    
    # Traverse to the target location
    current = target_dict
    
    # Process all keys except the last one to create nested dictionaries
    while len(keys) > 1:
        key = keys.popleft()
        
        # Create nested dict if it doesn't exist or isn't a dict
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        
        current = current[key]
    
    # Set the final value
    final_key = keys.popleft()
    current[final_key] = value

# 保留原有函数名的兼容性包装
def _split_tensor_dict(*args, **kwargs):
    return split_tensor_dict(*args, **kwargs)

def _update_nested_dict(*args, **kwargs):
    update_nested_dict(*args, **kwargs)