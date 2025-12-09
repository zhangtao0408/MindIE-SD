def split_tensor_dict(
    tensor_dict: Dict[str, Union[torch.Tensor, Any]], parent_key: str = ""
) -> Tuple[List[Tuple[str, Any]], List[torch.Tensor]]:
    """Split the tensor dictionary into two parts:
    1. A list of (key, value) pairs. If the value is a tensor, it is replaced
         by its metadata.
    2. A list of tensors.

    If the Tensor is nested under `tensor_dict["key1"]["key2"]`, the key of its
    metadata will be "key1.key2".
    """
    # Initialize result lists
    metadata = []
    tensors = []
    
    # Process each key-value pair
    for key, val in tensor_dict.items():
        # Validate key format
        if "." in key:
            raise AssertionError(
                f"Key '{key}' contains '.', which is used as a separator for nested entries. "
                "Please avoid using dots in dictionary keys."
            )
        
        # Construct full key path
        full_key_path = f"{parent_key}.{key}" if parent_key else key
        
        if isinstance(val, torch.Tensor):
            # Handle tensor values: create metadata and add to collections
            dev_type = val.device.type
            metadata_entry = TensorMetadata(dev_type, val.dtype, val.size())
            metadata.append((full_key_path, metadata_entry))
            tensors.append(val)
        elif isinstance(val, dict):
            # Handle nested dictionaries recursively
            if val:
                # Process non-empty nested dict
                nested_meta, nested_tensors = split_tensor_dict(val, full_key_path)
                metadata.extend(nested_meta)
                tensors.extend(nested_tensors)
            else:
                # Preserve empty dict in metadata
                metadata.append((full_key_path, val))
        else:
            # Add non-tensor, non-dict values directly to metadata
            metadata.append((full_key_path, val))
    
    return metadata, tensors


def update_nested_dict(target_dict: Dict, flat_key: str, value: Any) -> None:
    """Update a nested dictionary with a flattened key and value.
    
    Args:
        target_dict: The nested dictionary to update.
        flat_key: The flattened key using dots as separators, e.g., "key1.key2.key3".
        value: The value to set at the specified key path.
    """
    # Parse the flat key into components
    key_components = flat_key.split(".")
    
    # Traverse the dictionary to the parent of the target key
    current_level = target_dict
    for key in key_components[:-1]:
        # Create nested dict if it doesn't exist
        if key not in current_level:
            current_level[key] = {}
        # Move to next level
        current_level = current_level[key]
    
    # Set the value at the final key
    final_key = key_components[-1]
    current_level[final_key] = value

# 保留原有函数名的兼容性包装
def _split_tensor_dict(*args, **kwargs):
    return split_tensor_dict(*args, **kwargs)

def _update_nested_dict(*args, **kwargs):
    update_nested_dict(*args, **kwargs)