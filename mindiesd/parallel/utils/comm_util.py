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
    metadata_items: List[Tuple[str, Any]] = []
    tensor_collection = []
    
    for key, value in tensor_dict.items():
        # 使用点号作为分隔符，确保键中不包含点号
        assert "." not in key, (
            f"Key '{key}' contains '.', which is used as a separator for nested entries. "
            "Please avoid using dots in dictionary keys."
        )
        
        # 构建完整的键路径
        full_key = f"{parent_key}.{key}" if parent_key else key
        
        if isinstance(value, torch.Tensor):
            # 获取设备类型，排除设备索引
            device_type = value.device.type
            # 创建元数据条目
            metadata_items.append(
                (full_key, TensorMetadata(device_type, value.dtype, value.size()))
            )
            # 添加张量到集合
            tensor_collection.append(value)
        elif isinstance(value, dict):
            if not value:
                # 处理空字典
                metadata_items.append((full_key, value))
            else:
                # 递归处理嵌套字典
                nested_metadata, nested_tensors = split_tensor_dict(
                    value, full_key
                )
                metadata_items.extend(nested_metadata)
                tensor_collection.extend(nested_tensors)
        else:
            # 非张量和非字典值直接添加到元数据
            metadata_items.append((full_key, value))
    
    return metadata_items, tensor_collection


def update_nested_dict(target_dict: Dict, flat_key: str, value: Any) -> None:
    """Update a nested dictionary with a flattened key and value.
    
    Args:
        target_dict: The nested dictionary to update.
        flat_key: The flattened key using dots as separators, e.g., "key1.key2.key3".
        value: The value to set at the specified key path.
    """
    # 分割键路径
    key_parts = flat_key.split(".")
    current = target_dict
    
    # 遍历到最后一个键的父级
    for key_part in key_parts[:-1]:
        if key_part not in current:
            # 如果键不存在，创建新的字典
            current[key_part] = {}
        current = current[key_part]
    
    # 设置最终值
    last_key = key_parts[-1]
    current[last_key] = value

# 保留原有函数名的兼容性包装
def _split_tensor_dict(*args, **kwargs):
    return split_tensor_dict(*args, **kwargs)

def _update_nested_dict(*args, **kwargs):
    update_nested_dict(*args, **kwargs)