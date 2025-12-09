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

from typing import Any, List


def _parse_attr_access(attr_str: str) -> List:
    """
    Parse attribute access string into a list of access steps using recursive descent parsing.
    Each step is either a string (attribute name) or an integer (list index).
    
    Example: "layers[0].weight" -> ["layers", 0, "weight"]
    """
    steps: List = []
    i = 0
    n = len(attr_str)
    
    def parse_identifier():
        nonlocal i
        start = i
        # Parse identifier: [a-zA-Z_][a-zA-Z0-9_]*
        if i < n and (attr_str[i].isalpha() or attr_str[i] == '_'):
            i += 1
            while i < n and (attr_str[i].isalnum() or attr_str[i] == '_'):
                i += 1
            return attr_str[start:i]
        return None
    
    def parse_index():
        nonlocal i
        if i < n and attr_str[i] == '[':
            i += 1
            start = i
            # Parse integer: [0-9]+
            while i < n and attr_str[i].isdigit():
                i += 1
            if i < n and attr_str[i] == ']':
                index = int(attr_str[start:i])
                i += 1
                return index
        return None
    
    # Main parsing loop
    while i < n:
        # Try to parse identifier first
        ident = parse_identifier()
        if ident:
            steps.append(ident)
        else:
            # Try to parse index
            idx = parse_index()
            if idx is not None:
                steps.append(idx)
            else:
                # Must be a dot separator
                if i < n and attr_str[i] == '.':
                    i += 1
                else:
                    # Invalid character, stop parsing
                    break
    
    return steps


def _access_nested_obj(obj, steps: List) -> Any:
    """
    Access nested object using parsed steps with functional programming approach.
    """
    from functools import reduce
    
    def access_step(current, step) -> Any:
        if isinstance(step, int):
            return current[step]
        else:
            return getattr(current, step)
    
    try:
        return reduce(access_step, steps, obj)
    except (AttributeError, IndexError, TypeError) as e:
        raise RuntimeError(f"Failed to access nested attribute: {steps}") from e



def _set_nested_obj(obj, steps: List, value: Any) -> None:
    """
    Set nested object value using parsed steps with a different traversal approach.
    """
    if not steps:
        return
    
    # Traverse to parent
    parent = obj
    path = []
    
    for i, step in enumerate(steps[:-1]):
        path.append(step)
        try:
            if isinstance(step, int):
                parent = parent[step]
            else:
                parent = getattr(parent, step)
        except (AttributeError, IndexError, TypeError) as e:
            raise RuntimeError(f"Failed to traverse path: {path}") from e
    
    # Set the final value
    last_step = steps[-1]
    try:
        if isinstance(last_step, int):
            parent[last_step] = value
        else:
            setattr(parent, last_step, value)
    except (AttributeError, IndexError, TypeError) as e:
        raise RuntimeError(f"Failed to set final step: {last_step}") from e


def has_nested_attr(obj, attr: str) -> bool:
    r"""
    Check whether the object has the multi sublevel attr using a defensive checking approach.

    Args:
        obj (object): The object to check
        attr (str): The multi level attr to check
    """
    steps: List = _parse_attr_access(attr)
    current = obj
    
    for i, step in enumerate(steps):
        try:
            if isinstance(step, int):
                # Check if current object supports indexing
                if not (hasattr(current, '__getitem__') and hasattr(current, '__len__')):
                    return False
                # Check if index is within bounds
                if step < 0 or step >= len(current):
                    return False
                current = current[step]
            else:
                # Check if attribute exists
                if not hasattr(current, step):
                    return False
                current = getattr(current, step)
        except (TypeError, AttributeError, IndexError):
            return False
    
    return True


def get_nested_attr(obj, attr: str, ignore: bool = False) -> Any:
    r"""
    Get the object's multi sublevel attr with advanced error handling.

    Args:
        obj (object): The object to get attribute from
        attr (str): The multi level attr to get
        ignore (bool): Whether to ignore when the attr doesn't exist
    """
    steps: List = _parse_attr_access(attr)
    
    def safe_get(current, step) -> Any:
        try:
            if isinstance(step, int):
                return current[step]
            else:
                return getattr(current, step)
        except (AttributeError, IndexError, TypeError) as e:
            if ignore:
                return None
            raise AttributeError(f"Failed at step {step} in {attr}") from e
    
    # Handle empty steps case
    if not steps:
        return obj
    
    result = obj
    for step in steps:
        result = safe_get(result, step)
        if result is None and ignore:
            return None
    
    return result


def set_nested_attr(obj, attr: str, value: Any, ignore: bool = False) -> None:
    r"""
    Set the object's multi sublevel attr to value with advanced error handling.

    Args:
        obj (object): The object to set
        attr (str): The multi level attr to set
        value (Any): The value to set
        ignore (bool): Whether to ignore when it doesn't exist
    """
    steps: List = _parse_attr_access(attr)
    
    # Handle empty steps case
    if not steps:
        return
    
    try:
        # Traverse to the parent of the final step
        current = obj
        for step in steps[:-1]:
            if isinstance(step, int):
                current = current[step]
            else:
                current = getattr(current, step)
        
        # Set the final value
        last_step = steps[-1]
        if isinstance(last_step, int):
            # Check if current supports item assignment
            if hasattr(current, '__setitem__'):
                current[last_step] = value
            else:
                if ignore:
                    return
                raise TypeError(f"Cannot assign to index {last_step} of {type(current).__name__}")
        else:
            # Check if current supports attribute assignment
            if hasattr(current, '__setattr__'):
                setattr(current, last_step, value)
            else:
                if ignore:
                    return
                raise TypeError(f"Cannot assign attribute {last_step} to {type(current).__name__}")
    except (AttributeError, IndexError, TypeError) as e:
        if ignore:
            return
        raise AttributeError(f"Failed to set {attr}: {e}") from e




def get_obj_list_element(obj, attr: str) -> Any:
    steps: List = _parse_attr_access(attr)
    return _access_nested_obj(obj, steps)


def set_obj_list_element(obj, attr: str, value: Any) -> None:
    steps: List = _parse_attr_access(attr)
    _set_nested_obj(obj, steps, value)