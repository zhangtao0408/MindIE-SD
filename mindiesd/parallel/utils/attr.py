def _parse_attr_access(attr_str):
    """
    Parse attribute access string into a list of access steps.
    Each step is either a string (attribute name) or an integer (list index).
    
    Example: "layers[0].weight" -> ["layers", 0, "weight"]
    """
    steps = []
    current = ""
    i = 0
    n = len(attr_str)
    
    while i < n:
        char = attr_str[i]
        
        if char == '.':
            if current:
                steps.append(current)
                current = ""
            i += 1
        elif char == '[':
            if current:
                steps.append(current)
                current = ""
            i += 1  # Skip '['
            # Parse index
            index_str = ""
            while i < n and attr_str[i] != ']':
                index_str += attr_str[i]
                i += 1
            steps.append(int(index_str))
            i += 1  # Skip ']'
        else:
            current += char
            i += 1
    
    if current:
        steps.append(current)
    
    return steps


def _access_nested_obj(obj, steps):
    """
    Access nested object using parsed steps.
    """
    current = obj
    for step in steps:
        if isinstance(step, int):
            current = current[step]
        else:
            current = getattr(current, step)
    return current


def _set_nested_obj(obj, steps, value):
    """
    Set nested object value using parsed steps.
    """
    current = obj
    # Traverse to parent object
    for step in steps[:-1]:
        if isinstance(step, int):
            current = current[step]
        else:
            current = getattr(current, step)
    
    # Set the value
    last_step = steps[-1]
    if isinstance(last_step, int):
        current[last_step] = value
    else:
        setattr(current, last_step, value)


def has_nested_attr(obj, attr: str):
    r"""
    Check whether the object has the multi sublevel attr

    Args:
        obj (object): The object to check
        attr (str): The multi level attr to check
    """
    steps = _parse_attr_access(attr)
    current = obj
    
    for step in steps:
        try:
            if isinstance(step, int):
                current = current[step]
            else:
                current = getattr(current, step)
        except (AttributeError, IndexError, TypeError):
            return False
    
    return True


def get_nested_attr(obj, attr: str, ignore: bool = False):
    r"""
    Get the object's multi sublevel attr

    Args:
        obj (object): The object to get attribute from
        attr (str): The multi level attr to get
        ignore (bool): Whether to ignore when the attr doesn't exist
    """
    steps = _parse_attr_access(attr)
    current = obj
    
    for step in steps:
        try:
            if isinstance(step, int):
                current = current[step]
            else:
                current = getattr(current, step)
        except (AttributeError, IndexError, TypeError):
            if ignore:
                return None
            raise AttributeError(f"Object {obj.__class__.__name__} has no attribute {attr}")
    
    return current


def set_nested_attr(obj, attr: str, value, ignore: bool = False):
    r"""
    Set the object's multi sublevel attr to value, if ignore, ignore when it doesn't exist

    Args:
        obj (object): The object to set
        attr (str): The multi level attr to set
        value (Any): The value to set
        ignore (bool): Whether to ignore when the attr doesn't exist
    """
    steps = _parse_attr_access(attr)
    current = obj
    
    for step in steps[:-1]:
        try:
            if isinstance(step, int):
                current = current[step]
            else:
                current = getattr(current, step)
        except (AttributeError, IndexError, TypeError):
            if ignore:
                return
            raise AttributeError(f"Object {obj.__class__.__name__} has no attribute {attr}")
    
    try:
        last_step = steps[-1]
        if isinstance(last_step, int):
            current[last_step] = value
        else:
            setattr(current, last_step, value)
    except (AttributeError, IndexError, TypeError):
        if ignore:
            return
        raise AttributeError(f"Object {obj.__class__.__name__} has no attribute {attr}")

# 保留原有函数名的兼容性包装
def hasattr_(obj, attr: str):
    return has_nested_attr(obj, attr)


def getattr_(obj, attr: str, ignore: bool = False):
    return get_nested_attr(obj, attr, ignore)


def setattr_(obj, attr: str, value, ignore: bool = False):
    set_nested_attr(obj, attr, value, ignore)


def get_obj_list_element(obj, attr: str):
    steps = _parse_attr_access(attr)
    return _access_nested_obj(obj, steps)


def set_obj_list_element(obj, attr: str, value):
    steps = _parse_attr_access(attr)
    _set_nested_obj(obj, steps, value)