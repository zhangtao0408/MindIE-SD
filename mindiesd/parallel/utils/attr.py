def _parse_attr_access(attr_str):
    """
    Parse attribute access string into a list of access steps.
    Each step is either a string (attribute name) or an integer (list index).
    
    Example: "layers[0].weight" -> ["layers", 0, "weight"]
    """
    import re
    
    steps = []
    # Split by dots and brackets, preserving the structure
    # Pattern matches: attr_name, [index], or .attr_name
    pattern = r'\.?([a-zA-Z_][a-zA-Z0-9_]*)|\[(\d+)\]'
    
    matches = re.finditer(pattern, attr_str)
    for match in matches:
        attr_name, index_str = match.groups()
        if attr_name:
            steps.append(attr_name)
        elif index_str:
            steps.append(int(index_str))
    
    return steps


def _access_nested_obj(obj, steps):
    """
    Access nested object using parsed steps.
    """
    result = obj
    try:
        for step in steps:
            if isinstance(step, int):
                result = result.__getitem__(step)
            else:
                result = getattr(result, step)
        return result
    except (AttributeError, IndexError, TypeError):
        raise


def _set_nested_obj(obj, steps, value):
    """
    Set nested object value using parsed steps.
    """
    # Get parent object
    parent = obj
    for step in steps[:-1]:
        if isinstance(step, int):
            parent = parent.__getitem__(step)
        else:
            parent = getattr(parent, step)
    
    # Set the final value
    last_step = steps[-1]
    if isinstance(last_step, int):
        parent.__setitem__(last_step, value)
    else:
        setattr(parent, last_step, value)


def has_nested_attr(obj, attr: str):
    r"""
    Check whether the object has the multi sublevel attr

    Args:
        obj (object): The object to check
        attr (str): The multi level attr to check
    """
    steps = _parse_attr_access(attr)
    try:
        result = obj
        for step in steps:
            if isinstance(step, int):
                result = result.__getitem__(step)
            else:
                result = getattr(result, step)
        return True
    except (AttributeError, IndexError, TypeError):
        return False


def get_nested_attr(obj, attr: str, ignore: bool = False):
    r"""
    Get the object's multi sublevel attr

    Args:
        obj (object): The object to get attribute from
        attr (str): The multi level attr to get
        ignore (bool): Whether to ignore when the attr doesn't exist
    """
    steps = _parse_attr_access(attr)
    try:
        result = obj
        for step in steps:
            if isinstance(step, int):
                result = result.__getitem__(step)
            else:
                result = getattr(result, step)
        return result
    except (AttributeError, IndexError, TypeError) as e:
        if ignore:
            return None
        raise AttributeError(f"Object {obj.__class__.__name__} has no attribute {attr}") from e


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
    try:
        # Get parent object
        parent = obj
        for step in steps[:-1]:
            if isinstance(step, int):
                parent = parent.__getitem__(step)
            else:
                parent = getattr(parent, step)
        
        # Set the final value
        last_step = steps[-1]
        if isinstance(last_step, int):
            parent.__setitem__(last_step, value)
        else:
            setattr(parent, last_step, value)
    except (AttributeError, IndexError, TypeError) as e:
        if ignore:
            return
        raise AttributeError(f"Object {obj.__class__.__name__} has no attribute {attr}") from e




def get_obj_list_element(obj, attr: str):
    steps = _parse_attr_access(attr)
    return _access_nested_obj(obj, steps)


def set_obj_list_element(obj, attr: str, value):
    steps = _parse_attr_access(attr)
    _set_nested_obj(obj, steps, value)