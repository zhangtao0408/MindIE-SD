import os
import json
import inspect
import logging

logger = logging.getLogger(__name__) # init python log

class ConfigMixin:
    config_name = None
    
    @classmethod
    def load_config(cls, model_path, **kwargs):
        if cls.config_name is None:
            raise ValueError("config_name is not defined.")
        
        config_path = os.path.join(model_path, cls.config_name)
        if not (os.path.exists(config_path) and os.path.isfile(config_path)):
            raise ValueError(f"'{cls.config_name}' is not found in '{model_path}'!")

        config_dict = _load_json_dict(config_path)

        # get all required parameters
        all_parameters = inspect.signature(cls.__init__).parameters

        init_keys = set(dict(all_parameters))
        init_keys.remove("self") # __init__(self, a, b, c, **kwargs)
        if 'kwargs' in init_keys:
            init_keys.remove('kwargs')

        init_dict = {}
        for key in init_keys:
            # if key in config, use config
            if key in config_dict:
                init_dict[key] = config_dict.pop(key)
            # if key in kwargs, use kwargs, this may rewrite config_dict
            if key in kwargs:
                init_dict[key] = kwargs.pop(key)
        in_keys = set(init_dict.keys())
        if len(init_keys - in_keys) > 0:
            logger.warning(f"{init_keys - in_keys} was not found in config and kwargs! Use default values.")
        return init_dict, config_dict


def _load_json_dict(config_path):
    with open(config_path, "r", encoding="utf-8") as reader:
        data = reader.read()
    return json.loads(data)