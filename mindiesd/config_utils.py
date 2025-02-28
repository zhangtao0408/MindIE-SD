#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0 
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

import os
import json
import inspect
from typing import Dict, Tuple
from .utils import logger, ParametersInvalid
from .utils import file_utils


class ConfigMixin:
    r"""
    The `ConfigMixin` class is used to load the configuration from the file named `config_name`.

    Args:
        config_name (str): The name of the configuration file.
        model_path (str): The path to the configuration directory.
        **kwargs: Additional keyword arguments for the configuration.
    """
    config_name = None

    @classmethod
    def load_config(cls, model_path, **kwargs) -> Tuple[Dict, Dict]:
        r"""
        The class method is used to load the configuration from the file named `config_name`.

        Args:
            model_path (str): The path to the configuration directory.
            **kwargs: Additional keyword arguments for the configuration.

        Returns:
            Tuple[Dict, Dict]: A tuple containing the initialized dictionary and
                the extra configuration dictionary.
        """
        if cls.config_name is None:
            raise ParametersInvalid("Attr config_name is none.")

        model_path = file_utils.standardize_path(model_path)
        file_utils.check_dir_safety(model_path, permission_mode=file_utils.MODELDATA_DIR_PERMISSION)
        config_path = os.path.join(model_path, cls.config_name)
        config_dict = _load_json_dict(config_path)

        # get all required parameters
        all_parameters = inspect.signature(cls.__init__).parameters

        init_keys = set(dict(all_parameters))
        init_keys.remove("self")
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
            logger.warning("%s cannot be found in config and kwargs! Please use default values.", init_keys - in_keys)
        return init_dict, config_dict

    def _init(self, value):
        init_signature = inspect.signature(self.__init__)
        parameters = init_signature.parameters
        for param_name, _ in parameters.items():
            if param_name != 'self':
                setattr(self, param_name, value[param_name])  


def _load_json_dict(config_path):
    with file_utils.safe_open(config_path, "r", encoding="utf-8", 
                              permission_mode=file_utils.CONFIG_FILE_PERMISSION) as reader:
        data = reader.read()
    return json.loads(data, strict=False)