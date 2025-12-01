#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os
import json
import inspect
from typing import Dict, Tuple
from .utils import logger, ParametersInvalid
from .utils import file_utils


class ConfigMixin:
    config_name = None

    @classmethod
    def load_config(cls, model_path, **kwargs) -> Tuple[Dict, Dict]:
        if cls.config_name is None:
            logger.error("config_name is not defined.")
            raise ValueError("config_name is not defined.")

        if model_path is None:
            logger.error("model_path must not be None")
            raise ValueError("model_path must not be None")

        model_path = os.path.abspath(model_path)
        config_path = os.path.join(model_path, cls.config_name)
        if not (os.path.exists(config_path) and os.path.isfile(config_path)):
            logger.error("%s is not found in %s!", cls.config_name, model_path)
            raise ValueError("%s is not found in %s!" % (cls.config_name, model_path))

        config_dict = _load_json_dict(config_path)

        # Get all required parameters
        all_parameters = inspect.signature(cls.__init__).parameters

        init_keys = set(dict(all_parameters))
        init_keys.discard("self")
        init_keys.discard('kwargs')

        init_dict = {}
        for key in init_keys:
            # If key in config, use config
            if key in config_dict:
                init_dict[key] = config_dict.pop(key)
            # If key in kwargs, use kwargs, this may rewrite config_dict
            if key in kwargs:
                init_dict[key] = kwargs.pop(key)
        in_keys = set(init_dict.keys())
        if len(init_keys - in_keys) > 0:
            logger.warning("%s was not found in config and kwargs! Use default values.", init_keys - in_keys)
        return init_dict, config_dict


def _load_json_dict(config_path):
    with open(config_path, "r", encoding="utf-8") as reader:
        data = reader.read()
    return json.loads(data, strict=False)