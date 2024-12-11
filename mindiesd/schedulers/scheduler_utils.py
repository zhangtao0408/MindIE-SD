#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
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
# limitations under the License.


import logging
from ..config_utils import ConfigMixin

SCHEDULER_CONFIG_NAME = "scheduler_config.json"

logger = logging.getLogger(__name__)  # init python log


class DiffusionScheduler(ConfigMixin):
    r"""
    Base class for all scheduler.
    The `DiffusionScheduler` class  mainly provides `from_config` method to 
    load configuration and initialize the scheduler.

    Args:
        model_path (str): The path to the scehdule config file.
        **kwargs: Additional keyword arguments for the scheduler.
    """
    config_name = SCHEDULER_CONFIG_NAME

    def __init__(self):
        super().__init__()

    @classmethod
    def from_config(cls, model_path, **kwargs):
        r"""
        The method is used to load the configuration and initialize the scheduler.

        Args:
            model_path (str): The path to the scheduler configuration file.
            **kwargs: Additional keyword arguments for the scheduler.

        Returns:
            DiffusionScheduler: The initialized scheduler.
        """
        init_dict, config_dict = cls.load_config(model_path, **kwargs)
        return cls(**init_dict, **kwargs)