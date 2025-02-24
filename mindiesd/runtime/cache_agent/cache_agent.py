#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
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

from .cache import CacheConfig
from .attention_cache import AttentionCache
from .dit_block_cache import DiTBlockCache
from ...utils.exception import ConfigError, ParametersInvalid


CACHE_METHOD = {
    "attention_cache": AttentionCache,
    "dit_block_cache": DiTBlockCache
}


class CacheAgent:
    def __init__(self, config: CacheConfig):
        self._config = config
        self._check_config()

        self._cache_method = CACHE_METHOD.get(self._config.method)(self._config)
    
    def apply(self, function: callable, *args, **kwargs):
        if not callable(function):
            raise ParametersInvalid("Input function must be callable.")
        return self._cache_method.apply(function, *args, **kwargs)

    def _check_config(self):
        if self._config.method not in CACHE_METHOD.keys():
            raise ConfigError(f"Method '{self._config.method}' is not supported, "
                              f"support list is {CACHE_METHOD.keys()}.")
        
        if self._config.blocks_count <= 0:
            raise ConfigError(f"The 'blocks_count' in config must > 0, but got {self._config.blocks_count}.")
        if self._config.steps_count <= 0:
            raise ConfigError(f"The 'steps_count' in config must > 0, but got {self._config.steps_count}.")
        
        if self._config.step_start < 0:
            raise ConfigError(f"The 'step_start' in config must >= 0, but got {self._config.step_start}.")
        if self._config.step_interval <= 0:
            raise ConfigError(f"The 'step_interval' in config must > 0, but got {self._config.step_interval}.")
        if self._config.block_start < 0:
            raise ConfigError(f"The 'block_start' in config must >= 0, but got {self._config.block_start}.")

        if self._config.step_end < self._config.step_start:
            raise ConfigError(f"The 'step_end' must >= 'step_start', "
                f"but got {self._config.step_end} and {self._config.step_start}.")
        if self._config.block_end < self._config.block_start:
            raise ConfigError(f"The 'block_end' must >= 'block_start', "
                f"but got {self._config.block_end} and {self._config.block_start}.")