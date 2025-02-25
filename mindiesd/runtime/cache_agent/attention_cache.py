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

from typing import List

from .cache import CacheConfig, CacheBase
from ...utils.logs.logging import logger


class AttentionCache(CacheBase):
    def __init__(self, config: CacheConfig):
        super().__init__(config)
        self._cache = [None] * self._config.blocks_count

    def apply_imp(self, func: callable, *args, **kwargs):
        if self._config.step_start < self._cur_step <= self._config.step_end and \
            ((self._cur_step - self._config.step_start) % self._config.step_interval != 0):
            attn = self._cache[self._cur_block]
            logger.debug(f"[AttentionCache] step: {self._cur_step} block: {self._cur_block} reuse cache.")
        else:
            attn = func(*args, **kwargs)
            if self._config.step_start <= self._cur_step < self._config.step_end:  # 当在step_end之前才缓存
                self._cache[self._cur_block] = attn
                logger.debug(f"[AttentionCache] step: {self._cur_step} block: {self._cur_block} update cache.")
        return attn

    def _release(self):
        self._cache = [None] * self._config.blocks_count
        