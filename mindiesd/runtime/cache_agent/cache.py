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

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class CacheConfig:
    method: str
    blocks_count: int
    steps_count: int
    step_start: int = 0
    step_interval: int = 10000
    step_end: int = 10000
    block_start: int = 0
    block_end: int = 10000


class CacheBase(ABC):
    def __init__(self, config: CacheConfig):
        super().__init__()
        self._config = config
        self._cur_step = 0
        self._cur_block = 0
    
    
    def apply(self, func: callable, *args, **kwargs):
        res = self.apply_imp(func, *args, **kwargs)
        self._counter()  # 内部计数
        return res

    @abstractmethod
    def apply_imp(self, func: callable, *args, **kwargs):
        pass

    @abstractmethod
    def _release(self):
        pass

    def _counter(self):
        self._cur_block += 1  # 内部计数+1
        if self._cur_block == self._config.blocks_count:
            self._cur_step += 1  # 满足blocks_count时，step+1
            self._cur_block = 0
            if self._cur_step == self._config.steps_count:
                self._cur_step = 0  # 满足到step_count的时候清0，并清空内存
                self._release()