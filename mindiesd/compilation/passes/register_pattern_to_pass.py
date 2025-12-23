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

from abc import ABC, abstractmethod
from .pattern_match_pass import PatternMatchPass
from typing import Union, Type
from collections.abc import Iterable


class PatternBase(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    def name(self):
        return self.name

    @abstractmethod
    def inputs(self):
        raise NotImplementedError(
            f"Pass must implement the 'pattern' method!"
        )

    @abstractmethod
    def pattern(self, *args, **kwargs):
        raise NotImplementedError(
            f"Pass must implement the 'pattern' method!"
        )

    @abstractmethod
    def replacement(self, *args, **kwargs):
        raise NotImplementedError(
            f"Pass must implement the 'replacement' method!"
        )


patterns = PatternMatchPass()


def register_pattern_to_pass(
    pattern_or_patterns : Union[PatternBase, Type[PatternBase],
        Iterable[Union[PatternBase, Type[PatternBase]]]
    ]) -> None:

    def _to_instance(item: Union[PatternBase, Type[PatternBase]]) -> PatternBase:
        if isinstance(item, PatternBase):
            return item  # 已是实例，直接返回
        elif isinstance(item, type) and issubclass(item, PatternBase):
            return item()  # 是类，自动实例化（若需传参可扩展为 item(*args, **kwargs)）
        else:
            raise TypeError(f"不支持的元素类型：{type(item)}，需为 PatternBase 实例或子类")

    if isinstance(pattern_or_patterns, (PatternBase, type)):
        pattern_objs = [_to_instance(pattern_or_patterns)]
    elif isinstance(pattern_or_patterns, (list, tuple)):
        pattern_objs = [_to_instance(item) for item in pattern_or_patterns]
    else:
        raise TypeError(f"输入类型不支持！当前类型：{type(pattern_or_patterns)}")

    for pattern in pattern_objs:
        name = pattern.name
        patterns.register_pattern(name, pattern.pattern, pattern.replacement, pattern.inputs())
