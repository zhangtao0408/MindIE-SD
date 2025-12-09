#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from .attr import get_nested_attr, set_nested_attr
from .context_parallel_utils import (
    ContextParallelInput,
    ContextParallelOutput,
    ContextParallelModelPlan,
    EquipartitionSharder,
    split_context_parallel_input,
    gather_context_parallel_output,
    split_context_parallel_inputs,
    gather_context_parallel_outputs
)
from .double_stream import get_double_stream
from .rank_generator import RankGenerator

__all__ = [
    "get_nested_attr",
    "set_nested_attr",
    "get_double_stream",
    "RankGenerator",
    "ContextParallelInput",
    "ContextParallelOutput",
    "ContextParallelModelPlan",
    "EquipartitionSharder",
    "split_context_parallel_input",
    "gather_context_parallel_output",
    "split_context_parallel_inputs",
    "gather_context_parallel_outputs"
]