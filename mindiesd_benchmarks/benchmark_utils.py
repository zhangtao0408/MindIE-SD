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

import os
import sys
from dataclasses import dataclass, field
from enum import Enum, auto

import torch
import torch_npu
from mindiesd.utils.logs.logging import logger

sys.path.append(os.path.dirname(__file__))

DEFAULT_MASTER_PORT = 2002


def get_current_task():
    global ActiveTasks
    return ActiveTasks


def str_to_dtype(dtype: str):
    if dtype == "float16" or dtype == "fp16":
        return torch.float16
    elif dtype == "bfloat16" or dtype == "bf16":
        return torch.bfloat16
    elif dtype == "int8":
        return torch.int8
    else:
        raise ValueError(f'unsupported dtype "{dtype}", will skip this task.')


class BenchmarkMode(Enum):
    SKIP = "SKIP"
    PERFORMANCE = "PERFORMANCE"
    ACCURACY = "ACCURACY"
    PERFORMANCE_ACCURACY = "PERFORMANCE_ACCURACY"


@dataclass
class Benchmark:
    mode: BenchmarkMode = BenchmarkMode.SKIP
    record_profile: bool = False
    profile_path: str = ""
    profiler_level: str = "Level0"
    record_time: bool = False


class Range(Enum):
    NONE = "NONE"
    ALL = "ALL"
    TEXT_ENCODER = "TEXT_ENCODER"
    TRANSFORMER = "TRANSFORMER"
    VAE = "VAE"


@dataclass
class Results:
    elapsed_time_list: list[float] = field(default_factory=list)


ActiveTasks = []
TaskList = []
OperationInitList = {}
