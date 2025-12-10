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

from ..config import ParallelConfig

RUNTIME_STATE = None


class RuntimeState:
    def __init__(self, parallel_config: ParallelConfig):
        self.parallel_config = parallel_config


def is_runtime_state_initialized():
    global RUNTIME_STATE
    return RUNTIME_STATE is not None


def initialize_runtime_state(parallel_config: ParallelConfig):
    if not is_runtime_state_initialized():
        global RUNTIME_STATE

        RUNTIME_STATE = RuntimeState(parallel_config)


def get_parallel_config():
    return RUNTIME_STATE.parallel_config