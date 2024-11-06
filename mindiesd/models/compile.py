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
# limitations under the License.

import torch
import torch.nn as nn
from .registry import registry
from ..utils.logs.logging import logger


def compile_model(module: nn.Module, cfg=None):
    """
    功能描述: 模型优化接口
    输入: module, torch.nn类型
          cfg, dict类型, 默认为None
    输出: 编译完成的module
    """
    for key, compile_func in registry.get_all():
        if key in cfg and cfg.get(key):
            logger.debug("do %s", key)
            module = compile_func(module, cfg)
    return module