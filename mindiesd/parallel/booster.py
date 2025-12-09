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

from typing import Any
from torch.nn import Module
from .config import ParallelConfig
from .initialize.initialize import initialize
from .sharder.sharder import ModelSharder
from .fsdp.fsdp_wrapper import apply_fsdp


class Booster:
    def __init__(
        self,
        model: Module,
        parallel_config: ParallelConfig,
        parallel_policy: Any
    ) -> None:
        super().__init__()
        self.model = model
        self.parallel_config = parallel_config
        self.parallel_policy = parallel_policy

    def boost(
        self,
        launcher: Any
    ) -> Module:
        # 初始化分布式环境，生成通信组
        initialize(launcher, self.parallel_config)
        
        # 转换模型
        sharder = ModelSharder(self.model, self.parallel_policy, self.parallel_config)
        self.model = sharder.shard()

        # apply_fsdp(self.model, self.parallel_policy)
        return self.model



