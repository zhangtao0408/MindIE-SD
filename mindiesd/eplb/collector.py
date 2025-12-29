#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import torch
from torch import nn
import threading
import torch_npu


class ExpertLoadCollector(nn.Module):
    def __init__(self, routed_expert_num, lb_interval: int = 1) -> None:
        super().__init__()
        self.routed_expert_num = routed_expert_num
        self.register_buffer('expert_load', torch.zeros(self.routed_expert_num, dtype=torch.long))
        self.register_buffer('expert_buffer', torch.zeros(self.routed_expert_num, dtype=torch.long))
        self.experts_load_cpu = torch.zeros(self.routed_expert_num, dtype=torch.long).pin_memory()
        self.buffer_lock = threading.Lock()

        self.lb_interval = lb_interval
        self.emitter = None

    def get_expert_load(self):
        with self.buffer_lock:
            self.expert_load.copy_(self.expert_buffer)
            self.reset()
        self.experts_load_cpu.copy_(self.expert_load)
        return self.experts_load_cpu

    def online_collect(self, indices_expert: torch.Tensor):
        expanded_buffer = torch_npu.npu_moe_compute_expert_tokens(indices_expert, self.routed_expert_num)
        with self.buffer_lock:
            self.expert_buffer.add_(expanded_buffer)
        
        if self.emitter:
            self.emitter.profile_emit_task()

    def reset(self):
        self.expert_buffer.zero_()