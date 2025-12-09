# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

#!/usr/bin/env python
# coding=utf-8

from typing import Dict, Union

import torch.nn as nn

from mindiesd.models import LlamaDecoderLayer
from mindiesd.parallel import (
    Booster,
    Launcher,
    ModulePolicyDescription,
    ParallelConfig,
    Policy,
    SubModuleReplacementDescription
)
from mindiesd.parallel.layers import Linear1D_Col, Linear1D_Row


class CustomPolicy(Policy):
    def module_policy(self) -> Dict[Union[str, nn.Module], ModulePolicyDescription]:
        policy[LlamaDecoderLayer] = ModulePolicyDescription(
            attribute_replacement=decoder_attribute_replacement,
            sub_module_replacement=[
                SubModuleReplacementDescription(
                    suffix="self_attn.q_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.k_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.v_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.o_proj",
                    target_module=Linear1D_Row,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.gate_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.up_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.down_proj",
                    target_module=Linear1D_Row,
                    kwargs=dict(
                        seq_parallel_mode=sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=use_zbv,
                    ),
                ),
            ],
        )
        return policy


parallel_config = ParallelConfig(tp_degree=2)
parallel_policy = CustomPolicy()
boost = Booster(model, parallel_config, parallel_policy)
model = boost.booster(model, Launcher.torchrun)