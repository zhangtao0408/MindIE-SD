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
    def __init__(self):
        super().__init__()
        # 示例配置，实际使用时应根据需要调整
        self.sp_mode = False
        self.use_zbv = False
        self.shard_config = type('ShardConfig', (), {'fp8_communication': False})()
        self.decoder_attribute_replacement = {}

    def module_policy(self) -> Dict[Union[str, nn.Module], ModulePolicyDescription]:
        policy = {}
        policy[LlamaDecoderLayer] = ModulePolicyDescription(
            attribute_replacement=self.decoder_attribute_replacement,
            sub_module_replacement=[
                SubModuleReplacementDescription(
                    suffix="self_attn.q_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.k_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.v_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="self_attn.o_proj",
                    target_module=Linear1D_Row,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.gate_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.up_proj",
                    target_module=Linear1D_Col,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                ),
                SubModuleReplacementDescription(
                    suffix="mlp.down_proj",
                    target_module=Linear1D_Row,
                    kwargs=dict(
                        seq_parallel_mode=self.sp_mode,
                        fp8_communication=self.shard_config.fp8_communication,
                        use_zbv=self.use_zbv
                    )
                )
            ],
        )
        return policy


# 示例用法
def example_usage():
    # 假设我们有一个模型实例
    model = nn.Module()
    
    # 初始化并行配置
    parallel_config = ParallelConfig(tp_degree=2)
    
    # 创建并行策略
    parallel_policy = CustomPolicy()
    
    # 创建Booster实例
    boost = Booster(
        model=model,
        parallel_config=parallel_config,
        parallel_policy=parallel_policy
    )
    
    # 执行模型并行化
    model = boost.boost(Launcher.torchrun)
    
    return model


# 主函数示例
if __name__ == "__main__":
    model = example_usage()
    print("模型并行化完成")