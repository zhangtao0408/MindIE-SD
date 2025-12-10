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

import torch
from packaging import version
import torch.distributed as dist
from loguru import logger
from ..config import ParallelConfig


PARALLEL_STATE = None


class ParallelDim:
    """Parallel dimension constants."""
    WORLD: str = "world"
    DATA: str = "dp"
    SEQUENCE: str = "sp"
    RING: str = "ring"
    TENSOR: str = "tp"
    PIPELINE: str = "pp"
    EXPERT: str = "ep"
    VAE: str = "vae"


class ParallelState:
    def __init__(self, parallel_config: ParallelConfig, launcher):
        self.parallel_config = parallel_config
        self.parallel_degrees = {
            ParallelDim.DATA: self.parallel_config.dp_degree,
            ParallelDim.TENSOR: self.parallel_config.tp_degree,
            ParallelDim.SEQUENCE: self.parallel_config.sp_degree,
            ParallelDim.PIPELINE: self.parallel_config.pp_degree,
            ParallelDim.EXPERT: self.parallel_config.ep_degree,
            ParallelDim.RING: self.parallel_config.ring_degree,
        }
        self.launcher = launcher
        self.world_size = self.launcher.get_world_size()
        self.local_rank = self.launcher.get_local_rank()
        self.validate()
        self.device_type = "npu"
        if version.parse(torch.__version__) >= version.parse("2.6"):
            from torch.distributed.device_mesh import init_device_mesh
            self.mesh = self.build_mesh()
        else:
            self.mesh = self.build_manual_mesh()

    def validate(self):
        dp, sp, tp, pp, ep, vae = (
            self.parallel_config.dp_degree,
            self.parallel_config.sp_degree,
            self.parallel_config.tp_degree,
            self.parallel_config.pp_degree,
            self.parallel_config.ep_degree,
            self.parallel_config.vae_degree,
        )
        # 验证并行度配置是否合理
        total_degree = dp * sp * tp * pp * ep * vae
        if total_degree > self.world_size:
            raise ValueError(
                f"Total parallel degree {total_degree} exceeds world size {self.world_size}"
            )

    def build_manual_mesh(self):
        # 从 parallel_config 中获取并行度
        from ..utils import RankGenerator
        from .group_coordinator import (
            DistributedGroupManager as GroupCoordinator,
            PipelineDistributedManager as PipelineGroupCoordinator,
            SequenceDistributedManager as SequenceParallelGroupCoordinator
        )

        # 用于存储多个 group_coordinator
        group_coordinators = {}
        
        # 按照并行优先级处理（当前按代码中列出顺序）
        rank_generator = RankGenerator(
            self.parallel_config.tp_degree,
            self.parallel_config.sp_degree,
            self.parallel_config.pp_degree,
            self.parallel_config.cfg_degree,
            self.parallel_config.dp_degree
        )

        # 并行维度名称列表
        parallel_dim_names = [
            ParallelDim.DATA,
            ParallelDim.RING,
            ParallelDim.SEQUENCE,
            ParallelDim.TENSOR,
            ParallelDim.PIPELINE,
            ParallelDim.EXPERT
        ]

        world_ranks = list(range(self.launcher.get_world_size()))
        group_coordinators[ParallelDim.WORLD] = GroupCoordinator([world_ranks], self.local_rank)

        vae_ranks = list(range(self.launcher.get_world_size()))
        group_coordinators[ParallelDim.VAE] = GroupCoordinator([vae_ranks], self.local_rank)

        # 按不同的并行维度生成对应的 GroupCoordinator 实例，并放到 map 中
        for dim_name in parallel_dim_names:
            if self.parallel_degrees[dim_name] > 1:
                ranks = rank_generator.get_ranks(dim_name)
                if dim_name == ParallelDim.PIPELINE:
                    group_coordinator = PipelineGroupCoordinator(ranks, self.local_rank)
                elif dim_name == ParallelDim.SEQUENCE:
                    for rank in ranks:
                        ulysses_group = torch.distributed.new_group(
                            rank, backend="hccl"
                        )
                        if torch.distributed.get_rank() in rank:
                            group_coordinator = SequenceParallelGroupCoordinator(
                                ranks, self.local_rank, ulysses_group=ulysses_group
                            )
                else:
                    group_coordinator = GroupCoordinator(ranks, self.local_rank)
                group_coordinators[dim_name] = group_coordinator

        return group_coordinators

    def build_mesh(self):
        mesh_shape = []
        mesh_dim_names = []
        for d, name in zip(
            [
                self.parallel_config.dp_degree,
                self.parallel_config.sp_degree,
                self.parallel_config.tp_degree,
                self.parallel_config.pp_degree,
                self.parallel_config.ep_degree,
                self.parallel_config.vae_degree,
            ],
            [
                ParallelDim.DATA,
                ParallelDim.SEQUENCE,
                ParallelDim.TENSOR,
                ParallelDim.PIPELINE,
                ParallelDim.EXPERT,
                ParallelDim.VAE
            ],
        ):
            if d > 1:
                mesh_shape.append(d)
                mesh_dim_names.append(name)
        mesh_dim_names = tuple(mesh_dim_names)
        return init_device_mesh(self.device_type, mesh_shape, mesh_dim_names=mesh_dim_names)

    def get_mesh(self, mesh_dim):
        return self.mesh[mesh_dim]

def is_parallel_state_initialized():
    global PARALLEL_STATE
    return PARALLEL_STATE is not None


def initialize_parallel_state(parallel_config: ParallelConfig, launcher):
    if not is_parallel_state_initialized():
        global PARALLEL_STATE

        PARALLEL_STATE = ParallelState(parallel_config, launcher)


def get_data_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.DATA)


def get_sequence_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.SEQUENCE)


def get_tensor_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.TENSOR)


def get_pipeline_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.PIPELINE)


def get_expert_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.EXPERT)


def get_vae_parallel_mesh():
    return PARALLEL_STATE.get_mesh(ParallelDim.VAE)


@torch.compiler.disable
def is_enable_sequence_parallel():
    return is_parallel_state_initialized() and get_sequence_parallel_size() > 1


@torch.compiler.disable
def is_enable_tensor_parallel():
    return is_parallel_state_initialized() and get_tensor_parallel_size() > 1


@torch.compiler.disable
def is_enable_pipeline_parallel():
    return is_parallel_state_initialized() and get_pipeline_parallel_size() > 1


@torch.compiler.disable
def is_enable_expert_parallel():
    return is_parallel_state_initialized() and get_expert_parallel_size() > 1


@torch.compiler.disable
def is_enable_vae_parallel():
    return is_parallel_state_initialized() and get_vae_parallel_size() > 1


@torch.compiler.disable
def is_enable_data_parallel():
    return is_parallel_state_initialized() and get_data_parallel_size() > 1
