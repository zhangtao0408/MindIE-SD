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

import argparse
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from importlib import import_module

import torch
import torch_npu
import torch.distributed as dist
import torch.multiprocessing as mp

from mindiesd.utils.exception import ConfigError
from mindiesd_benchmarks.benchmark_utils import (
    Benchmark, Results, Range, str_to_dtype, DEFAULT_MASTER_PORT, ActiveTasks, logger)


class BaseTask(ABC):

    @abstractmethod
    def run(self):
        pass


@dataclass
class ModelTask(BaseTask):
    benchmark: Benchmark

    envs: dict
    torchrun: dict
    inference: dict

    results: Results = field(default_factory=Results)

    range: Range = Range.NONE

    def run(self):
        if "nproc_per_node" in self.torchrun.keys():
            world_size = self.torchrun.get("nproc_per_node")
        else:
            logger.warning(
                '"nproc_per_node" option not found in torchrun params, will set to 1.'
            )
            world_size = 1

        for env_key, env_val in self.envs.items():
            os.environ[env_key] = env_val

        shared_list = mp.Manager().list()
        mp.set_start_method("spawn", force=True)
        mp.spawn(
            self._launch_inference, args=(world_size, shared_list), nprocs=world_size, join=True
        )

        self.results.elapsed_time_list = list(shared_list)


    def update(self, update_dict: dict):

        for mem_key, mem_value in update_dict.items():
            if not hasattr(self, mem_key):
                logger.error(f'"{mem_key}" not found in ModelTask, please check typo.')
                continue

            renew_attr = getattr(self, mem_key)
            # update dict member
            if isinstance(renew_attr, dict):
                for renew_key, renew_val in mem_value.items():
                    if renew_key in renew_attr.keys():
                        renew_attr[renew_key] = renew_val
                    else:
                        raise ConfigError(
                            f"cannot found {renew_key} in {mem_key}, \
                            please check typo."
                        )

            # update enum member
            elif isinstance(renew_attr, Enum):
                renew_attr = renew_attr.__class__(mem_value)

            elif isinstance(renew_attr, Benchmark):
                for renew_key, renew_val in mem_value.items():
                    if hasattr(renew_attr, renew_key):
                        setattr(renew_attr, renew_key, renew_val)
                    else:
                        raise ConfigError(
                            f"cannot found {renew_key} in {mem_key}, \
                            please check typo."
                        )

            else:
                raise ConfigError(
                    f'unsupported member type: "{type(renew_attr)}", should \
                    not reach here.'
                )

            setattr(self, mem_key, renew_attr)

    def _setup_dist(self, rank, world_size):

        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = self.torchrun.get("master_port", DEFAULT_MASTER_PORT)
        logger.debug(f"rank: {rank}, world_size: {world_size}")

        if not torch.distributed.is_initialized():
            torch_npu.npu.set_device(rank)
            dist.init_process_group(
                backend="hccl", init_method="env://", rank=rank, world_size=world_size
            )

    def _launch_inference(self, rank, world_size, elapsed_time_list):
        self.results.elapsed_time_list = elapsed_time_list
        self._setup_dist(rank, world_size)
        global ActiveTasks
        ActiveTasks.append(self)
        enter_path: str = self.inference.pop("enter")
        [infer_module_name, infer_func_name] = enter_path.rsplit(":", 1)
        module_dir = os.path.dirname(__file__)
        module_dir += "/" + infer_module_name.rsplit(".", 1)[0].replace(".", "/")
        sys.path.append(module_dir)

        infer_module = import_module(infer_module_name)
        infer_func = getattr(infer_module, infer_func_name)

        # update default args
        parser = getattr(infer_module, "parser", None)
        if not parser:
            logger.warning(
                "not found parser in target infer file, will generate params only \
                from config file, which may lead to some default params empty."
            )
            parser = argparse.ArgumentParser()
        default_args = vars(parser.parse_args([]))
        default_args.update(**self.inference)

        infer_func(**default_args)


@dataclass
class OperationTask(BaseTask):
    benchmark: Benchmark
    dtype: str
    init_params: dict
    input: dict

    warmup: int = 0
    loop: int = 1
    operation_name: str = None
    operation_module: str = None

    results: Results = field(default_factory=Results)

    def update_param_class(self, module, operation_cls):
        init_annotations = operation_cls.__init__.__annotations__
        for key, value in self.init_params.items():
            if key in init_annotations:
                expected_type = init_annotations[key]
                if isinstance(value, expected_type):
                    continue
                if callable(expected_type) and isinstance(value, str):
                    try:
                        self.init_params[key] = getattr(module, value)
                    except (KeyError, TypeError) as e:
                        raise ValueError(f'cannot find "{value}" in "{module}"') from e
                else:
                    raise TypeError(
                        f'"{expected_type}" is not callable or "{value}" \
                        not correctly set, abort operation calling.'
                    )

    def run(self):
        global ActiveTasks
        ActiveTasks.append(self)
        module = import_module(self.operation_module)
        operation_cls = getattr(module, self.operation_name)
        self.update_param_class(module, operation_cls)
        operation = operation_cls(**self.init_params).to("npu")
        input_params = {}
        try:
            for input_name, input_shape in self.input.items():
                input_params[input_name] = (
                    torch.randn(input_shape)
                    .to("npu")
                    .to(str_to_dtype(self.dtype))
                )
            operation(**input_params)
        except ValueError as e:
            raise ValueError(
                f"value error: {self.operation_name} benchmark will be ignored."
            ) from e

    def update(self, update_dict: dict):
        for mem_key, mem_value in update_dict.items():
            if not hasattr(self, mem_key):
                logger.error(
                    f'"{mem_key}" not found in OperationTask, please check typo.'
                )
                continue

            renew_attr = getattr(self, mem_key)

            if isinstance(renew_attr, dict):
                for renew_key, renew_val in mem_value.items():
                    if renew_key in renew_attr.keys():
                        renew_attr[renew_key] = renew_val
                    else:
                        raise ConfigError(
                            f"cannot found {renew_key} in {mem_key}, \
                            please check typo"
                        )
                setattr(self, mem_key, renew_attr)

            elif isinstance(renew_attr, (str, int)):
                setattr(self, mem_key, mem_value)

            else:
                raise ConfigError(
                    f'unsupported member type: "{type(renew_attr)}", should \
                    not reach here.'
                )
