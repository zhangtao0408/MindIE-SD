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

import ast
import csv
import json
import os
import sys
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from pprint import pformat
from tqdm import tqdm
from tabulate import tabulate
from dataclass_wizard import fromdict

from mindiesd.utils.file_utils import safe_open
from mindiesd.utils.exception import ConfigError
from mindiesd_benchmarks.benchmark_utils import TaskList, logger
from mindiesd_benchmarks.benchmark_task import ModelTask, OperationTask

OperationModule = []
OPERATION_DECORATOR_NAME = "benchmark_operation"


def init_model_task(model_configs: dict):

    for model_name, model_config in model_configs.items():

        if "main" not in model_config.keys():
            raise ConfigError(
                f"each task should provide one main config, {model_name} \
                benchmark task did not, please make sure the config \
                keys are correctly setted."
            )
        main_model_task: ModelTask = fromdict(ModelTask, model_config["main"])
        TaskList.append(main_model_task)

        if "supplement" in model_config.keys():
            # got supplement tasks
            for supplement_config in model_config["supplement"]:
                sup_model_task = deepcopy(main_model_task)
                sup_model_task.update(supplement_config)
                TaskList.append(sup_model_task)


def decorated_classes_in_file(file: str):

    with safe_open(file, "r", encoding="utf-8") as f:
        python_code = f.read()

    tree = ast.parse(python_code, filename=file)

    decorated_classes = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Name)
                and decorator.id == OPERATION_DECORATOR_NAME
            ):
                module_name = (
                    file.replace("/", "", 1)
                    .replace("/", ".")
                    .replace(".py", "")
                    .replace("..", "")
                )
                decorated_classes.append((node.name, module_name))
                break

    return decorated_classes


def scan_path(project_path: str):

    for root, _, files in os.walk(project_path):
        for file in files:
            if not file.endswith(".py"):
                continue
            file_path = os.path.join(root, file)

            classes = decorated_classes_in_file(file_path)
            if classes:
                OperationModule.extend(classes)


def init_operation_task(op_configs: dict):
    mindiesd_relative_path = "../mindiesd"
    scan_path(mindiesd_relative_path)
    logger.debug(pformat(OperationModule, indent=4))

    for op_name, op_config in op_configs.items():
        op_name_module = next((e for e in OperationModule if op_name in e), None)

        if op_name not in op_name_module:
            logger.error(
                f'"{op_name}" not found in decorated operations, please use decorator first.\n\
                It will be ignored'
            )
            continue
        if "main" not in op_config.keys():
            raise ConfigError(
                f"each task should provide one main config, {op_name} \
                benchmark task did not, please make sure the config \
                keys are correctly setted."
            )

        main_op_task: OperationTask = fromdict(OperationTask, op_config["main"])
        (main_op_task.operation_name, main_op_task.operation_module) = op_name_module
        TaskList.append(main_op_task)

        if "supplement" in op_config.keys():
            for supplement_config in op_config["supplement"]:
                sup_op_task = deepcopy(main_op_task)
                sup_op_task.update(supplement_config)
                TaskList.append(sup_op_task)


def visualize_output(task_infos: list[dict], save_file_name: str):
    if task_infos:
        Path(save_file_name).touch()
        with safe_open(save_file_name, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(task_infos[0].keys())
            for task_info in task_infos:
                writer.writerow(task_info.values())
    else:
        logger.warning("No task results.")


def process_output():
    model_task_infos = []
    operation_task_infos = []

    for task in TaskList:
        if isinstance(task, ModelTask):
            task.inference.update({"elapsed_time_list": task.results.elapsed_time_list})
            model_task_infos.append(task.inference)
        elif isinstance(task, OperationTask):
            operation_task_infos.append({"name": task.operation_name, "module": task.operation_module, \
                                         "dtype": task.dtype, "init_params": task.init_params, \
                                         "input": task.input, "elapsed_time_list": task.results.elapsed_time_list})
    visualize_output(model_task_infos, "model_output.csv")
    visualize_output(operation_task_infos, "operation_output.csv")


def run_benchmark(config_path: str):
    with safe_open(config_path, "r") as file:
        config_dict: dict = json.load(file)
    if "model" in config_dict.keys():
        model_configs = config_dict.pop("model")
        init_model_task(model_configs)
    if "operation" in config_dict.keys():
        op_configs = config_dict.pop("operation")
        init_operation_task(op_configs)
    if config_dict:
        logger.warning(
            f'"{config_dict.keys()}" is(are) not supported, which will be ignored. \
            Please make sure no typo.'
        )

    for task in tqdm(TaskList):
        task.run()

    process_output()


def main():
    parser = ArgumentParser(description="Benchmark run parameters")
    parser.add_argument("--config_path", type=str, default="./config.json")

    args = parser.parse_args()
    config_path = args.config_path

    # remove config_path in argv if exists
    config_index = None
    try:
        config_index = sys.argv.index("config_path")
    except ValueError:
        pass
    if config_index:
        sys.argv[config_index: config_index + 2] = []

    run_benchmark(config_path)


if __name__ == "__main__":
    main()
