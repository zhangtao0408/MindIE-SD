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

from functools import wraps
from time import time

import torch
import torch_npu
from mindiesd_benchmarks.benchmark_utils import Benchmark, BenchmarkMode, Range, ActiveTasks


def init_profiler(benchmark: Benchmark):

    if benchmark.record_profile:
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level0,
            l2_cache=False,
            data_simplification=False,
        )

        profiling_path = benchmark.profile_path
        prof = torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                profiling_path
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
            with_flops=False,
            with_modules=False,
            experimental_config=experimental_config,
        )

        return prof
    else:
        return None


def benchmark_pipeline(
    text_encoder='text_encoder', transformer='transformer', vae='vae'
):
    def decorator(cls):

        prof = None
        if ActiveTasks:
            active_task = ActiveTasks.pop()
            if (
                active_task.benchmark.mode == BenchmarkMode.SKIP
                or active_task.range == Range.NONE
            ):
                return cls

            if active_task.range == Range.ALL:
                origin_func = cls.__call__
                target_submodule = "__call__"
            elif active_task.range == Range.TEXT_ENCODER:
                origin_func = getattr(cls, text_encoder)
                target_submodule = text_encoder
            elif active_task.range == Range.TRANSFORMER:
                origin_func = getattr(cls, transformer)
                target_submodule = transformer
            elif active_task.range == Range.VAE:
                origin_func = getattr(cls, vae)
                target_submodule = vae

            prof = init_profiler(active_task.benchmark)
        else:
            origin_func = None
            target_submodule = ""

        @wraps(origin_func)
        def wrapped_func(self, *args, **kwargs):
            benchmark = active_task.benchmark

            if benchmark.record_profile:
                prof.start()
            if benchmark.record_time:
                start_time = time()

            output = origin_func(self, *args, **kwargs)

            if benchmark.record_profile:
                torch.npu.synchronize()
                prof.stop()
            if benchmark.record_time:
                end_time = time()
                active_task.results.elapsed_time_list.append(end_time - start_time)

            return output

        # use MethodType
        setattr(
            cls,
            target_submodule,
            lambda self, *args, **kwargs: wrapped_func(self, *args, **kwargs),
        )
        return cls

    return decorator


def benchmark_operation(cls):

    orig_call = cls.__call__

    def wrapped_func(self, *args, **kwargs):
        active_task = ActiveTasks.pop()
        benchmark = active_task.benchmark
        prof = init_profiler(benchmark)

        if benchmark.record_profile:
            prof.start()
        if benchmark.record_time:
            start_time = time()

        output = orig_call(self, *args, **kwargs)

        if benchmark.record_profile:
            torch.npu.synchronize()
            prof.stop()
        if benchmark.record_time:
            end_time = time()
            active_task.results.elapsed_time_list.append(end_time - start_time)

        return output

    cls.__call__ = wrapped_func

    return cls
