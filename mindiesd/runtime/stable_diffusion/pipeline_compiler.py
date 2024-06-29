# Copyright 2024 Huawei Technologies Co., Ltd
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

from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler, DDIMScheduler, SASolverScheduler
from mindiesd.pipeline.mindie_stablediffusion_pipeline import MindIEStableDiffusionPipeline
from mindiesd.runtime.common.utils import check_soc_version
from .model_complier import ModelCompiler
from .model_exporter import ModelExporter


class StableDiffusionPipelineCompiler:
    def __init__(self):
        self.model_exporter = ModelExporter()
        self.model_compiler = ModelCompiler(self.model_exporter)

    def compile_pipe(self, pipe: MindIEStableDiffusionPipeline):
        if pipe.is_init:
            return

        if pipe.args.scheduler == "DDIM":
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        elif pipe.args.scheduler == "Euler":
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        elif pipe.args.scheduler == "DPM":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        elif pipe.args.scheduler == "SA-Solver":
            pipe.scheduler = SASolverScheduler.from_config(pipe.scheduler.config)

        self.model_compiler.compile_clip(pipe)
        self.model_compiler.compile_vae(pipe)

        if not pipe.args.parallel:
            self.model_compiler.compile_cat(pipe)
        self.model_compiler.compile_scheduler(pipe)

        if not pipe.args.use_cache:
            self.model_compiler.compile_unet_init(pipe)
            if pipe.args.parallel:
                self.model_compiler.unet_init_parallel_background(pipe)
        else:
            self.model_compiler.compile_unet_cache(pipe)
            self.model_compiler.compile_unet_skip(pipe)
            if pipe.args.parallel:
                self.model_compiler.unet_cache_parallel_background(pipe)

        pipe.is_init = True
