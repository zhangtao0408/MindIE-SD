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

import logging
from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler, DDIMScheduler, SASolverScheduler, \
    EulerAncestralDiscreteScheduler
from mindiesd.pipeline.mindie_stablediffusion_xl_pipeline import MindIEStableDiffusionXLPipeline
from .xl_model_complier import XLModelCompiler, XLModelExporter


class StableDiffusionXLPipelineCompiler:
    def __init__(self):
        self.model_exporter = XLModelExporter()
        self.model_compiler = XLModelCompiler(self.model_exporter)

    def compile_pipe(self, pipe: MindIEStableDiffusionXLPipeline):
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
        elif pipe.args.scheduler == "EulerAncestral":
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        elif pipe.args.scheduler == "DPM++SDEKarras":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe.scheduler.config.algorithm_type = 'sde-dpmsolver++'
            pipe.scheduler.config.use_karras_sigmas = True
        else:
            logging.error("[ERROR]Unsupported scheduler")
            raise RuntimeError

        self.model_compiler.compile_clip(pipe)
        self.model_compiler.compile_vae(pipe)
        if pipe.args.use_cache:
            self.model_compiler.compile_unet_cache(pipe)
            self.model_compiler.compile_unet_skip(pipe)
        else:
            self.model_compiler.compile_unet_init(pipe)
        if pipe.args.parallel and pipe.args.use_cache:
            self.model_compiler.compile_ddim_parallel(pipe)
            self.model_compiler.unet_cache_parallel_background(pipe)
        else:
            self.model_compiler.compile_ddim(pipe)

        pipe.is_init = True
