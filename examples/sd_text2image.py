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

import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import mindietorch
from mindiesd.pipeline.mindie_stablediffusion_pipeline import MindIEStableDiffusionPipeline, PipelineInferParam
from mindiesd.runtime.common.utils import parse_arguments, PromptLoader
from mindiesd.runtime.stable_diffusion.pipeline_compiler import StableDiffusionPipelineCompiler


"""
use example:
python3 sd_text2image.py \
"""


def main():
    args = parse_arguments()
    args.save_dir = "./result.png"
    args.model = "/data/StableDiffusion/stable-diffusion-2-1-base"
    args.scheduler = "DDIM"
    args.device = 1
    args.steps = 50
    args.soc = "A2"
    args.output_dir = "./models"
    args.use_cache = True

    pipe = MindIEStableDiffusionPipeline.from_pretrained(args.model).to("cpu")
    pipe.parse_args(args)
    mindietorch.set_device(args.device)
    compiler = StableDiffusionPipelineCompiler()
    compiler.compile_pipe(pipe)

    skip_steps = [0] * args.steps
    flag_cache = 1
    for i in args.cache_steps.split(','):
        if int(i) >= args.steps:
            continue
        skip_steps[int(i)] = 1

    pipe_params = PipelineInferParam(num_inference_steps=args.steps, skip_steps=skip_steps, flag_cache=flag_cache)
    prompt = "Beautiful illustration of Snow piles. in a serene landscape, magic realism, narrative realism, beautiful matte painting, heavenly lighting, retrowave, 4 k hd wallpaper"
    images = pipe.forward(pipe_params, prompt)

    image = images[0][0]
    image.save(args.save_dir)
    mindietorch.finalize()


if __name__ == "__main__":
    main()
