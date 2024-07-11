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

"""
use example:
python3 sdxl_texts2images.py \
        --model /data/StableDiffusion/stable-diffusion-2-1-base \
        --prompt_file ./prompts.txt \
        --device 0 \
        --save_dir ./results_unetCache \
        --steps 50 \
        --soc A2 \
        --output_dir ./models \
        --use_cache \
        --flag 0 \
        --height 1024 \
        --width 1024
"""

import json
import os
import time
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import numpy as np
import mindietorch
from mindiesd.pipeline.mindie_stablediffusion_xl_pipeline import MindIEStableDiffusionXLPipeline, XLPipelineInferParam
from mindiesd.runtime.common.utils import parse_arguments, XLPromptLoader
from mindiesd.runtime.stable_diffusion_xl.xl_pipeline_compiler import StableDiffusionXLPipelineCompiler


def main():
    args = parse_arguments()
    # 使用sdxl的cache策略
    args.cache_steps = "1,2,4,6,7,9,10,12,13,14,16,18,19,21,23,24,26,27,29,\
                30,31,33,34,36,37,39,40,42,43,45,47,48,49"

    save_dir = args.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    pipe = MindIEStableDiffusionXLPipeline.from_pretrained(args.model).to("cpu")
    pipe.parse_args(args)
    if args.parallel and isinstance(args.device, list):
        mindietorch.set_device(args.device[0])
    else:
        mindietorch.set_device(args.device)
    compiler = StableDiffusionXLPipelineCompiler()
    compiler.compile_pipe(pipe)

    skip_steps = [0] * args.steps
    flag_cache = 0
    if args.use_cache:
        flag_cache = 1
        for i in args.cache_steps.split(','):
            if not i.isdigit() or int(i) >= args.steps:
                continue
            skip_steps[int(i)] = 1

    use_time = 0
    prompt_loader = XLPromptLoader(args.prompt_file,
                                   args.prompt_file_type,
                                   args.batch_size,
                                   args.num_images_per_prompt,
                                   args.max_num_prompts)

    prompts_2 = ""
    infer_num = 0
    image_info = []
    current_prompt = None
    pipe_params = XLPipelineInferParam(num_inference_steps=args.steps, guidance_scale=5.0,
                                       skip_steps=skip_steps, flag_cache=flag_cache)
    for _, input_info in enumerate(prompt_loader):
        prompts = input_info['prompts']
        catagories = input_info['catagories']
        save_names = input_info['save_names']
        n_prompts = input_info['n_prompts']

        logging.info(f"[%d/%d]: %s", infer_num + n_prompts, len(prompt_loader), prompts)
        infer_num += args.batch_size
        start_time = time.time()
        images = pipe.forward(
            pipe_params,
            prompts,
            prompts_2,
            width=args.width,
            height=args.height
        )
        use_time += time.time() - start_time

        for j in range(n_prompts):
            image_save_path = os.path.join(save_dir, f"{save_names[j]}.png")
            image = images[0][j]
            image.save(image_save_path)

            if current_prompt != prompts[j]:
                current_prompt = prompts[j]
                image_info.append({'images': [], 'prompt': current_prompt, 'category': catagories[j]})

            image_info[-1]['images'].append(image_save_path)

    if infer_num != 0:
        average_time = use_time / infer_num
        logging.info("[info] infer number: %d; use time: %.3f s\n"
                     "average time: %.3f s\n", infer_num, use_time, average_time)
    else:
        logging.error("infer_num is zero")

    if args.save_unet_input:
        np.save('unet_data.npy', pipe.data)

    if hasattr(pipe, 'device_1') and pipe.unet_bg:
        pipe.unet_bg.stop()
    # Save image information to a json file
    if os.path.exists(args.info_file_save_path):
        os.remove(args.info_file_save_path)

    with os.fdopen(os.open(args.info_file_save_path, os.O_RDWR | os.O_CREAT, 0o640), "w") as f:
        json.dump(image_info, f)
    mindietorch.finalize()


if __name__ == "__main__":
    main()
