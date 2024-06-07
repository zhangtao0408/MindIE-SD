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

import json
import os
import time
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import mindietorch
from mindiesd.pipeline.mindie_stablediffusion_pipeline import MindIEStableDiffusionPipeline, PipelineInferParam
from mindiesd.runtime.common.utils import parse_arguments, PromptLoader
from mindiesd.runtime.stable_diffusion.pipeline_compiler import StableDiffusionPipelineCompiler


def main():
    args = parse_arguments()
    save_dir = args.save_dir

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    pipe = MindIEStableDiffusionPipeline.from_pretrained(args.model).to("cpu")
    pipe.parser_args(args)
    if args.parallel:
        mindietorch.set_device(args.device[0])
    else:
        mindietorch.set_device(args.device)
    compiler = StableDiffusionPipelineCompiler()
    compiler.compile_pipe(pipe)

    skip_steps = [0] * args.steps

    flag_cache = 0
    if args.use_cache:
        flag_cache = 1
        for i in args.cache_steps.split(','):
            if int(i) >= args.steps:
                continue
            skip_steps[int(i)] = 1

    use_time = 0
    prompt_loader = PromptLoader(args.prompt_file,
                                 args.prompt_file_type,
                                 args.batch_size,
                                 args.num_images_per_prompt)

    infer_num = 0
    image_info = []
    current_prompt = None
    pipe_params = PipelineInferParam(num_inference_steps=args.steps, skip_steps=skip_steps, flag_cache=flag_cache)

    for i, input_info in enumerate(prompt_loader):
        prompts = input_info['prompts']
        catagories = input_info['catagories']
        save_names = input_info['save_names']
        n_prompts = input_info['n_prompts']

        print(f"[{infer_num + n_prompts}/{len(prompt_loader)}]: {prompts}")
        infer_num += args.batch_size

        start_time = time.time()

        if args.scheduler == "DDIM":
            if args.parallel:
                images = pipe.ascendie_infer_ddim(
                    pipe_params,
                    prompts
                )
            else:
                stream = mindietorch.npu.Stream("npu:" + str(args.device))
                with mindietorch.npu.stream(stream):
                    images = pipe.ascendie_infer_ddim(
                        pipe_params,
                        prompts
                    )
        else:
            images = pipe.forward(
                pipe_params,
                prompts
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

    print(f"[info] infer number: {infer_num}; use time: {use_time:.3f}s\n"
          f"average time: {use_time / infer_num:.3f}s\n")

    if args.parallel and hasattr(pipe, 'device_1'):
        if (pipe.unet_bg):
            pipe.unet_bg.stop()

        if (pipe.unet_bg_cache):
            pipe.unet_bg_cache.stop()

    # Save image information to a json file
    if os.path.exists(args.info_file_save_path):
        os.remove(args.info_file_save_path)

    with os.fdopen(os.open(args.info_file_save_path, os.O_RDWR | os.O_CREAT, 0o640), "w") as f:
        json.dump(image_info, f)

    mindietorch.finalize()


if __name__ == "__main__":
    main()
