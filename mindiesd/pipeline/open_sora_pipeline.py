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
import time
from pprint import pformat
import torch
import torch_npu
from tqdm import tqdm

from mindiesd.utils import (
    set_random_seed, save_sample, append_score_to_prompts, dframe_to_frame, extract_prompts_loop,
    get_save_path_name, merge_prompt, prepare_multi_resolution_info, split_prompt)
from mindiesd.models import text_preprocessing

torch.npu.config.allow_internal_format = False


class TextToAudioPipeline():
    def __init__(self, text_encoder, model, vae, scheduler):

        torch.set_grad_enabled(False)

        self.text_encoder = text_encoder
        self.model = model
        self.vae = vae
        self.scheduler = scheduler

    @torch.no_grad()
    def __call__(self,
                 enable_sequence_parallelism=False,
                 device='npu',
                 dtype='bf16',
                 seed=42,
                 prompts=None,
                 text_encoder_res_list=None,
                 ):

        if text_encoder_res_list is None:
            text_encoder_res_list = []
        num_frames = self.vae.num_frames
        image_size = self.vae.image_size
        latent_size = self.vae.latent_size
        fps = self.vae.fps

        batch_size = 1
        loop = 1
        num_sample = 1
        prompt_generator = ""
        reference_path = [""]
        mask_strategy = [""]
        multi_resolution = 'STDiT2'
        start_idx = 0
        end_index = None
        prompt_as_path = False
        prompt_path = None

        if dtype == 'bf16':
            dtype = torch.bfloat16
        if dtype == 'fp16':
            dtype = torch.float16

        set_random_seed(seed=seed)
        progress_wrap = tqdm

        reference_path = reference_path * len(prompts)
        mask_strategy = mask_strategy * len(prompts)

        save_dir = './samples/'
        os.makedirs(save_dir, exist_ok=True)

        # == Iter over all samples ==
        all_videos = []
        for i in progress_wrap(range(0, len(prompts), batch_size)):
            # == prepare batch prompts ==
            batch_prompts = prompts[i: i + batch_size]
            ms = mask_strategy[i: i + batch_size]
            refs = reference_path[i: i + batch_size]

            # == get json from prompts ==
            original_batch_prompts = batch_prompts

            refs = [[]]

            # == multi-resolution info ==
            model_args = prepare_multi_resolution_info(
                multi_resolution, len(batch_prompts), image_size, num_frames, fps, device, dtype
            )

            # == Iter over number of sampling for one prompt ==
            for k in range(num_sample):
                # == prepare save paths ==
                save_paths = [
                    get_save_path_name(
                        save_dir,
                        sample_name=None,
                        sample_idx=start_idx + idx,
                        prompt=original_batch_prompts[idx],
                        prompt_as_path=prompt_as_path,
                        num_sample=num_sample,
                        k=k,
                    )
                    for idx in range(len(batch_prompts))
                ]

                # == Iter over loop generation ==
                video_clips = []
                for loop_i in range(loop):
                    z = torch.randn(len(batch_prompts), self.vae.out_channels, *latent_size, device=device, dtype=dtype)
                    samples = self.scheduler.sample_no_text_encoder(
                        self.model,
                        text_encoder_res_list[i][loop_i],
                        z=z,
                        device=device,
                        additional_args=model_args,
                        progress=False,
                    )

                    samples = self.vae.decode(samples.to(dtype), num_frames=num_frames)
                    video_clips.append(samples)
                start_idx += len(batch_prompts)
            all_videos.append(video_clips)
        return all_videos


class EncodePrompt():
    def __init__(self):
        pass

    @staticmethod
    def extract_text_res(prompts, text_encoder):
        text_encoder_res = text_encoder.encode(prompts)
        n = len(prompts)
        y_null = text_encoder.null(n)
        text_encoder_res["y"] = torch.cat([text_encoder_res["y"], y_null], 0)
        return text_encoder_res

    @staticmethod
    def encode_prompt(prompts, text_encoder, loop=1, cfg_aes=6.5, cfg_flow=None, cfg_camera_motion=None):
        text_encoder_res_list = []
        for i in tqdm(range(len(prompts))):
            # == prepare batch prompts ==
            batch_prompts = prompts[i: i + 1]

            # 0. split prompt
            # each element in the list is [prompt_segment_list, loop_idx_list]
            batched_prompt_segment_list = []
            batched_loop_idx_list = []
            for prompt in batch_prompts:
                prompt_segment_list, loop_idx_list = split_prompt(prompt)
                batched_prompt_segment_list.append(prompt_segment_list)
                batched_loop_idx_list.append(loop_idx_list)

            # 1. append score
            for idx, prompt_segment_list in enumerate(batched_prompt_segment_list):
                batched_prompt_segment_list[idx] = append_score_to_prompts(
                    prompt_segment_list,
                    aes=cfg_aes,
                    flow=cfg_flow,
                    camera_motion=cfg_camera_motion,
                )

            # 3. clean prompt with T5
            for idx, prompt_segment_list in enumerate(batched_prompt_segment_list):
                batched_prompt_segment_list[idx] = [text_preprocessing(prompt) for prompt in prompt_segment_list]

            # 4. merge to obtain the final prompt
            batch_prompts = []
            for prompt_segment_list, loop_idx_list in zip(batched_prompt_segment_list, batched_loop_idx_list):
                batch_prompts.append(merge_prompt(prompt_segment_list, loop_idx_list))

            text_encoder_res = []
            for loop_idx in range(loop):
                batch_prompts_loop = extract_prompts_loop(batch_prompts, loop_idx)
                text_encoder_res.append(EncodePrompt.extract_text_res(batch_prompts_loop, text_encoder))

            text_encoder_res_list.append(text_encoder_res)

        return text_encoder_res_list
