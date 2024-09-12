#!/usr/bin/env python
# coding=utf-8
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

import argparse
import time
import sys
import logging
import colossalai
import torch
import torch.distributed as dist

from mindiesd.schedulers.rf import RFLOW
from mindiesd.models.t5 import T5Encoder, text_preprocessing
from mindiesd.models.stdit3 import stdit3_xl_2
from mindiesd.models.vae import open_sora_vae_v1_2
from mindiesd.pipeline.open_sora_pipeline import TextToAudioPipeline, EncodePrompt
from mindiesd.models.parallel_mgr import set_parallel_manager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vae",
        type=str,
        default='./OpenSora-VAE-v1.2/',
        help="Path or name of the vae model.",
    )
    parser.add_argument(
        "--vae_2d",
        type=str,
        default="./pixart_sigma_sdxlvae_T5_diffusers/",
        help="Path or name of the vae 2d model.",
    )
    parser.add_argument(
        "--t5",
        type=str,
        default='./DeepFloyd--t5-v1_1-xxl',
        help="Path or name of the t5 model.",
    )
    parser.add_argument(
        "--stdit3",
        type=str,
        default='./OpenSora-STDiT-v3/',
        help="Path or name of the stdit3 model.",
    )
    parser.add_argument(
        "--device_id",
        type=int,
        default=7,
        help="NPU device id",
    )
    parser.add_argument(
        "--device",
        type=str,
        default='npu',
        help="NPU",
    )
    parser.add_argument(
        "--type",
        type=str,
        default='bf16',
        help="bf16 or fp16",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=32,
        help="num_frames: 32 or 128",
    )
    parser.add_argument(
        "--image_size",
        type=str,
        default="(720, 1280)",
        help="image_size: (720, 1280) or (512, 512)",
    )
    parser.add_argument(
        "--enable_sequence_parallelism",
        type=bool,
        default=False,
        help="enable_sequence_parallelism",
    )
    parser.add_argument(
        "--set_patch_parallel",
        type=bool,
        default=False,
        help="set_patch_parallel",
    )
    parser.add_argument(
        "--prompts",
        type=list,
        default=[
            'A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage. \
             She wears a black leather jacket, a long red dress, and black boots, and carries a black purse. \
             She wears sunglasses and red lipstick. She walks confidently and casually. \
             The street is damp and reflective, creating a mirror effect of the colorful lights. \
             Many pedestrians walk about.'],
        help="prompts",
    )

    return parser.parse_args()


def infer(args):

    use_time = 0
    torch.npu.set_device(args.device_id)
    dtype = torch.bfloat16
    if args.type == 'bf16':
        dtype = torch.bfloat16
    elif args.type == 'fp16':
        dtype = torch.float16
    else:
        logger.error("Not supported.")

    # === Initialize Distributed ===
    if args.enable_sequence_parallelism or args.set_patch_parallel:
        colossalai.launch_from_torch({})
        sp_size = dist.get_world_size()
        set_parallel_manager(sp_size, sp_axis=0)

    args.image_size = eval(args.image_size)
    vae = open_sora_vae_v1_2(from_pretrained=args.vae,
                            from_pretrained_vae_2d=args.vae_2d,
                            num_frames=args.num_frames,
                            image_size=args.image_size,
                            set_patch_parallel=args.set_patch_parallel
                            ).to(args.device, dtype).eval()
    
    text_encoder = T5Encoder(from_pretrained=args.t5, device=args.device, dtype=dtype)
    model = stdit3_xl_2(args.stdit3,
                        input_size=vae.latent_size,
                        in_channels=vae.out_channels,
                        caption_channels=text_encoder.output_dim,
                        enable_sequence_parallelism=args.enable_sequence_parallelism
                        ).to(args.device).to(dtype).eval()
    text_encoder.y_embedder = model.y_embedder
    scheduler = RFLOW()

    prompts = args.prompts
    for i in range(5):
        if not text_encoder:
            text_encoder = T5Encoder(from_pretrained=args.t5, device=args.device, dtype=dtype)
            text_encoder.y_embedder = model.y_embedder

        start_time = time.time()
        encode_prompt = EncodePrompt()
        text_encoder_res_list = encode_prompt.encode_prompt(prompts, text_encoder)
        text_encoder = None
        torch.npu.empty_cache()

        opensora = TextToAudioPipeline(text_encoder, model, vae, scheduler)
        video_clips = opensora(
            prompts=prompts, dtype=args.type, text_encoder_res_list=text_encoder_res_list)

        if i >= 2:
            use_time += time.time() - start_time
            logger.info("current_time is %.3f )", time.time() - start_time)

    logger.info("use_time is %.3f)", use_time / 3)


if __name__ == "__main__":
    inference_args = parse_arguments()
    infer(inference_args)

