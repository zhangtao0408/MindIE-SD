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
import math
import logging
import torch
from diffusers import DDIMScheduler
from mindiesd.runtime.common.common_export import XLVaeExport, XLScheduler, \
    XLUnetExport, XLUnetExportInit, XLClipExport, NewScheduler
from mindiesd.runtime.common.utils import path_check


class XLModelExporter:
    @staticmethod
    def export_clip(pipe, batch_size, clip_pt_path, clip2_pt_path) -> None:
        clip_pt_path = path_check(clip_pt_path)
        clip2_pt_path = path_check(clip2_pt_path)
        logging.info("Exporting the text encoder...")
        encoder_model = pipe.text_encoder
        encoder_2_model = pipe.text_encoder_2
        max_position_embeddings = encoder_model.config.max_position_embeddings
        dummy_input = torch.ones([batch_size, max_position_embeddings], dtype=torch.int64)
        if not os.path.exists(clip_pt_path):
            clip_export = XLClipExport(encoder_model)
            torch.jit.trace(clip_export, dummy_input).save(clip_pt_path)
        else:
            logging.info("clip_pt_path already exists, skip trace.")
        if not os.path.exists(clip2_pt_path):
            clip_export = XLClipExport(encoder_2_model)
            torch.jit.trace(clip_export, dummy_input).save(clip2_pt_path)
        else:
            logging.info("clip2_pt_path already exists, skip trace.")

    @staticmethod
    def export_vae(pipe, batch_size, vae_pt_path):
        vae_pt_path = path_check(vae_pt_path)
        if not os.path.exists(vae_pt_path):
            vae_model = pipe.vae
            unet_model = pipe.unet
            sample_size = unet_model.config.sample_size
            in_channels = unet_model.config.out_channels
            dummy_input = torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32)
            vae_export = XLVaeExport(vae_model)
            torch.jit.trace(vae_export, dummy_input).save(vae_pt_path)
        else:
            logging.info("vae_pt_path already exists, skip trace.")

    @staticmethod
    def export_unet_common(pipe, unet_pt_path, batch_size, unet_type):
        unet_pt_path = path_check(unet_pt_path)
        unet_model = pipe.unet
        encoder_model = pipe.text_encoder
        encoder_model_2 = pipe.text_encoder_2
        sample_size = unet_model.config.sample_size
        in_channels = unet_model.config.in_channels
        encoder_hidden_size_2 = encoder_model_2.config.hidden_size
        encoder_hidden_size = encoder_model.config.hidden_size + encoder_hidden_size_2
        max_position_embeddings = encoder_model.config.max_position_embeddings
        if unet_type == "unet_init":
            dummy_input = (
                torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones(
                    [batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32
                ),
                torch.ones([batch_size, encoder_hidden_size_2], dtype=torch.float32),
                torch.ones([batch_size, 6], dtype=torch.float32)
            )
            unet = XLUnetExportInit(unet_model).eval()
            torch.jit.trace(unet, dummy_input).save(unet_pt_path)
            unet = XLUnetExportInit(unet_model).eval()
            torch.jit.trace(unet, dummy_input).save(unet_pt_path)
        elif unet_type == "unet_cache":
            dummy_input = (
                torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones(
                    [batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32
                ),
                torch.ones([batch_size, encoder_hidden_size_2], dtype=torch.float32),
                torch.ones([batch_size, 6], dtype=torch.float32),
                torch.zeros([1], dtype=torch.int64),
            )
            unet = XLUnetExport(unet_model).eval()
            torch.jit.trace(unet, dummy_input).save(unet_pt_path)
        elif unet_type == "unet_skip":
            dummy_input = (
                torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones(
                    [batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32
                ),
                torch.ones([batch_size, encoder_hidden_size_2], dtype=torch.float32),
                torch.ones([batch_size, 6], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones([batch_size, 1280, math.ceil(sample_size / 2), math.ceil(sample_size / 2)],
                           dtype=torch.float32)
            )
            unet = XLUnetExport(unet_model).eval()
            torch.jit.trace(unet, dummy_input).save(unet_pt_path)
        else:
            logging.error("[ERROR]Unsupported unet_type")
            raise RuntimeError

    @staticmethod
    def export_ddim_common(pipe, ddim_pt_path, batch_size, ddim_type):
        ddim_pt_path = path_check(ddim_pt_path)
        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        scheduler.set_timesteps(pipe.args.steps, device="cpu")
        timesteps = scheduler.timesteps[:pipe.args.steps]
        alpha_prod_t_prev_cache = []
        for timestep in timesteps:
            if scheduler.num_inference_steps != 0:
                prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            else:
                logging.error("[ERROR]scheduler.num_inference_steps is zero")
                raise ZeroDivisionError
            alpha_prod_t_prev = scheduler.alphas_cumprod[
                prev_timestep] if prev_timestep >= 0 else scheduler.final_alpha_cumprod
            alpha_prod_t_prev_cache.append(alpha_prod_t_prev)
        if ddim_type == "ddim":
            dummy_input = (
                torch.randn([batch_size, 4, 128, 128], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.randn([batch_size // 2, 4, 128, 128], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
            )
            new_ddim = NewScheduler(
                num_train_timesteps=scheduler.config.num_train_timesteps,
                num_inference_steps=scheduler.num_inference_steps,
                alphas_cumprod=scheduler.alphas_cumprod,
                guidance_scale=pipe.args.guidance_scale,
                alpha_prod_t_prev_cache=torch.tensor(alpha_prod_t_prev_cache)
            )
        elif ddim_type == "ddim_parallel":
            dummy_input = (
                torch.randn([batch_size, 4, 128, 128], dtype=torch.float32),
                torch.randn([batch_size, 4, 128, 128], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.randn([batch_size, 4, 128, 128], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
            )
            new_ddim = XLScheduler(
                num_train_timesteps=scheduler.config.num_train_timesteps,
                num_inference_steps=scheduler.num_inference_steps,
                alphas_cumprod=scheduler.alphas_cumprod,
                guidance_scale=pipe.args.guidance_scale,
                alpha_prod_t_prev_cache=torch.tensor(alpha_prod_t_prev_cache)
            )
        else:
            logging.error("[ERROR]Unsupported ddim_type")
            raise RuntimeError

        new_ddim.eval()
        torch.jit.trace(new_ddim, dummy_input).save(ddim_pt_path)

    def export_ddim_parallel(self, pipe, ddim_pt_path, batch_size):
        if not os.path.exists(ddim_pt_path):
            self.export_ddim_common(pipe, ddim_pt_path, batch_size, "ddim_parallel")
        else:
            logging.info("ddim_pt_path_parallel already exists, skip trace.")

    def export_ddim(self, pipe, ddim_pt_path, batch_size):
        if not os.path.exists(ddim_pt_path):
            self.export_ddim_common(pipe, ddim_pt_path, batch_size, "ddim")
        else:
            logging.info("ddim_pt_path already exists, skip trace.")

    def export_unet_init(self, pipe, unet_pt_path, batch_size):
        if not os.path.exists(unet_pt_path):
            self.export_unet_common(pipe, unet_pt_path, batch_size, "unet_init")
        else:
            logging.info("unet_init_pt_path already exists, skip trace.")

    def export_unet_cache(self, pipe, unet_pt_path, batch_size):
        if not os.path.exists(unet_pt_path):
            self.export_unet_common(pipe, unet_pt_path, batch_size, "unet_cache")
        else:
            logging.info("uunet_cache_pt_path already exists, skip trace.")

    def export_unet_skip(self, pipe, unet_pt_path, batch_size):
        if not os.path.exists(unet_pt_path):
            self.export_unet_common(pipe, unet_pt_path, batch_size, "unet_skip")
        else:
            logging.info("unet_skip_pt_path already exists, skip trace.")
