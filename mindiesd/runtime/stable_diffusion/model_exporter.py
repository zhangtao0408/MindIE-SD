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
import logging
import torch
from diffusers import DDIMScheduler
from mindiesd.pipeline.mindie_stablediffusion_pipeline import MindIEStableDiffusionPipeline
from mindiesd.runtime.common.common_export import ClipExport, VaeExport, Scheduler, \
    SchedulerParallel, CatExport, UnetExport, UnetExportInit
from mindiesd.runtime.common.utils import check_owner, check_symlink


class ModelExporter:
    @staticmethod
    def export_clip(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the text encoder...")
        save_dir = pipe.args.output_dir
        batch_size = pipe.args.batch_size
        clip_path = os.path.join(save_dir, "clip/trace")
        if not os.path.exists(clip_path):
            os.makedirs(clip_path, mode=0o640)

        if not check_owner(clip_path) or not check_symlink(clip_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        clip_pt_path = os.path.join(clip_path, f"clip_bs{batch_size}.pt")
        if os.path.exists(clip_pt_path):
            return

        clip_model = pipe.text_encoder

        max_position_embeddings = clip_model.config.max_position_embeddings
        logging.info(f'max_position_embeddings: {max_position_embeddings}')
        dummy_input = torch.ones([batch_size, max_position_embeddings], dtype=torch.int64)

        clip_export = ClipExport(clip_model)
        torch.jit.trace(clip_export, dummy_input).save(clip_pt_path)

    @staticmethod
    def export_vae(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the image decoder...")
        save_dir = pipe.args.output_dir
        batch_size = pipe.args.batch_size
        vae_path = os.path.join(save_dir, "vae/trace")
        if not os.path.exists(vae_path):
            os.makedirs(vae_path, mode=0o640)

        if not check_owner(vae_path) or not check_symlink(vae_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        vae_pt_path = os.path.join(vae_path, f"vae_bs{batch_size}.pt")
        if os.path.exists(vae_pt_path):
            return

        vae_model = pipe.vae
        unet_model = pipe.unet

        scaling_factor = vae_model.config.scaling_factor
        sample_size = unet_model.config.sample_size
        in_channels = unet_model.config.out_channels
        dummy_input = torch.ones([batch_size, in_channels, sample_size, sample_size])
        vae_export = VaeExport(vae_model, scaling_factor)
        torch.jit.trace(vae_export, dummy_input).save(vae_pt_path)

    @staticmethod
    def export_cat(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the cat...")
        save_dir = pipe.args.output_dir
        batch_size = pipe.args.batch_size
        cat_path = os.path.join(save_dir, "cat/trace")
        if not os.path.exists(cat_path):
            os.makedirs(cat_path, mode=0o640)

        if not check_owner(cat_path) or not check_symlink(cat_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        cat_pt_path = os.path.join(cat_path, "cat.pt")
        if os.path.exists(cat_pt_path):
            return

        ddim_model = DDIMScheduler.from_config(pipe.scheduler.config)

        dummy_input = (
            torch.ones([batch_size, 4, 64, 64], dtype=torch.float32),
            torch.ones([1], dtype=torch.float32)
        )

        cat_export = CatExport(scale_model_input=ddim_model.scale_model_input)
        cat_export.eval()
        torch.jit.trace(cat_export, dummy_input).save(cat_pt_path)

    @staticmethod
    def export_ddim(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the ddim...")
        save_dir = pipe.args.output_dir
        steps = pipe.args.steps
        guidance_scale = pipe.args.guidance_scale
        batch_size = pipe.args.batch_size * 2

        ddim_path = os.path.join(save_dir, "ddim/trace")
        if not os.path.exists(ddim_path):
            os.makedirs(ddim_path, mode=0o640)

        if not check_owner(ddim_path) or not check_symlink(ddim_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        ddim_pt_path = os.path.join(ddim_path, f"ddim{batch_size}.pt")
        if os.path.exists(ddim_pt_path):
            return

        dummy_input = (
            torch.randn([batch_size, 4, 64, 64], dtype=torch.float32),
            torch.ones([1], dtype=torch.int64),
            torch.randn([batch_size // 2, 4, 64, 64], dtype=torch.float32),
            torch.ones([1], dtype=torch.int64),
        )

        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        scheduler.set_timesteps(steps, device="cpu")

        timesteps = scheduler.timesteps[:steps]
        alpha_prod_t_prev_cache = []
        for timestep in timesteps:
            prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            alpha_prod_t_prev = scheduler.alphas_cumprod[
                prev_timestep] if prev_timestep >= 0 else scheduler.final_alpha_cumprod
            alpha_prod_t_prev_cache.append(alpha_prod_t_prev)

        new_ddim = Scheduler(
            num_train_timesteps=scheduler.config.num_train_timesteps,
            num_inference_steps=scheduler.num_inference_steps,
            alphas_cumprod=scheduler.alphas_cumprod,
            guidance_scale=guidance_scale,
            alpha_prod_t_prev_cache=torch.tensor(alpha_prod_t_prev_cache)
        )

        new_ddim.eval()
        torch.jit.trace(new_ddim, dummy_input).save(ddim_pt_path)

    @staticmethod
    def export_ddim_parallel(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the ddim...")
        save_dir = pipe.args.output_dir
        steps = pipe.args.steps
        guidance_scale = pipe.args.guidance_scale
        batch_size = pipe.args.batch_size
        ddim_path = os.path.join(save_dir, "ddim/trace")
        if not os.path.exists(ddim_path):
            os.makedirs(ddim_path, mode=0o640)

        if not check_owner(ddim_path) or not check_symlink(ddim_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        ddim_pt_path = os.path.join(ddim_path, f"ddim{batch_size}.pt")
        if os.path.exists(ddim_pt_path):
            return

        dummy_input = (
            torch.randn([batch_size, 4, 64, 64], dtype=torch.float32),
            torch.randn([batch_size, 4, 64, 64], dtype=torch.float32),
            torch.ones([1], dtype=torch.int64),
            torch.randn([batch_size, 4, 64, 64], dtype=torch.float32),
            torch.ones([1], dtype=torch.int64),
        )

        scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        scheduler.set_timesteps(steps, device="cpu")

        timesteps = scheduler.timesteps[:steps]
        alpha_prod_t_prev_cache = []
        for timestep in timesteps:
            prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            alpha_prod_t_prev = scheduler.alphas_cumprod[
                prev_timestep] if prev_timestep >= 0 else scheduler.final_alpha_cumprod
            alpha_prod_t_prev_cache.append(alpha_prod_t_prev)

        new_ddim = SchedulerParallel(
            num_train_timesteps=scheduler.config.num_train_timesteps,
            num_inference_steps=scheduler.num_inference_steps,
            alphas_cumprod=scheduler.alphas_cumprod,
            guidance_scale=guidance_scale,
            alpha_prod_t_prev_cache=torch.tensor(alpha_prod_t_prev_cache)
        )

        new_ddim.eval()
        torch.jit.trace(new_ddim, dummy_input).save(ddim_pt_path)

    @staticmethod
    def export_unet_init(pipe: MindIEStableDiffusionPipeline) -> None:
        logging.info("Exporting the image information creater...")
        save_dir = pipe.args.output_dir
        if pipe.args.parallel:
            # 双卡不带unetcache
            batch_size = pipe.args.batch_size
        else:
            # 单卡不带unetcache
            batch_size = pipe.args.batch_size * 2

        unet_path = os.path.join(save_dir, "unet/trace")
        if not os.path.exists(unet_path):
            os.makedirs(unet_path, mode=0o640)

        if not check_owner(unet_path) or not check_symlink(unet_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        unet_pt_path = os.path.join(unet_path, f"unet_bs{batch_size}.pt")
        if os.path.exists(unet_pt_path):
            return

        unet_model = pipe.unet
        clip_model = pipe.text_encoder

        sample_size = unet_model.config.sample_size
        in_channels = unet_model.config.in_channels
        encoder_hidden_size = clip_model.config.hidden_size
        max_position_embeddings = clip_model.config.max_position_embeddings
        dummy_input = (
            torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
            torch.ones([1], dtype=torch.int64),
            torch.ones([batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32),
        )

        unet = UnetExportInit(unet_model)
        unet.eval()
        torch.jit.trace(unet, dummy_input).save(unet_pt_path)

    @staticmethod
    def export_unet_cache(pipe: MindIEStableDiffusionPipeline, if_skip: int) -> None:
        logging.info("Exporting the image information creater...")
        save_dir = pipe.args.output_dir
        if pipe.args.parallel:
            # 双卡带unetcache
            batch_size = pipe.args.batch_size
        else:
            # 单卡带unetcache
            batch_size = pipe.args.batch_size * 2

        unet_path = os.path.join(save_dir, "unet")
        if not os.path.exists(unet_path):
            os.makedirs(unet_path, mode=0o640)

        if not check_owner(unet_path) or not check_symlink(unet_path):
            raise RuntimeError("The path is not owned by current user or root, or is symbolic link.")

        unet_pt_path = os.path.join(unet_path, f"unet_bs{batch_size}_{if_skip}.pt")
        if os.path.exists(unet_pt_path):
            return

        unet_model = pipe.unet
        clip_model = pipe.text_encoder

        sample_size = unet_model.config.sample_size
        in_channels = unet_model.config.in_channels
        encoder_hidden_size = clip_model.config.hidden_size
        max_position_embeddings = clip_model.config.max_position_embeddings

        if if_skip:
            dummy_input = (
                torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones([batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones([batch_size, 640, sample_size, sample_size], dtype=torch.float32),
            )
        else:
            dummy_input = (
                torch.ones([batch_size, in_channels, sample_size, sample_size], dtype=torch.float32),
                torch.ones([1], dtype=torch.int64),
                torch.ones([batch_size, max_position_embeddings, encoder_hidden_size], dtype=torch.float32),
                torch.zeros([1], dtype=torch.int64),
            )

        unet = UnetExport(unet_model)
        unet.eval()
        torch.jit.trace(unet, dummy_input).save(unet_pt_path)