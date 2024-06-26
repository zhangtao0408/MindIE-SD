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

from dataclasses import dataclass
import time
import logging
from typing import Callable, List, Optional, Union
import numpy as np
import torch
from diffusers import StableDiffusionPipeline

import mindietorch
from mindiesd.runtime.common.utils import check_soc_version
from .base_pipeline import BasePipeline

CLIP_TIME = 0
UNET_TIME = 0
VAE_TIME = 0
P1_TIME = 0
P2_TIME = 0
P3_TIME = 0
SCHEDULER_TIME = 0


@dataclass
class PipelineInferParam:
    num_inference_steps: int = 50
    guidance_scale: float = 7.5
    negative_prompt: Optional[Union[str, List[str]]] = None
    num_images_per_prompt: Optional[int] = 1
    eta: float = 0.0
    generator: Optional[torch.Generator] = None
    latents: Optional[torch.FloatTensor] = None
    output_type: Optional[str] = "pil"
    callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None
    callback_steps: Optional[int] = 1
    skip_steps: Optional[List[int]] = None
    flag_cache: int = None


class MindIEStableDiffusionPipeline(StableDiffusionPipeline, BasePipeline):
    def parse_args(self, args):
        super(BasePipeline, self).__init__()
        self.args = args
        self.soc_version = check_soc_version(args.soc)

        if isinstance(args.device, list):
            self.device_0, self.device_1 = args.device
            logging.info('Using parallel inferencing on device %d and %d', self.device_0, self.device_1)
        else:
            self.device_0 = args.device

    def denoising_ddim(self, text_embeddings, latents, pipe_params, do_classifier_free_guidance, stream):
        cache = None
        if self.args.parallel:
            skip_flag = torch.ones([1], dtype=torch.long)
            cache_flag = torch.zeros([1], dtype=torch.long)
        else:
            skip_flag = torch.ones([1], dtype=torch.long).to(f'npu:{self.device_0}')
            cache_flag = torch.zeros([1], dtype=torch.long).to(f'npu:{self.device_0}')

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            if i == 50:
                break

            # expand the latents if we are doing classifier free guidance
            with mindietorch.npu.stream(stream):
                latent_model_input = self.compiled_cat(latents, t.to(torch.float32)[None].to(f'npu:{self.device_0}'))

            t_npu = t[None].to(f'npu:{self.device_0}')
            text_embeddings_npu = text_embeddings.to(f'npu:{self.device_0}')

            if pipe_params.flag_cache:
                if pipe_params.skip_steps[i]:
                    with mindietorch.npu.stream(stream):
                        noise_pred = self.compiled_unet_skip(latent_model_input,
                                                             t_npu,
                                                             text_embeddings_npu,
                                                             skip_flag,
                                                             cache)
                else:
                    with mindietorch.npu.stream(stream):
                        outputs = self.compiled_unet_cache(latent_model_input,
                                                           t_npu,
                                                           text_embeddings_npu,
                                                           cache_flag,
                                                           )
                    noise_pred = outputs[0]
                    cache = outputs[1]
            else:
                with mindietorch.npu.stream(stream):
                    noise_pred = self.compiled_unet(latent_model_input, t_npu, text_embeddings_npu)

            # perform guidance
            # compute the previous noisy sample x_t -> x_t-1
            start = time.time()
            if do_classifier_free_guidance:
                x = np.array(i, dtype=np.int64)
                y = torch.from_numpy(x).long()

                with mindietorch.npu.stream(stream):
                    latents = self.compiled_scheduler(
                        noise_pred,
                        t_npu,
                        latents,
                        y[None].to(f'npu:{self.device_0}'))

            # call the callback, if provided
            if pipe_params.callback is not None and i % pipe_params.callback_steps == 0:
                pipe_params.callback(i, t, latents)
            stream.synchronize()

        return latents

    def denoising_ddim_parallel(self, text_embeddings, latents, pipe_params, do_classifier_free_guidance, stream):
        cache = None
        if self.args.parallel:
            skip_flag = torch.ones([1], dtype=torch.long)
            cache_flag = torch.zeros([1], dtype=torch.long)
        else:
            skip_flag = torch.ones([1], dtype=torch.long).to(f'npu:{self.device_0}')
            cache_flag = torch.zeros([1], dtype=torch.long).to(f'npu:{self.device_0}')

        if self.use_parallel_inferencing and do_classifier_free_guidance:
            # Split embeddings
            text_embeddings, text_embeddings_2 = text_embeddings.chunk(2)

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            if i == 50:
                break
            # expand the latents if we are doing classifier free guidance
            if not self.use_parallel_inferencing and do_classifier_free_guidance:
                latent_model_input = torch.cat([latents] * 2)
            else:
                latent_model_input = latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # predict the noise residual
            if self.use_parallel_inferencing and do_classifier_free_guidance:
                if pipe_params.flag_cache:
                    self.unet_bg_cache.infer_asyn([
                        latent_model_input.numpy(),
                        t[None].numpy().astype(np.int64),
                        text_embeddings_2.numpy(),
                        skip_flag.numpy(),
                    ],
                    pipe_params.skip_steps[i])
                else:
                    self.unet_bg.infer_asyn([
                        latent_model_input.numpy(),
                        t[None].numpy().astype(np.int64),
                        text_embeddings_2.numpy(),
                    ])

            latent_model_input_npu = latent_model_input.to(f'npu:{self.device_0}')
            t_npu = t.to(torch.int64)[None].to(f'npu:{self.device_0}')
            text_embeddings_npu = text_embeddings.to(f'npu:{self.device_0}')

            if pipe_params.flag_cache:
                with mindietorch.npu.stream(stream):
                    if (pipe_params.skip_steps[i]):
                        noise_pred = self.compiled_unet_skip(latent_model_input_npu,
                                                                t_npu,
                                                                text_embeddings_npu,
                                                                skip_flag.to(f'npu:{self.device_0}'),
                                                                cache)
                    else:
                        outputs = self.compiled_unet_cache(latent_model_input_npu,
                                                            t_npu,
                                                            text_embeddings_npu,
                                                            cache_flag.to(f'npu:{self.device_0}'),
                                                            )
                        noise_pred = outputs[0]
                        cache = outputs[1]
                    stream.synchronize()
            else:
                with mindietorch.npu.stream(stream):
                    noise_pred = self.compiled_unet(latent_model_input_npu, t_npu, text_embeddings_npu)
                    stream.synchronize()

            # perform guidance
            # compute the previous noisy sample x_t -> x_t-1
            if do_classifier_free_guidance:
                if self.use_parallel_inferencing:
                    if pipe_params.flag_cache:
                        if (pipe_params.skip_steps[i]):
                            noise_pred_text = torch.from_numpy(self.unet_bg_cache.wait_and_get_outputs()[0])
                        else:
                            out = self.unet_bg_cache.wait_and_get_outputs()
                            noise_pred_text = torch.from_numpy(out[0])
                    else:
                        noise_pred_text = torch.from_numpy(self.unet_bg.wait_and_get_outputs()[0])
                else:
                    noise_pred, noise_pred_text = noise_pred.chunk(2)

                x = np.array(i, dtype=np.int64)
                y = torch.from_numpy(x).long()

                latents = self.compiled_scheduler(
                                noise_pred.to(f'npu:{self.device_0}'),
                                noise_pred_text.to(f'npu:{self.device_0}'),
                                t[None].to(f'npu:{self.device_0}'),
                                latents.to(f'npu:{self.device_0}'),
                                y[None].to(f'npu:{self.device_0}')).to('cpu')

            # call the callback, if provided
            if pipe_params.callback is not None and i % pipe_params.callback_steps == 0:
                pipe_params.callback(i, t, latents)

        return latents

    def infer(
            self,
            pipe_params: PipelineInferParam,
            prompt: Union[str, List[str]],
            height: Optional[int] = None,
            width: Optional[int] = None,
            **kwargs,
    ):
        # 0. Default height and width to unet
        global P1_TIME, P2_TIME, P3_TIME, SCHEDULER_TIME
        start1 = time.time()
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(prompt, height, width, pipe_params.callback_steps)

        # 2. Define call parameters
        batch_size = 1 if isinstance(prompt, str) else len(prompt)
        device = self._execution_device
        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = pipe_params.guidance_scale > 1.0

        # check compile
        if not self.is_init:
            logging.error("Pipeline has not been compiled.")
            raise ValueError

        # 3. Encode input prompt
        text_embeddings = self.encode_prompt(prompt, pipe_params.num_images_per_prompt,
                                              do_classifier_free_guidance,
                                              pipe_params.negative_prompt)

        text_embeddings_dtype = text_embeddings.dtype
        P1_TIME += time.time() - start1
        start2 = time.time()
        # 4. Prepare timesteps
        self.scheduler.set_timesteps(pipe_params.num_inference_steps, device=device)

        # 5. Prepare latent variables
        num_channels_latents = self.unet.in_channels
        latents = self.prepare_latents(batch_size * pipe_params.num_images_per_prompt,
                                       num_channels_latents, height, width,
                                       text_embeddings_dtype, device,
                                       pipe_params.generator, pipe_params.latents)

        # 6. Prepare extra step kwargs.
        extra_step_kwargs = self.prepare_extra_step_kwargs(pipe_params.generator, pipe_params.eta)

        # 7. Denoising loop
        global UNET_TIME
        global VAE_TIME
        if self.use_parallel_inferencing and do_classifier_free_guidance:
            # Split embeddings
            text_embeddings, text_embeddings_2 = text_embeddings.chunk(2)

        cache = None
        if self.args.parallel:
            skip_flag = torch.ones([1], dtype=torch.long)
            cache_flag = torch.zeros([1], dtype=torch.long)
        else:
            skip_flag = torch.ones([1], dtype=torch.long).to(f'npu:{self.device_0}')
            cache_flag = torch.zeros([1], dtype=torch.long).to(f'npu:{self.device_0}')
        stream = mindietorch.npu.Stream(f'npu:{self.device_0}')

        for i, t in enumerate(self.progress_bar(self.scheduler.timesteps)):
            if i == 50:
                break

            # expand the latents if we are doing classifier free guidance
            if not self.use_parallel_inferencing and do_classifier_free_guidance:
                latent_model_input = torch.cat([latents] * 2)
            else:
                latent_model_input = latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

            # predict the noise residual
            if self.use_parallel_inferencing and do_classifier_free_guidance:
                if pipe_params.flag_cache:
                    self.unet_bg_cache.infer_asyn([
                        latent_model_input.numpy(),
                        t[None].numpy().astype(np.int64),
                        text_embeddings_2.numpy(),
                        skip_flag.numpy(),
                    ],
                        pipe_params.skip_steps[i])
                else:
                    self.unet_bg.infer_asyn([
                        latent_model_input.numpy(),
                        t[None].numpy().astype(np.int64),
                        text_embeddings_2.numpy(),
                    ])

            latent_model_input_npu = latent_model_input.to(f'npu:{self.device_0}')
            t_npu = t.to(torch.int64)[None].to(f'npu:{self.device_0}')
            text_embeddings_npu = text_embeddings.to(f'npu:{self.device_0}')

            start = time.time()
            if pipe_params.flag_cache:
                if pipe_params.skip_steps[i]:
                    skip_flag_arg = skip_flag.to(f'npu:{self.device_0}') if self.args.parallel else skip_flag
                    noise_pred = self.compiled_unet_skip(latent_model_input_npu,
                                                        t_npu,
                                                        text_embeddings_npu,
                                                        skip_flag_arg,
                                                        cache).to('cpu')
                else:
                    cache_flag_arg = cache_flag.to(f'npu:{self.device_0}') if self.args.parallel else skip_flag
                    outputs = self.compiled_unet_cache(latent_model_input_npu,
                                                    t_npu,
                                                    text_embeddings_npu,
                                                    cache_flag_arg,
                                                    )
                    noise_pred = outputs[0].to('cpu')
                    cache = outputs[1]
            else:
                if self.args.parallel:
                    noise_pred = self.compiled_unet(latent_model_input_npu,
                                                    t_npu,
                                                    text_embeddings_npu).to('cpu')
                else:
                    with mindietorch.npu.stream(stream):
                        noise_pred = self.compiled_unet(latent_model_input_npu,
                                                        t_npu,
                                                        text_embeddings_npu).to('cpu')
            UNET_TIME += time.time() - start

            # perform guidance
            start = time.time()
            if do_classifier_free_guidance:
                if self.use_parallel_inferencing:
                    if pipe_params.flag_cache:
                        if (pipe_params.skip_steps[i]):
                            noise_pred_text = torch.from_numpy(self.unet_bg_cache.wait_and_get_outputs()[0])
                        else:
                            out = self.unet_bg_cache.wait_and_get_outputs()
                            noise_pred_text = torch.from_numpy(out[0])
                    else:
                        noise_pred_text = torch.from_numpy(self.unet_bg.wait_and_get_outputs()[0])
                else:
                    noise_pred, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred + pipe_params.guidance_scale * (noise_pred_text - noise_pred)

            # compute the previous noisy sample x_t -> x_t-1
            latents = self.scheduler.step(noise_pred, t, latents,
                                          **extra_step_kwargs).prev_sample

            # call the callback, if provided
            if pipe_params.callback is not None and i % pipe_params.callback_steps == 0:
                pipe_params.callback(i, t, latents)
            SCHEDULER_TIME += time.time() - start

        # 8. Post-processing
        P2_TIME += time.time() - start2
        start3 = time.time()

        # run inference
        start = time.time()
        image = self.compiled_vae_model(latents.to(f'npu:{self.device_0}')).to('cpu')
        VAE_TIME += time.time() - start

        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloa16
        image = image.clamp(0, 1).float().numpy()

        # 9. Run safety checker
        has_nsfw_concept = False

        # 10. Convert to PIL
        if pipe_params.output_type == "pil":
            image = self.numpy_to_pil(image)
        P3_TIME += time.time() - start3
        return (image, has_nsfw_concept)

    @torch.no_grad()
    def infer_ddim(
            self,
            pipe_params: PipelineInferParam,
            prompt: Union[str, List[str]],
            height: Optional[int] = None,
            width: Optional[int] = None,
            **kwargs,
    ):
        r"""
        Function invoked when calling the pipeline for generation.

        Args:
            pipe_params ('PipelineInferParam'):
                The parameters dataclass that pipeline-infer needed, include num_inference_steps/guidance_scale/
                negative_prompt/num_images_per_prompt/eta/generator/latents/output_type/return_dict/callback_steps etc.
            prompt (`str` or `List[str]`):
                The prompt or prompts to guide the image generation.
            height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The height in pixels of the generated image.
            width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The width in pixels of the generated image.

        Returns:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] or `tuple`:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] if `return_dict` is True, otherwise a `tuple.
            When returning a tuple, the first element is a list with the generated images, and the second element is a
            list of `bool`s denoting whether the corresponding generated image likely represents "not-safe-for-work"
            (nsfw) content, according to the `safety_checker`.
        """
        # 0. Default height and width to unet
        global P1_TIME, P2_TIME, P3_TIME, SCHEDULER_TIME
        start1 = time.time()
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(prompt, height, width, pipe_params.callback_steps)

        # 2. Define call parameters
        batch_size = 1 if isinstance(prompt, str) else len(prompt)
        device = self._execution_device
        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = pipe_params.guidance_scale > 1.0

        # check compile
        if not self.is_init:
            logging.error("Pipeline has not been compiled.")
            raise ValueError

        # 3. Encode input prompt
        text_embeddings = self.encode_prompt(prompt, pipe_params.num_images_per_prompt,
                                              do_classifier_free_guidance,
                                              pipe_params.negative_prompt)

        text_embeddings_dtype = text_embeddings.dtype
        P1_TIME += time.time() - start1
        start2 = time.time()
        # 4. Prepare timesteps
        self.scheduler.set_timesteps(pipe_params.num_inference_steps, device=device)

        # 5. Prepare latent variables
        num_channels_latents = self.unet.in_channels
        if not self.args.parallel:
            latents = self.prepare_latents(batch_size * pipe_params.num_images_per_prompt,
                                           num_channels_latents, height, width,
                                           text_embeddings_dtype, device,
                                           pipe_params.generator, pipe_params.latents).to(f'npu:{self.device_0}')
        else:
            latents = self.prepare_latents(batch_size * pipe_params.num_images_per_prompt,
                                           num_channels_latents, height, width,
                                           text_embeddings_dtype, device,
                                           pipe_params.generator, pipe_params.latents)

        # 7. Denoising loop
        global UNET_TIME
        global VAE_TIME
        stream = mindietorch.npu.Stream(f'npu:{self.device_0}')
        if not self.args.parallel:
            latents = self.denoising_ddim(text_embeddings, latents, pipe_params, do_classifier_free_guidance, stream)
        else:
            latents = self.denoising_ddim_parallel(text_embeddings, latents, pipe_params,
                                                   do_classifier_free_guidance, stream)

        # 8. Post-processing
        P2_TIME += time.time() - start2
        start3 = time.time()

        # run inference
        start = time.time()
        if self.args.parallel:
            image = self.compiled_vae_model(latents.to(f'npu:{self.device_0}')).to('cpu')
        else:
            with mindietorch.npu.stream(stream):
                image = self.compiled_vae_model(latents).to('cpu')
        VAE_TIME += time.time() - start

        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloa16
        image = image.clamp(0, 1).float().numpy()

        # 9. Run safety checker
        has_nsfw_concept = False

        # 10. Convert to PIL
        if pipe_params.output_type == "pil":
            image = self.numpy_to_pil(image)
        P3_TIME += time.time() - start3
        return (image, has_nsfw_concept)

    def encode_prompt(
            self,
            prompt,
            num_images_per_prompt,
            do_classifier_free_guidance,
            negative_prompt,
    ):
        r"""
        Encodes the prompt into text encoder hidden states.

        Args:
            prompt (`str` or `list(int)`):
                prompt to be encoded
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            do_classifier_free_guidance (`bool`):
                whether to use classifier free guidance or not
            negative_prompt (`str` or `List[str]`):
                The prompt or prompts not to guide the image generation. Ignored when not using guidance (i.e., ignored
                if `guidance_scale` is less than `1`).
        """
        batch_size = len(prompt) if isinstance(prompt, list) else 1

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt")
        text_input_ids = text_inputs.input_ids
        untruncated_ids = self.tokenizer(prompt,
                                         padding="max_length",
                                         return_tensors="pt").input_ids

        if not torch.equal(text_input_ids, untruncated_ids):
            removed_text = self.tokenizer.batch_decode(
                untruncated_ids[:, self.tokenizer.model_max_length - 1:-1])
            logging.warning("[warning] The following part of your input was truncated"
                  " because CLIP can only handle sequences up to"
                  " %d text: %s", self.tokenizer.model_max_length, removed_text)

        # run inference
        self.text_encoder.eval()
        global CLIP_TIME
        start = time.time()
        text_embeddings = self.compiled_clip_model(text_input_ids.to(f'npu:{self.device_0}')).to('cpu')
        CLIP_TIME += time.time() - start

        # duplicate text embeddings for each generation per prompt, using mps friendly method
        bs_embed, seq_len, _ = text_embeddings.shape
        text_embeddings = text_embeddings.repeat(1, num_images_per_prompt, 1)
        text_embeddings = text_embeddings.view(
            bs_embed * num_images_per_prompt, seq_len, -1)

        # get unconditional embeddings for classifier free guidance
        if do_classifier_free_guidance:
            uncond_tokens: List[str]
            if negative_prompt is None:
                uncond_tokens = [""] * batch_size
            elif type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}.")
            elif isinstance(negative_prompt, str):
                uncond_tokens = [negative_prompt]
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`.")
            else:
                uncond_tokens = negative_prompt

            max_length = text_input_ids.shape[-1]
            uncond_input = self.tokenizer(uncond_tokens,
                                          padding="max_length",
                                          max_length=max_length,
                                          truncation=True,
                                          return_tensors="pt")

            # run inference
            start = time.time()
            uncond_embeddings = self.compiled_clip_model(uncond_input.input_ids.to(f'npu:{self.device_0}')).to('cpu')
            CLIP_TIME += time.time() - start

            # duplicate unconditional embeddings for each generation per prompt, using mps friendly method
            seq_len = uncond_embeddings.shape[1]
            uncond_embeddings = uncond_embeddings.repeat(
                1, num_images_per_prompt, 1)
            uncond_embeddings = uncond_embeddings.view(
                batch_size * num_images_per_prompt, seq_len, -1)

            # For classifier free guidance, we need to do two forward passes.
            # Here we concatenate the unconditional and text embeddings into a single batch
            # to avoid doing two forward passes
            text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        return text_embeddings

    def forward(
            self,
            pipe_params: PipelineInferParam,
            prompt: Union[str, List[str]],
            height: Optional[int] = None,
            width: Optional[int] = None,
            **kwargs,
    ):
        if self.args.scheduler == "DDIM":
            return self.infer_ddim(pipe_params, prompt, height, width)
        else:
            return self.infer(pipe_params, prompt, height, width)
