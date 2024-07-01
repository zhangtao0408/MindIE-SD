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
from diffusers import StableDiffusionXLPipeline
from diffusers.loaders import TextualInversionLoaderMixin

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
class XLPipelineInferParam:
    num_inference_steps: int = 50
    denoising_end: Optional[float] = None
    guidance_scale: float = 7.5
    negative_prompt: Optional[Union[str, List[str]]] = None
    negative_prompt_2: Optional[Union[str, List[str]]] = None
    num_images_per_prompt: Optional[int] = 1
    eta: float = 0.0
    generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None
    latents: Optional[torch.FloatTensor] = None
    prompt_embeds: Optional[torch.FloatTensor] = None
    negative_prompt_embeds: Optional[torch.FloatTensor] = None
    pooled_prompt_embeds: Optional[torch.FloatTensor] = None
    negative_pooled_prompt_embeds: Optional[torch.FloatTensor] = None
    output_type: Optional[str] = "pil"
    callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None
    callback_steps: int = 1
    cross_attention_kwargs: Optional[dict[str, any]] = None
    guidance_rescale: float = 0.0
    original_size: Optional[tuple[int, int]] = None
    crops_coords_top_left: tuple[int, int] = (0, 0)
    target_size: Optional[tuple[int, int]] = None
    negative_original_size: Optional[tuple[int, int]] = None
    negative_crops_coords_top_left: tuple[int, int] = (0, 0)
    negative_target_size: Optional[tuple[int, int]] = None
    clip_skip: Optional[int] = None
    skip_steps: Optional[List[int]] = None
    flag_cache: int = None


class MindIEStableDiffusionXLPipeline(StableDiffusionXLPipeline, BasePipeline):
    def parse_args(self, args):
        super(BasePipeline, self).__init__()
        self.args = args
        self.soc_version = check_soc_version(args.soc)
        if isinstance(args.device, list) and len(args.device) == 2:
            self.device_0, self.device_1 = args.device
            logging.info('Using parallel inferencing on device %d and %d', self.device_0, self.device_1)
        else:
            self.device_0 = args.device

        self.data = None
        if self.args.save_unet_input:
            self.data = {'use_cache': self.args.use_cache, 'parallel': isinstance(self.args.device, list)}

    def encode_prompt(
            self,
            prompt,
            prompt_2,
            num_images_per_prompt,
            do_classifier_free_guidance,
            negative_prompt,
            negative_prompt_2,
            lora_scale,
            clip_skip
    ):
        r"""
        Encodes the prompt into text encoder hidden states.
        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in both text-encoders
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            do_classifier_free_guidance (`bool`):
                whether to use classifier free guidance or not
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `guidance_scale` is
                less than `1`).
            negative_prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation to be sent to `tokenizer_2` and
                `text_encoder_2`. If not defined, `negative_prompt` is used in both text-encoders
            lora_scale (`float`, *optional*):
                A lora scale that will be applied to all LoRA layers of the text encoder if LoRA layers are loaded.
            clip_skip (`int`, *optional*):
                Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
                the output of the pre-final layer will be used for computing the prompt embeddings.
        """
        prompt = [prompt] if isinstance(prompt, str) else prompt

        if prompt is not None:
            batch_size = len(prompt)
        else:
            logging.error("prompt is None, please check")
            raise ValueError

        # Define tokenizers and text encoders
        tokenizers = [self.tokenizer, self.tokenizer_2] if self.tokenizer is not None else [self.tokenizer_2]
        text_encoders = (
            [self.compiled_clip_model, self.compiled_clip_model_2] if self.compiled_clip_model is not None
            else [self.compiled_clip_model_2]
        )

        prompt_2 = prompt_2 or prompt
        prompt_2 = [prompt_2] if isinstance(prompt_2, str) else prompt_2

        # textual inversion: procecss multi-vector tokens if necessary
        prompt_embeds_list = []
        prompts = [prompt, prompt_2]
        # flag = 0
        for prompt, tokenizer, text_encoder in zip(prompts, tokenizers, text_encoders):
            if isinstance(self, TextualInversionLoaderMixin):
                prompt = self.maybe_convert_prompt(prompt, tokenizer)
            text_inputs = tokenizer(
                prompt,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )

            text_input_ids = text_inputs.input_ids
            untruncated_ids = tokenizer(prompt, padding="longest", return_tensors="pt").input_ids
            if untruncated_ids.shape[-1] >= text_input_ids.shape[-1] and not torch.equal(
                    text_input_ids, untruncated_ids
            ):
                removed_text = tokenizer.batch_decode(untruncated_ids[:, tokenizer.model_max_length - 1: -1])
                logging.warning(
                    "The following part of your input was truncated because CLIP can only handle sequences up to"
                    " %d tokens: %s", tokenizer.model_max_length, removed_text
                )

            # We are only ALWAYS interested in the pooled output of the final text encoder
            global CLIP_TIME
            start = time.time()
            prompt_embeds_npu = text_encoder(text_input_ids.to(f'npu:{self.device_0}'))
            pooled_prompt_embeds = prompt_embeds_npu[0].to('cpu')
            CLIP_TIME += time.time() - start

            if clip_skip is None:
                prompt_embeds = prompt_embeds_npu[2][-2].to('cpu')
            else:
                # "2" because SDXL always indexes from the penultimate layer.????待定
                prompt_embeds = prompt_embeds_npu.hidden_states[-(clip_skip + 2)]

            prompt_embeds_list.append(prompt_embeds)
        prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)

        # get unconditional embeddings for classifier free guidance
        zero_out_negative_prompt = negative_prompt is None and self.config.force_zeros_for_empty_prompt
        if do_classifier_free_guidance and zero_out_negative_prompt:
            negative_prompt_embeds = torch.zeros_like(prompt_embeds)
            negative_pooled_prompt_embeds = torch.zeros_like(pooled_prompt_embeds)
        elif do_classifier_free_guidance:
            negative_prompt = negative_prompt or ""
            negative_prompt_2 = negative_prompt_2 or negative_prompt

            # normalize str to list
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt
            negative_prompt_2 = (
                batch_size * [negative_prompt_2] if isinstance(negative_prompt_2, str) else negative_prompt_2
            )

            uncond_tokens: List[str]
            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} !="
                    f" {type(prompt)}."
                )
            elif batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`:"
                    f" {prompt} has batch size {batch_size}. Please make sure that passed `negative_prompt` matches"
                    " the batch size of `prompt`."
                )
            else:
                uncond_tokens = [negative_prompt, negative_prompt_2]

            negative_prompt_embeds_list = []
            for negative_prompt, tokenizer, text_encoder in zip(uncond_tokens, tokenizers, text_encoders):
                if isinstance(self, TextualInversionLoaderMixin):
                    negative_prompt = self.maybe_convert_prompt(negative_prompt, tokenizer)

                max_length = prompt_embeds.shape[1]
                uncond_input = tokenizer(
                    negative_prompt,
                    padding="max_length",
                    max_length=max_length,
                    truncation=True,
                    return_tensors="pt",
                )

                negative_prompt_embeds = text_encoder(uncond_input.input_ids.to(f'npu:{self.device_0}'))[0].to('cpu')
                # We are only ALWAYS interested in the pooled output of the final text encoder
                negative_prompt_embeds = [torch.from_numpy(text) for text in negative_prompt_embeds]
                negative_pooled_prompt_embeds = negative_prompt_embeds[0]
                negative_prompt_embeds = negative_prompt_embeds.hidden_states[-2]

                negative_prompt_embeds_list.append(negative_prompt_embeds)
            negative_prompt_embeds = torch.concat(negative_prompt_embeds_list, dim=-1)

        prompt_embeds = prompt_embeds.to(dtype=self.text_encoder_2.dtype, device="cpu")
        bs_embed, seq_len, _ = prompt_embeds.shape
        # duplicate text embeddings for each generation per prompt, using mps friendly method
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(bs_embed * num_images_per_prompt, seq_len, -1)

        if do_classifier_free_guidance:
            # duplicate unconditional embeddings for each generation per prompt, using mps friendly method
            seq_len = negative_prompt_embeds.shape[1]
            negative_prompt_embeds = negative_prompt_embeds.to(dtype=self.text_encoder_2.dtype, device="cpu")
            negative_prompt_embeds = negative_prompt_embeds.repeat(1, num_images_per_prompt, 1)
            negative_prompt_embeds = negative_prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

        pooled_prompt_embeds = pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
            bs_embed * num_images_per_prompt, -1
        )
        if do_classifier_free_guidance:
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.repeat(1, num_images_per_prompt).view(
                bs_embed * num_images_per_prompt, -1
            )

        return prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds

    @torch.no_grad()
    def forward(
            self,
            pipe_params: XLPipelineInferParam,
            prompt: Union[str, List[str]],
            prompt_2: Optional[Union[str, List[str]]],
            height: Optional[int] = None,
            width: Optional[int] = None,
    ):
        r"""
        Function invoked when calling the pipeline for generation.
        Args:
            pipe_params ('XLPipelineInferParam'):
                The parameters dataclass that xlpipeline-infer needed, include num_inference_steps/guidance_scale/
                negative_prompt/... etc.
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
            prompt_2 (`str` or `List[str]`, *optional*):
                The prompt or prompts to be sent to the `tokenizer_2` and `text_encoder_2`. If not defined, `prompt` is
                used in both text-encoders
            height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The height in pixels of the generated image. This is set to 1024 by default for the best results.
                Anything below 512 pixels won't work well for
                [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
                and checkpoints that are not specifically fine-tuned on low resolutions.
            width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The width in pixels of the generated image. This is set to 1024 by default for the best results.
                Anything below 512 pixels won't work well for
        """
        global P1_TIME, P2_TIME, P3_TIME
        start = time.time()

        # 0. Default height and width to unet
        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor
        original_size = pipe_params.original_size or (height, width)
        target_size = pipe_params.target_size or (height, width)

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            prompt_2,
            height,
            width,
            pipe_params.callback_steps,
            pipe_params.negative_prompt,
            pipe_params.negative_prompt_2,
            pipe_params.prompt_embeds,
            pipe_params.negative_prompt_embeds,
            pipe_params.pooled_prompt_embeds,
            pipe_params.negative_pooled_prompt_embeds,
        )

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = pipe_params.prompt_embeds.shape[0]

        device = self._execution_device
        do_classifier_free_guidance = pipe_params.guidance_scale > 1.0
        # 3. Encode input prompt
        lora_scale = pipe_params.cross_attention_kwargs.get("scale", None) \
            if pipe_params.cross_attention_kwargs is not None else None

        (
            prompt_embeds,
            negative_prompt_embeds,
            pooled_prompt_embeds,
            negative_pooled_prompt_embeds,
        ) = self.encode_prompt(
            prompt=prompt,
            prompt_2=prompt_2,
            num_images_per_prompt=pipe_params.num_images_per_prompt,
            do_classifier_free_guidance=do_classifier_free_guidance,
            negative_prompt=pipe_params.negative_prompt,
            negative_prompt_2=pipe_params.negative_prompt_2,
            lora_scale=lora_scale,
            clip_skip=pipe_params.clip_skip,
        )
        P1_TIME += time.time() - start
        start1 = time.time()

        # 4. Prepare timesteps
        self.scheduler.set_timesteps(pipe_params.num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 5. Prepare latent variables
        num_channels_latents = self.unet.config.in_channels
        latents = self.prepare_latents(
            batch_size * pipe_params.num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            pipe_params.generator,
            pipe_params.latents,
        )

        # 6. Prepare extra step kwargs.
        extra_step_kwargs = self.prepare_extra_step_kwargs(pipe_params.generator, pipe_params.eta)

        # 7. Prepare added time ids & embeddings
        add_text_embeds = pooled_prompt_embeds

        add_time_ids = self._get_add_time_ids(
            original_size,
            pipe_params.crops_coords_top_left,
            target_size,
            dtype=prompt_embeds.dtype,
            text_encoder_projection_dim=self.text_encoder_2.config.projection_dim
        )
        if pipe_params.negative_original_size is not None and pipe_params.negative_target_size is not None:
            negative_add_time_ids = self._get_add_time_ids(
                pipe_params.negative_original_size,
                pipe_params.negative_crops_coords_top_left,
                pipe_params.negative_target_size,
                dtype=prompt_embeds.dtype,
            )
        else:
            negative_add_time_ids = add_time_ids

        if not self.args.parallel and do_classifier_free_guidance:
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds], dim=0)
            add_text_embeds = torch.cat([negative_pooled_prompt_embeds, add_text_embeds], dim=0)
            add_time_ids = torch.cat([negative_add_time_ids, add_time_ids], dim=0)

        if self.args.parallel and self.args.use_cache:
            negative_prompt_embeds = negative_prompt_embeds.to(device)
            negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.to(device)
            negative_add_time_ids = \
                negative_add_time_ids.to(device).repeat(batch_size * pipe_params.num_images_per_prompt, 1)

        prompt_embeds = prompt_embeds.to(device)
        add_text_embeds = add_text_embeds.to(device)
        add_time_ids = add_time_ids.to(device).repeat(batch_size * pipe_params.num_images_per_prompt, 1)

        # 8. Denoising loop
        num_warmup_steps = max(len(timesteps) - pipe_params.num_inference_steps * self.scheduler.order, 0)
        logging.info("num of warmup steps is: %d", num_warmup_steps)
        # 8.1 Apply denoising_end
        if (
                pipe_params.denoising_end is not None
                and isinstance(pipe_params.denoising_end, float)
                and 0 < pipe_params.denoising_end < 1
        ):
            discrete_timestep_cutoff = int(
                round(
                    self.scheduler.config.num_train_timesteps
                    - (pipe_params.denoising_end * self.scheduler.config.num_train_timesteps)
                )
            )
            num_inference_steps = len(list(filter(lambda ts: ts >= discrete_timestep_cutoff, timesteps)))
            timesteps = timesteps[:num_inference_steps]

        global UNET_TIME
        global VAE_TIME
        cache = None
        skip_flag = torch.ones([1], dtype=torch.long)
        cache_flag = torch.zeros([1], dtype=torch.long)

        if not self.args.parallel:
            for i, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance
                if latents.is_cpu:
                    latent_model_input = torch.cat([latents] * 2)
                    latent_model_input = self.scheduler.scale_model_input(latent_model_input, t).to(
                        f'npu:{self.device_0}')

                start = time.time()
                if pipe_params.flag_cache:
                    if pipe_params.skip_steps[i]:
                        if self.data is not None and 'skip' not in self.data:
                            self.data['skip'] = (latent_model_input.to('cpu'),
                                                 t.to(torch.int64)[None].to('cpu'),
                                                 prompt_embeds.to('cpu'),
                                                 add_text_embeds.to('cpu'),
                                                 add_time_ids.to('cpu'),
                                                 skip_flag.to('cpu'),
                                                 cache.to('cpu'))
                        noise_pred = self.compiled_unet_skip(latent_model_input,
                                                             t.to(torch.int64)[None].to(f'npu:{self.device_0}'),
                                                             prompt_embeds.to(f'npu:{self.device_0}'),
                                                             add_text_embeds.to(f'npu:{self.device_0}'),
                                                             add_time_ids.to(f'npu:{self.device_0}'),
                                                             skip_flag.to(f'npu:{self.device_0}'),
                                                             cache, )
                    else:
                        if self.data is not None and 'cache' not in self.data:
                            self.data['cache'] = (latent_model_input.to('cpu'),
                                                  t.to(torch.int64)[None].to('cpu'),
                                                  prompt_embeds.to('cpu'),
                                                  add_text_embeds.to('cpu'),
                                                  add_time_ids.to('cpu'),
                                                  cache_flag.to('cpu'))
                        outputs = self.compiled_unet_cache(latent_model_input,
                                                           t.to(torch.int64)[None].to(f'npu:{self.device_0}'),
                                                           prompt_embeds.to(f'npu:{self.device_0}'),
                                                           add_text_embeds.to(f'npu:{self.device_0}'),
                                                           add_time_ids.to(f'npu:{self.device_0}'),
                                                           cache_flag.to(f'npu:{self.device_0}'),
                                                           )
                        noise_pred = outputs[0]
                        cache = outputs[1]
                else:
                    if self.data is not None and 'no_cache' not in self.data:
                        self.data['no_cache'] = (latent_model_input.to('cpu'),
                                                 t.to(torch.int64)[None].to('cpu'),
                                                 prompt_embeds.to('cpu'),
                                                 add_text_embeds.to('cpu'),
                                                 add_time_ids.to('cpu'))
                    noise_pred = self.compiled_unet(latent_model_input,
                                                    t.to(torch.int64)[None].to(f'npu:{self.device_0}'),
                                                    prompt_embeds.to(f'npu:{self.device_0}'),
                                                    add_text_embeds.to(f'npu:{self.device_0}'),
                                                    add_time_ids.to(f'npu:{self.device_0}'))
                UNET_TIME += time.time() - start
                # perform guidance
                if do_classifier_free_guidance:
                    if self.args.scheduler == "DDIM":
                        noise_pred = noise_pred.to('cpu')
                        x = np.array(i, dtype=np.int64)
                        y = torch.from_numpy(x).long()
                        latents = self.compiled_scheduler(
                            noise_pred.to(f'npu:{self.device_0}'),
                            t[None].to(torch.int64).to(f'npu:{self.device_0}'),
                            latents.to(f'npu:{self.device_0}'),
                            y[None].to(f'npu:{self.device_0}')).to('cpu')
                    else:
                        noise_pred = noise_pred.to('cpu')
                        noise_pred, noise_pred_text = noise_pred.chunk(2)
                        noise_pred = noise_pred + pipe_params.guidance_scale * (noise_pred_text - noise_pred)
                        latents = self.scheduler.step(
                            noise_pred, t, latents, **extra_step_kwargs
                        ).prev_sample
        else:
            for i, t in enumerate(timesteps):
                # expand the latents if we are doing classifier free guidance
                if not self.use_parallel_inferencing and do_classifier_free_guidance:
                    latent_model_input = torch.cat([latents] * 2)
                else:
                    latent_model_input = latents
                latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)

                # predict the noise residual
                if self.use_parallel_inferencing and do_classifier_free_guidance:
                    self.unet_bg.infer_asyn([
                        latent_model_input.numpy(),  # [1, 4, 128, 128]
                        t[None].numpy().astype(np.int64),
                        prompt_embeds.to('cpu').numpy(),  # [1, 77, 2048]
                        add_text_embeds.to('cpu').numpy(),  # [1, 1280]
                        add_time_ids.numpy(),  # .astype(torch.long)
                        skip_flag.numpy(),
                    ],
                        pipe_params.skip_steps[i])

                latent_model_input_npu = latent_model_input.to(f'npu:{self.device_0}')  # [1, 4, 128, 128]

                start = time.time()
                if pipe_params.skip_steps[i]:
                    noise_pred_npu = self.compiled_unet_skip(latent_model_input_npu,  # [1, 4, 128, 128]
                                                             t.to(torch.int64)[None].to(f'npu:{self.device_0}'),
                                                             negative_prompt_embeds.to(f'npu:{self.device_0}'),
                                                             # [1, 77, 2048]
                                                             negative_pooled_prompt_embeds.to(
                                                                 f'npu:{self.device_0}'),
                                                             # [1, 1280]
                                                             negative_add_time_ids.to(f'npu:{self.device_0}'),
                                                             skip_flag.to(f'npu:{self.device_0}'),
                                                             cache, )  # if_skip, cache
                    noise_pred = noise_pred_npu  # .to('cpu')
                else:
                    start = time.time()
                    outputs = self.compiled_unet_cache(latent_model_input_npu,
                                                       t.to(torch.int64)[None].to(f'npu:{self.device_0}'),
                                                       negative_prompt_embeds.to(f'npu:{self.device_0}'),
                                                       negative_pooled_prompt_embeds.to(f'npu:{self.device_0}'),
                                                       negative_add_time_ids.to(f'npu:{self.device_0}'),
                                                       cache_flag.to(f'npu:{self.device_0}'),
                                                       )
                    cache = outputs[1]
                    noise_pred = outputs[0]

                UNET_TIME += time.time() - start
                # perform guidance
                if do_classifier_free_guidance:
                    if self.use_parallel_inferencing:
                        if (pipe_params.skip_steps[i]):
                            noise_pred_text = torch.from_numpy(self.unet_bg.wait_and_get_outputs()[0])
                        else:
                            out = self.unet_bg.wait_and_get_outputs()
                            noise_pred_text = torch.from_numpy(out[0])
                    else:
                        noise_pred, noise_pred_text = noise_pred.chunk(2)

                    x = np.array(i, dtype=np.int64)
                    y = torch.from_numpy(x).long()
                    latents = self.compiled_scheduler(  # 2、分别输入两类噪声预测，就可以不用额外增加concat
                        noise_pred.to(f'npu:{self.device_0}'),  # 无条件
                        noise_pred_text.to(f'npu:{self.device_0}'),  # 有条件
                        t[None].to(f'npu:{self.device_0}'),
                        latents.to(f'npu:{self.device_0}'),
                        y[None].to(f'npu:{self.device_0}')).to('cpu')

        P2_TIME = time.time() - start1
        start2 = time.time()
        if not pipe_params.output_type == "latent":
            # make sure the VAE is in float32 mode, as it overflows in float16
            needs_upcasting = self.vae.dtype == torch.float16 and self.vae.config.force_upcast

            if needs_upcasting:
                self.upcast_vae()
                latents = latents.to(next(iter(self.vae.post_quant_conv.parameters())).dtype)
            latents = latents / self.vae.config.scaling_factor
            start = time.time()
            latents = self.vae.post_quant_conv(latents)
            image = self.compiled_vae_model(latents.to(f'npu:{self.device_0}')).to('cpu')
            VAE_TIME += time.time() - start
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()
            # cast back to fp16 if needed
            if needs_upcasting:
                self.vae.to(dtype=torch.float16)
        else:
            image = latents

        if pipe_params.output_type == "pil":
            image = self.numpy_to_pil(image)

        P3_TIME += time.time() - start2
        return (image, None)
