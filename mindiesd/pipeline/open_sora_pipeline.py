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

import html
import os
import re
from pprint import pformat
from typing import Tuple, List
import logging

import ftfy
import torch
import torch_npu
from tqdm import tqdm
from torch import Tensor

from transformers import AutoTokenizer, T5EncoderModel

from .pipeline_utils import OpenSoraPipeline
from ..utils import (
    set_random_seed, append_score_to_prompts, extract_prompts_loop,
    merge_prompt, prepare_multi_resolution_info, split_prompt, is_npu_available)
from ..models import STDiT3, VideoAutoencoder
from ..schedulers import RFlowScheduler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

torch.npu.config.allow_internal_format = False
NUM_FRAMES = 'num_frames'

BAD_PUNCT_REGEX = re.compile(
    r"[" + "#®•©™&@·º½¾¿¡§~" + "\)" + "\(" + "\]" +
    "\[" + "\}" + "\{" + "\|" + "\\" + "\/" + "\*" + r"]{1,}"
)  # noqa
target_image_size = [(720, 1280), (512, 512)]
target_num_frames = [32, 128]
target_fps = [8]
target_output_type = ["latent", "thwc"]
target_dtype = [torch.bfloat16, torch.float16]


class OpenSoraPipeline12(OpenSoraPipeline):

    def __init__(self, text_encoder: T5EncoderModel, tokenizer: AutoTokenizer, transformer: STDiT3,
                 vae: VideoAutoencoder, scheduler: RFlowScheduler,
                 num_frames: int = 32, image_size: Tuple[int, int] = (720, 1280), fps: int = 8,
                 dtype: torch.dtype = torch.bfloat16):

        super().__init__()
        torch.set_grad_enabled(False)

        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.transformer = transformer
        self.vae = vae
        self.scheduler = scheduler
        self.num_frames = num_frames
        self.image_size = image_size
        self.fps = fps

        if is_npu_available():
            self.device = 'npu'
        else:
            self.device = 'cpu'

        self.dtype = dtype
        self.text_encoder.to(self.dtype)
        self.check_init_input()

    @torch.no_grad()
    def __call__(self, prompts=None, seed=42, output_type="latent"):
        self.check_call_input(output_type, prompts, seed)
        stream = torch_npu.npu.Stream(self.device)

        with torch_npu.npu.stream(stream):
            if self.text_encoder.device == torch.device("cpu"):
                self.text_encoder.to(self.device)

        set_random_seed(seed=seed)

        # 1.0 Encode input prompt
        text_encoder_res_list = self._encode_prompt(prompts, self.text_encoder)

        with torch_npu.npu.stream(stream):
            if self.text_encoder.device != torch.device("cpu"):
                self.text_encoder.to('cpu')
        torch.npu.empty_cache()

        input_size = (self.num_frames, *self.image_size)
        latent_size = self.vae.get_latent_size(input_size)

        batch_size = 1
        num_sample = 1

        # == Iter over all samples ==
        all_videos = []
        for i in range(0, len(prompts), batch_size):
            # == prepare batch prompts ==
            batch_prompts = prompts[i: i + batch_size]

            # == multi-resolution info ==
            model_args = prepare_multi_resolution_info(
                'STDiT2', (len(batch_prompts), self.image_size, self.num_frames, self.fps), self.device, self.dtype)

            # == Iter over number of sampling for one prompt ==
            for _ in range(num_sample):
                # == Iter over loop generation ==
                z = torch.randn(len(batch_prompts), self.vae.out_channels,
                                *latent_size, device=self.device, dtype=self.dtype)

                # 2.0 Prepare timesteps
                timesteps = self._retrieve_timesteps(z, additional_args=model_args, )

                samples = self._sample(
                    self.transformer,
                    text_encoder_res_list[i],
                    z=z,
                    timesteps=timesteps,
                    additional_args=model_args,
                )

                del z, timesteps, text_encoder_res_list

                samples = self.vae.decode(samples.to(self.dtype), num_frames=self.num_frames)
            all_videos.append(samples)

            del samples
            torch.npu.empty_cache()

        stream.synchronize()

        if not output_type == "latent":
            videos = self._video_write(all_videos)
            return videos
        else:
            return all_videos

    def check_call_input(self, output_type, prompts, seed):
        if not isinstance(prompts, list):
            raise TypeError(f"prompts must be an instance of list")
        if not isinstance(seed, int):
            raise TypeError(f"seed must be an instance of int")
        if len(prompts) != 1:
            logger.error("prompts len must be 1")
            raise ValueError("prompts len must be 1")
        if output_type not in target_output_type:
            logger.error("output_type not in target_output_type")
            raise ValueError("output_type not in target_output_type")
        if seed < 0:
            logger.error("Seed should be a non-negative integer")
            raise ValueError("Seed should be a non-negative integer")

    def check_init_input(self):
        type_checks = {
            "text_encoder": T5EncoderModel,
            "transformer": STDiT3,
            "vae": VideoAutoencoder,
            "scheduler": RFlowScheduler
        }

        for attr, expected_type in type_checks.items():
            if hasattr(self, attr) and not isinstance(getattr(self, attr), expected_type):
                raise TypeError(f"{attr} must be an instance of {expected_type.name}")
        value_checks = {
            "num_frames": (self.num_frames, target_num_frames),
            "image_size": (self.image_size, target_image_size),
            "fps": (self.fps, target_fps),
            "dtype": (self.dtype, target_dtype)
        }
        for attr, (val, target_vals) in value_checks.items():
            if hasattr(self, attr) and val not in target_vals:
                raise TypeError(f"{attr} must be expected target of {target_vals}")

    def _video_write(self, x):
        x = [x[0][0]]
        x = torch.cat(x, dim=1)
        value_range = (-1, 1)
        low, high = value_range
        x.clamp_(min=low, max=high)
        x.sub_(low).div_(max(high - low, 1e-5))
        x = x.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 3, 0).to("cpu", torch.uint8)
        return x

    def _find_tensor_attributes(self, module: torch.nn.Module) -> List[Tuple[str, Tensor]]:
        tuples = [(k, v) for k, v in module.__dict__.items() if torch.is_tensor(v)]
        return tuples

    def _retrieve_timesteps(self, z, additional_args=None, ):
        # prepare timesteps
        timesteps = [(1.0 - i / self.scheduler.num_sampling_steps) * self.scheduler.num_timesteps
                     for i in range(self.scheduler.num_sampling_steps)]
        if self.scheduler.use_discrete_timesteps:
            timesteps = [int(round(t)) for t in timesteps]
        timesteps = [torch.tensor([t] * z.shape[0], device=self.device) for t in timesteps]

        if self.scheduler.use_timestep_transform:
            timesteps = [self._timestep_transform(t, additional_args,
                                                  num_timesteps=self.scheduler.num_timesteps) for t in timesteps]
        return timesteps

    def _sample(self, model, model_args, z, timesteps, additional_args=None, ):

        if additional_args is not None:
            model_args.update(additional_args)

        for i in tqdm(range(0, len(timesteps), 1)):
            t = timesteps[i]
            model_args['t_idx'] = i

            # classifier-free guidance
            z_in = torch.cat([z, z], 0)
            t = torch.cat([t, t], 0)
            pred = model(z_in, t, **model_args).chunk(2, dim=1)[0]
            z = self.scheduler.step(pred, timesteps, i, z)
        return z

    def _timestep_transform(self, t, model_kwargs, num_timesteps):
        base_resolution = 512 * 512
        scale = 1.0

        t = t / num_timesteps
        resolution = model_kwargs["height"].to(torch.float32) * model_kwargs["width"].to(torch.float32)
        ratio_space = (resolution / base_resolution).sqrt()
        # NOTE: currently, we do not take fps into account
        # NOTE: temporal_reduction is hardcoded, this should be equal to the temporal reduction factor of the vae
        if model_kwargs[NUM_FRAMES][0] == 1:
            num_frames = torch.ones_like(model_kwargs[NUM_FRAMES])
        else:
            num_frames = model_kwargs[NUM_FRAMES] // 17 * 5
        ratio_time = num_frames.sqrt()

        ratio = ratio_space * ratio_time * scale
        new_t = ratio * t / (1 + (ratio - 1) * t)

        new_t = new_t * num_timesteps
        return new_t

    def _encode(self, text):
        caption_embs, emb_masks = self._get_text_embeddings(text)
        caption_embs = caption_embs[:, None]
        return dict(y=caption_embs, mask=emb_masks)

    def _null(self, n):
        null_y = self.transformer.y_embedder.y_embedding[None].repeat(n, 1, 1)[:, None]
        return null_y

    def _get_text_embeddings(self, texts):
        text_tokens_and_mask = self.tokenizer(
            texts,
            max_length=300,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            add_special_tokens=True,
            return_tensors="pt",
        )

        input_ids = text_tokens_and_mask["input_ids"].to(self.device)
        attention_mask = text_tokens_and_mask["attention_mask"].to(self.device)
        with torch.no_grad():
            text_encoder_embs = self.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )["last_hidden_state"].detach()
        return text_encoder_embs, attention_mask

    def _extract_text_res(self, prompts, text_encoder):
        text_encoder_res = self._encode(prompts)
        n = len(prompts)
        y_null = self._null(n)

        text_encoder_res["y"] = torch.cat([text_encoder_res["y"], y_null], 0)
        return text_encoder_res

    def _encode_prompt(self, prompts, text_encoder):
        loop = 1
        cfg_aes = 6.5
        cfg_flow = None
        cfg_camera_motion = None
        text_encoder_res_list = []
        for i in range(len(prompts)):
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
                batched_prompt_segment_list[idx] = [self._text_preprocessing(prompt) for prompt in prompt_segment_list]

            # 4. merge to obtain the final prompt
            batch_prompts = []
            for prompt_segment_list, loop_idx_list in zip(batched_prompt_segment_list, batched_loop_idx_list):
                batch_prompts.append(merge_prompt(prompt_segment_list, loop_idx_list))

            batch_prompts_loop = extract_prompts_loop(batch_prompts)

            text_encoder_res_list.append(self._extract_text_res(batch_prompts_loop, text_encoder))

        return text_encoder_res_list

    def _basic_clean(self, text):
        text = ftfy.fix_text(text)
        text = html.unescape(html.unescape(text))
        return text.strip()

    def _clean_caption(self, caption):
        import urllib.parse as ul

        from bs4 import BeautifulSoup

        caption = str(caption)
        caption = ul.unquote_plus(caption)
        caption = caption.strip().lower()
        caption = re.sub("<person>", "person", caption)
        # urls:
        caption = re.sub(
            r"\b((?:https?:(?:\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\-]+ \
            [.](?:com|co|ru|net|org|edu|gov|it)[\w/-]*\b\/?(?!@)))",  # noqa
            "",
            caption,
        )  # regex for urls
        caption = re.sub(
            r"\b((?:www:(?:\/{1,3}|[a-zA-Z0-9%])|[a-zA-Z0-9.\-]+ \
            [.](?:com|co|ru|net|org|edu|gov|it)[\w/-]*\b\/?(?!@)))",  # noqa
            "",
            caption,
        )  # regex for urls
        # html:
        caption = BeautifulSoup(caption, features="html.parser").text

        # @<nickname>
        caption = re.sub(r"@[\w\d]+\b", "", caption)

        # 31C0—31EF CJK Strokes
        # 31F0—31FF Katakana Phonetic Extensions
        # 3200—32FF Enclosed CJK Letters and Months
        # 3300—33FF CJK Compatibility
        # 3400—4DBF CJK Unified Ideographs Extension A
        # 4DC0—4DFF Yijing Hexagram Symbols
        # 4E00—9FFF CJK Unified Ideographs
        caption = re.sub(r"[\u31c0-\u31ef]+", "", caption)
        caption = re.sub(r"[\u31f0-\u31ff]+", "", caption)
        caption = re.sub(r"[\u3200-\u32ff]+", "", caption)
        caption = re.sub(r"[\u3300-\u33ff]+", "", caption)
        caption = re.sub(r"[\u3400-\u4dbf]+", "", caption)
        caption = re.sub(r"[\u4dc0-\u4dff]+", "", caption)
        caption = re.sub(r"[\u4e00-\u9fff]+", "", caption)
        #######################################################

        # все виды тире / all types of dash --> "-"
        caption = re.sub(
            # noqa
            r"[\u002D\u058A\u05BE\u1400\u1806\u2010-" +
            "\u2015\u2E17\u2E1A\u2E3A\u2E3B\u2E40\u301C\u3030\u30A0\uFE31\uFE32\uFE58\uFE63\uFF0D]+",
            "-",
            caption,
        )

        # кавычки к одному стандарту
        caption = re.sub(r"[`´«»“”¨]", '"', caption)
        caption = re.sub(r"[‘’]", "'", caption)

        # &quot;
        caption = re.sub(r"&quot;?", "", caption)
        # &amp
        caption = re.sub(r"&amp", "", caption)

        # ip adresses:
        caption = re.sub(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", " ", caption)

        # article ids:
        caption = re.sub(r"\d:\d\d\s+$", "", caption)

        # \n
        caption = re.sub(r"\\n", " ", caption)

        # "#123"
        caption = re.sub(r"#\d{1,3}\b", "", caption)
        # "#12345.."
        caption = re.sub(r"#\d{5,}\b", "", caption)
        # "123456.."
        caption = re.sub(r"\b\d{6,}\b", "", caption)
        # filenames:
        caption = re.sub(r"[\S]+\.(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)", "", caption)

        #
        caption = re.sub(r"[\"\']{2,}", r'"', caption)  # """AUSVERKAUFT"""
        caption = re.sub(r"[\.]{2,}", r" ", caption)  # """AUSVERKAUFT"""

        caption = re.sub(BAD_PUNCT_REGEX, r" ", caption)  # ***AUSVERKAUFT***, #AUSVERKAUFT
        caption = re.sub(r"\s+\.\s+", r" ", caption)  # " . "

        # this-is-my-cute-cat / this_is_my_cute_cat
        regex2 = re.compile(r"(?:\-|\_)")
        if len(re.findall(regex2, caption)) > 3:
            caption = re.sub(regex2, " ", caption)

        caption = self._basic_clean(caption)

        caption = re.sub(r"\b[a-zA-Z]{1,3}\d{3,15}\b", "", caption)  # jc6640
        caption = re.sub(r"\b[a-zA-Z]+\d+[a-zA-Z]+\b", "", caption)  # jc6640vc
        caption = re.sub(r"\b\d+[a-zA-Z]+\d+\b", "", caption)  # 6640vc231

        caption = re.sub(r"(worldwide\s+)?(free\s+)?shipping", "", caption)
        caption = re.sub(r"(free\s)?download(\sfree)?", "", caption)
        caption = re.sub(r"\bclick\b\s(?:for|on)\s\w+", "", caption)
        caption = re.sub(r"\b(?:png|jpg|jpeg|bmp|webp|eps|pdf|apk|mp4)(\simage[s]?)?", "", caption)
        caption = re.sub(r"\bpage\s+\d+\b", "", caption)

        caption = re.sub(r"\b\d*[a-zA-Z]+\d+[a-zA-Z]+\d+[a-zA-Z\d]*\b", r" ", caption)  # j2d1a2a...

        caption = re.sub(r"\b\d+\.?\d*[xх×]\d+\.?\d*\b", "", caption)

        caption = re.sub(r"\b\s+\:\s+", r": ", caption)
        caption = re.sub(r"(\D[,\./])\b", r"\1 ", caption)
        caption = re.sub(r"\s+", " ", caption)

        caption.strip()

        caption = re.sub(r"^[\"\']([\w\W]+)[\"\']$", r"\1", caption)
        caption = re.sub(r"^[\'\_,\-\:;]", r"", caption)
        caption = re.sub(r"[\'\_,\-\:\-\+]$", r"", caption)
        caption = re.sub(r"^\.\S+$", "", caption)

        return caption.strip()

    def _text_preprocessing(self, text, use_text_preprocessing: bool = True):
        if use_text_preprocessing:
            # The exact text cleaning as was in the training stage:
            text = self._clean_caption(text)
            text = self._clean_caption(text)
            return text
        else:
            return text.lower().strip()
