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

import sys
sys.path.append('../')

import unittest
from unittest.mock import MagicMock
from transformers import AutoTokenizer, T5EncoderModel
from mindiesd.models import STDiT3, VideoAutoencoder
from mindiesd.schedulers import RFlowScheduler
from mindiesd.pipeline.open_sora_pipeline import OpenSoraPipeline12, MAX_PROMPT_LENGTH


class TestOpenSoraPipeline12(unittest.TestCase):
    def test_prompts_type_invalid(self):
        """
        测试prompts输入类型为None,非List,List但非string时抛出异常
        """
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The input prompts type must be a list of strings"
        with self.assertRaises(Exception) as context:
            prompts0 = None
            result = pipe(prompts0)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts1 = "test promptes"
            result = pipe(prompts1)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts2 = [None]
            result = pipe(prompts2)
        self.assertIn(expected_error_key, str(context.exception))
    
    def test_prompts_list_length_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The length of prompts must be 1"
        with self.assertRaises(Exception) as context:
            prompts0 = []
            result = pipe(prompts0)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts1 = ["prompts0", "prompts1"]
            result = pipe(prompts1)
        self.assertIn(expected_error_key, str(context.exception))
    
    def test_prompts_string_length_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The length of th0 prompts should be"
        with self.assertRaises(Exception) as context:
            prompts0 = [""]
            result = pipe(prompts0)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompt = "p" * MAX_PROMPT_LENGTH
            prompts1 = [prompt]
            result = pipe(prompts1)
        self.assertIn(expected_error_key, str(context.exception))

    def test_seed_type_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The input seed type must be an instance of int"
        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            seed1 = "42"
            result = pipe(prompts, seed=seed1)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            seed2 = 42.0
            result = pipe(prompts, seed=seed2)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            seed3 = [42]
            result = pipe(prompts, seed=seed3)
        self.assertIn(expected_error_key, str(context.exception))

    def test_seed_size_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The input seed must be a non-negative integer"
        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            seed1 = -5
            result = pipe(prompts, seed=seed1)
        self.assertIn(expected_error_key, str(context.exception))

        expected_error_key = "The input seed must be less than or equal to 2**64"
        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            seed2 = 2**64 + 1
            result = pipe(prompts, seed=seed2)
        self.assertIn(expected_error_key, str(context.exception))

    def test_output_type_type_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The input output_type1 type must be an instance of strings"
        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            output_type1 = ["latent", "thwc"]
            result = pipe(prompts, seed=output_type1)
        self.assertIn(expected_error_key, str(context.exception))

        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            output_type2 = 1
            result = pipe(prompts, seed=output_type2)
        self.assertIn(expected_error_key, str(context.exception))

    def test_output_type_value_invalid(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
        expected_error_key = "The input output_type must be latent or thwc"
        with self.assertRaises(Exception) as context:
            prompts = ["test promptes"]
            output_type = "test output_type"
            result = pipe(prompts, seed=output_type)
        self.assertIn(expected_error_key, str(context.exception))


if __name__ == '__main__':
    unittest.main()