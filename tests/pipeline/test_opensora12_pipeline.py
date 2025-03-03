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
from unittest.mock import MagicMock, patch
from transformers import AutoTokenizer, T5EncoderModel
from mindiesd.models import STDiT3, VideoAutoencoder
from mindiesd.schedulers import RFlowScheduler
from mindiesd.pipeline.open_sora_pipeline import OpenSoraPipeline12, MAX_PROMPT_LENGTH
from mindiesd.utils import ModelInitError


class TestOpenSoraPipeline12(unittest.TestCase):
    def test_init(self):
        text_encoder = MagicMock(spec=T5EncoderModel)
        tokenizer = MagicMock(spec=AutoTokenizer)
        transformer = MagicMock(spec=STDiT3)
        vae = MagicMock(spec=VideoAutoencoder)
        scheduler = MagicMock(spec=RFlowScheduler)

        with patch.dict('sys.modules', {'opensora': None}):
            with self.assertRaises(ModelInitError) as context:
                pipe = OpenSoraPipeline12(text_encoder, tokenizer, transformer, vae, scheduler)
            self.assertIn("Failed to find the opensora library", str(context.exception))


if __name__ == '__main__':
    unittest.main()