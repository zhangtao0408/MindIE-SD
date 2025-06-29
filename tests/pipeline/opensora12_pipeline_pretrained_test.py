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


import unittest
import argparse
import os
import torch
from transformers import T5EncoderModel, AutoTokenizer
from opensora import VideoAutoencoder, RFlowScheduler, STDiT3
from mindiesd import OpenSoraPipeline12, OpenSoraPipeline
from mindiesd.utils import ParametersInvalid


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=str,
        default='./open-sora',
        help="The path of all model weights, suach as vae, transformer, text_encoder, tokenizer, scheduler",
    )
    return parser.parse_args()


class TestOpenSoraPipelineFromPretrained(unittest.TestCase):

    def setUp(self):
        args = parse_arguments()
        self.model_path = args.path

    def test_from_pretrained(self):

        pipeline = OpenSoraPipeline12.from_pretrained(
            model_path=self.model_path,
            num_frames=32, image_size=(720, 1280), fps=8,
            enable_sequence_parallelism=False,
            dtype=torch.bfloat16)

        self.assertIsInstance(pipeline, OpenSoraPipeline)

        self.assertIsInstance(pipeline.opensora_pipeline.vae, VideoAutoencoder)
        self.assertIsInstance(pipeline.opensora_pipeline.text_encoder, T5EncoderModel)
        self.assertIsInstance(pipeline.opensora_pipeline.transformer, STDiT3)
        self.assertIsInstance(pipeline.opensora_pipeline.scheduler, RFlowScheduler)

    def test_invalid_model_path(self):
        with self.assertRaises(ParametersInvalid):
            OpenSoraPipeline12.from_pretrained("/invalid/path")

    def test_missing_required_module(self):
        with self.assertRaises(ValueError):
            OpenSoraPipeline12.from_pretrained(self.model_path, vae=None)


if __name__ == "__main__":
    unittest.main(argv=['first-arg-is-ignored'])