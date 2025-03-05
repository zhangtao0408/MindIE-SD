#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License


import logging
import unittest
import sys
import os
import json
from unittest.mock import patch
from diffusers.models import AutoencoderKL
from safetensors.torch import save_file
import torch.nn as nn

sys.path.append('../')
from mindiesd.models import VideoAutoencoder
from mindiesd.models.vae import VideoAutoencoderConfig
from mindiesd.utils.file_utils import MODELDATA_FILE_PERMISSION
from mindiesd.utils import ModelInitError

DOWN_ENCODER_BLOCK2D = "DownEncoderBlock2D"
UP_DECODER_BLOCK2D = "UpDecoderBlock2D"


logger = logging.getLogger()
logger.setLevel(logging.INFO)


class TestSpatialVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_vae = AutoencoderKL(
            act_fn="silu",
            block_out_channels=[
                128,
                256,
                512,
                512
            ],
            down_block_types=[
                DOWN_ENCODER_BLOCK2D,
                DOWN_ENCODER_BLOCK2D,
                DOWN_ENCODER_BLOCK2D,
                DOWN_ENCODER_BLOCK2D
            ],
            in_channels=3,
            latent_channels=4,
            layers_per_block=2,
            norm_num_groups=32,
            out_channels=3,
            sample_size=512,
            scaling_factor=0.13025,
            up_block_types=[
                UP_DECODER_BLOCK2D,
                UP_DECODER_BLOCK2D,
                UP_DECODER_BLOCK2D,
                UP_DECODER_BLOCK2D
            ],
            force_upcast=False
        )


class TestVideoAutoencoder(unittest.TestCase):

    def setUp(self):
        spatial_vae = TestSpatialVAE().spatial_vae
        save_file(spatial_vae.state_dict(), "test_models/vae/vae_2d/vae/diffusion_pytorch_model.safetensors")
        os.chmod("test_models/vae/vae_2d/vae/diffusion_pytorch_model.safetensors", MODELDATA_FILE_PERMISSION)
    
    def test_init(self):
        config = VideoAutoencoderConfig(from_pretrained="test_models/vae", set_patch_parallel=False)
        with patch.dict('sys.modules', {'opensora': None}):
            with self.assertRaises(ModelInitError) as context:
                VideoAutoencoder(config)
            self.assertIn("Failed to find the opensora library", str(context.exception))
    
    def test_invalid_config(self):
        try:
            config = VideoAutoencoderConfig(from_pretrained="test_models/vae")
            invalid_path = "invalid_path"
            config.vae_2d['from_pretrained'] = invalid_path
            vae = VideoAutoencoder(config)
        except Exception as e:
            logger.error(e)
            config = None
        self.assertIsNone(config)

if __name__ == '__main__':
    unittest.main()