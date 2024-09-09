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

import logging
import os
import torch
import torch.nn as nn
from diffusers.models import AutoencoderKL, AutoencoderKLTemporalDecoder
from transformers import PretrainedConfig, PreTrainedModel

from mindiesd.utils.patch_utils import Patchify, Depatchify
from mindiesd.models.vae_temporal import vae_temporal_sd, CausalConv3d
from mindiesd.layers.patch_conv3d import PatchConv3d, Conv3dAdapter
from mindiesd.layers.norm import PatchGroupNorm3d, GroupNorm3dAdapter
from mindiesd.layers.utils import rearrange_flatten_t, rearrange_unflatten_t

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VideoAutoencoderKL(nn.Module):
    def __init__(
            self, from_pretrained=None, micro_batch_size=None, cache_dir=None, local_files_only=False, subfolder=None
    ):
        super().__init__()
        self.module = AutoencoderKL.from_pretrained(
            from_pretrained,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            subfolder=subfolder,
        )
        self.out_channels = self.module.config.latent_channels
        self.patch_size = (1, 8, 8)
        self.micro_batch_size = micro_batch_size

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, x):
        # x shape is : (B, C, T, H, W)
        x_shape0_b = x.shape[0]
        x = rearrange_flatten_t(x)

        if self.micro_batch_size is None:
            x = self.module.encode(x).latent_dist.sample().mul_(0.18215)
        else:
            # NOTE: cannot be used for training
            bs = self.micro_batch_size
            x_out = []
            for i in range(0, x.shape[0], bs):
                x_bs = x[i: i + bs]
                x_bs = self.module.encode(x_bs).latent_dist.sample().mul_(0.18215)
                x_out.append(x_bs)
            x = torch.cat(x_out, dim=0)
        x = rearrange_unflatten_t(x, b=x_shape0_b)
        return x

    def decode(self, x, **kwargs):
        # x shape is : (B, C, T, H, W)
        x_shape0_b = x.shape[0]
        x = rearrange_flatten_t(x)

        if self.micro_batch_size is None:
            x = self.module.decode(x / 0.18215).sample
        else:
            # NOTE: cannot be used for training
            bs = self.micro_batch_size
            x_out = []
            for i in range(0, x.shape[0], bs):
                x_bs = x[i: i + bs]
                x_bs = self.module.decode(x_bs / 0.18215).sample
                x_out.append(x_bs)
            x = torch.cat(x_out, dim=0)
        x = rearrange_unflatten_t(x, B=x_shape0_b)
        return x

    def get_latent_size(self, input_size):
        latent_size = []
        for i in range(3):
            if input_size[i] is not None and input_size[i] % self.patch_size[i] != 0:
                logger.error("Input size must be divisible by patch size")
                raise ValueError("Input size must be divisible by patch size")
            latent_size.append(input_size[i] // self.patch_size[i] if input_size[i] is not None else None)
        return latent_size


class VideoAutoencoderKLTemporalDecoder(nn.Module):
    def __init__(self, from_pretrained=None, cache_dir=None, local_files_only=False):
        super().__init__()
        self.module = AutoencoderKLTemporalDecoder.from_pretrained(
            from_pretrained, cache_dir=cache_dir, local_files_only=local_files_only
        )
        self.out_channels = self.module.config.latent_channels
        self.patch_size = (1, 8, 8)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def encode(self, x):
        raise NotImplementedError

    def decode(self, x, **kwargs):
        x_shape0_b, _, x_shape2_t = x.shape[:3]
        x = rearrange_flatten_t(x)
        x = self.module.decode(x / 0.18215, num_frames=x_shape2_t).sample
        x = rearrange_unflatten_t(x, b=x_shape0_b)
        return x

    def get_latent_size(self, input_size):
        latent_size = []
        for i in range(3):
            if input_size[i] is not None and input_size[i] % self.patch_size[i] != 0:
                logger.error("Input size must be divisible by patch size")
                raise ValueError("Input size must be divisible by patch size")
            latent_size.append(input_size[i] // self.patch_size[i] if input_size[i] is not None else None)
        return latent_size


class VideoAutoencoderPipelineConfig(PretrainedConfig):
    model_type = "VideoAutoencoderPipeline"

    def __init__(
            self,
            vae_2d=None,
            from_pretrained=None,
            freeze_vae_2d=False,
            cal_loss=False,
            micro_frame_size=None,
            shift=0.0,
            scale=1.0,
            num_frames=32,
            image_size=(720, 1280),
            fps=8,
            set_patch_parallel=False,
            **kwargs,
    ):
        self.vae_2d = vae_2d
        self.from_pretrained = from_pretrained
        self.freeze_vae_2d = freeze_vae_2d
        self.cal_loss = cal_loss
        self.micro_frame_size = micro_frame_size
        self.shift = shift
        self.scale = scale

        self.num_frames = num_frames
        self.image_size = image_size
        self.fps = fps
        self.set_patch_parallel = set_patch_parallel

        super().__init__(**kwargs)


class VideoAutoencoderPipeline(PreTrainedModel):
    config_class = VideoAutoencoderPipelineConfig

    def __init__(self, config: VideoAutoencoderPipelineConfig):
        super().__init__(config=config)
        self.num_frames = config.num_frames
        self.image_size = config.image_size
        self.fps = config.fps
        
        self.set_patch_parallel = config.set_patch_parallel
        self.spatial_vae = VideoAutoencoderKL(**config.vae_2d)
        self.temporal_vae = vae_temporal_sd()

        self.cal_loss = config.cal_loss
        self.micro_frame_size = config.micro_frame_size
        self.micro_z_frame_size = self.temporal_vae.get_latent_size([config.micro_frame_size, None, None])[0]

        if config.freeze_vae_2d:
            for param in self.spatial_vae.parameters():
                param.requires_grad = False

        self.out_channels = self.temporal_vae.out_channels

        # normalization parameters
        scale = torch.tensor(config.scale)
        shift = torch.tensor(config.shift)
        if len(scale.shape) > 0:
            scale = scale[None, :, None, None, None]
        if len(shift.shape) > 0:
            shift = shift[None, :, None, None, None]
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)

        input_size = (self.num_frames, *self.image_size)
        self.latent_size = self.get_latent_size(input_size)

        # Patchify and DePatchify
        if self.set_patch_parallel:
            self.patchify = Patchify()
            self.depatchify = Depatchify()

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def get_latent_size(self, input_size):
        if self.micro_frame_size is None or input_size[0] is None:
            return self.temporal_vae.get_latent_size(self.spatial_vae.get_latent_size(input_size))
        else:
            sub_input_size = [self.micro_frame_size, input_size[1], input_size[2]]
            sub_latent_size = self.temporal_vae.get_latent_size(self.spatial_vae.get_latent_size(sub_input_size))
            sub_latent_size[0] = sub_latent_size[0] * (input_size[0] // self.micro_frame_size)
            remain_temporal_size = [input_size[0] % self.micro_frame_size, None, None]
            if remain_temporal_size[0] > 0:
                remain_size = self.temporal_vae.get_latent_size(remain_temporal_size)
                sub_latent_size[0] += remain_size[0]
            return sub_latent_size

    def encode(self, x):
        x_z = self.spatial_vae.encode(x)

        if self.micro_frame_size is None:
            posterior = self.temporal_vae.encode(x_z)
            z = posterior.sample()
        else:
            z_list = []
            for i in range(0, x_z.shape[2], self.micro_frame_size):
                x_z_bs = x_z[:, :, i: i + self.micro_frame_size]
                posterior = self.temporal_vae.encode(x_z_bs)
                z_list.append(posterior.sample())
            z = torch.cat(z_list, dim=2)

        if self.cal_loss:
            return z, posterior, x_z
        else:
            return (z - self.shift) / self.scale

    def decode(self, z, num_frames=None):
        if self.set_patch_parallel:
            for _, module in self.temporal_vae.named_modules():
                if isinstance(module, PatchConv3d) or isinstance(module, PatchGroupNorm3d):
                    continue
                for subname, submodule in module.named_children():
                    if isinstance(submodule, nn.Conv3d):
                        wrapped_submodule = Conv3dAdapter(submodule, isinstance(module, CausalConv3d))
                        setattr(module, subname, wrapped_submodule)
                    elif isinstance(submodule, nn.GroupNorm):
                        wrapped_submodule = GroupNorm3dAdapter(submodule)
                        setattr(module, subname, wrapped_submodule)

        if not self.cal_loss:
            z = z * self.scale.to(z.dtype) + self.shift.to(z.dtype)

        if self.set_patch_parallel:
            z_patch = self.patchify(z, dim=-1, is_overlap=True)
            x_z_patch = self.temporal_vae.decode(z_patch, num_frames=num_frames)
            x_z = self.depatchify(x_z_patch, dim=-1, is_overlap=True)
            x_z_patch = self.patchify(x_z, dim=-3, is_overlap=True)
            x_patch = self.spatial_vae.decode(x_z_patch)
            x = self.depatchify(x_patch, dim=-3, is_overlap=True)
        elif self.micro_frame_size is None:
            x_z = self.temporal_vae.decode(z, num_frames=num_frames)
            x = self.spatial_vae.decode(x_z)
        else:
            x_z_list = []
            for i in range(0, z.size(2), self.micro_z_frame_size):
                z_bs = z[:, :, i: i + self.micro_z_frame_size]
                x_z_bs = self.temporal_vae.decode(z_bs, num_frames=min(self.micro_frame_size, num_frames))
                x_z_list.append(x_z_bs)
                num_frames -= self.micro_frame_size
            x_z = torch.cat(x_z_list, dim=2)
            x = self.spatial_vae.decode(x_z)

        if self.cal_loss:
            return x, x_z
        else:
            return x

    def forward(self, x):
        if not self.cal_loss:
            logger.error("This method is only available when cal_loss is True")
            raise ValueError("This method is only available when cal_loss is True")

        z, posterior, x_z = self.encode(x)
        x_rec, x_z_rec = self.decode(z, num_frames=x_z.shape[2])
        return x_rec, x_z_rec, z, posterior, x_z

    def get_temporal_last_layer(self):
        return self.temporal_vae.decoder.conv_out.conv.weight


def open_sora_vae_v1_2(
        num_frames=32,
        image_size=(720, 1280),
        fps=8,
        micro_batch_size=4,
        micro_frame_size=17,
        from_pretrained=None,
        from_pretrained_vae_2d=None,
        local_files_only=False,
        freeze_vae_2d=False,
        cal_loss=False,
        set_patch_parallel=False,
):
    vae_2d = dict(
        from_pretrained=from_pretrained_vae_2d,
        subfolder="vae",
        micro_batch_size=micro_batch_size,
        local_files_only=local_files_only,
    )

    shift = (-0.10, 0.34, 0.27, 0.98)
    scale = (3.85, 2.32, 2.33, 3.06)
    kwargs = dict(
        vae_2d=vae_2d,
        freeze_vae_2d=freeze_vae_2d,
        cal_loss=cal_loss,
        micro_frame_size=micro_frame_size,
        shift=shift,
        scale=scale,
        num_frames=num_frames,
        image_size=image_size,
        fps=fps,
        set_patch_parallel=set_patch_parallel,
    )

    model = VideoAutoencoderPipeline.from_pretrained(from_pretrained, **kwargs)

    return model
