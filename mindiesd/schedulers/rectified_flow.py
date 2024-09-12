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

import logging
from typing import List
import torch
from torch.distributions import LogisticNormal

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)

# some code are inspired by
# https://github.com/magic-research/piecewise-rectified-flow/blob/main/scripts/train_perflow.py
# and https://github.com/magic-research/piecewise-rectified-flow/blob/main/src/scheduler_perflow.py

NUM_FRAMES_CONSTANT = "num_frames"
UNIFORM_CONSTANT = "uniform"
LOGIT_NORMAL_CONSTANT = "logit-normal"


def mean_flat(tensor: torch.Tensor, mask=None):
    """
    Take the mean over all non-batch dimensions.
    """
    if mask is None:
        return tensor.mean(dim=list(range(1, len(tensor.shape))))
    else:
        if tensor.dim() != 5:
            logger.error("Tensor must have 5 dimensions, but got %d", tensor.dim())
            raise ValueError("Tensor must have 5 dimensions, but got %d" % tensor.dim())
        if tensor.shape[2] != mask.shape[1]:
            logger.error("Shape mismatch: tensor.shape[2] = %d, mask.shape[1] = %d",
                         tensor.shape[2], mask.shape[1])
            raise ValueError("Shape mismatch: tensor.shape[2] = %d,mask.shape[1] = %d" %
                             (tensor.shape[2], mask.shape[1]))
        tensor = rearrange(tensor, "b c t h w -> b t (c h w)")
        denom = mask.sum(dim=1) * tensor.shape[-1]
        loss = (tensor * mask.unsqueeze(2)).sum(dim=1).sum(dim=1) / denom
        return loss


def _extract_into_tensor(arr: torch.Tensor, timesteps: torch.Tensor, broadcast_shape: List[int]):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = arr.to(timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res + torch.zeros(broadcast_shape, device=timesteps.device)


def timestep_transform(
        t,
        model_kwargs,
        base_resolution=512 * 512,
        base_num_frames=1,
        scale=1.0,
        num_timesteps=1,
):
    t = t / num_timesteps
    resolution = model_kwargs["height"].to(torch.float32) * model_kwargs["width"].to(torch.float32)
    ratio_space = (resolution / base_resolution).sqrt()
    # NOTE: currently, we do not take fps into account
    # NOTE: temporal_reduction is hardcoded, this should be equal to the temporal reduction factor of the vae
    if model_kwargs[NUM_FRAMES_CONSTANT][0] == 1:
        num_frames = torch.ones_like(model_kwargs[NUM_FRAMES_CONSTANT])
    else:
        num_frames = model_kwargs[NUM_FRAMES_CONSTANT] // 17 * 5
    ratio_time = (num_frames / base_num_frames).sqrt()

    ratio = ratio_space * ratio_time * scale
    new_t = ratio * t / (1 + (ratio - 1) * t)

    new_t = new_t * num_timesteps
    return new_t


class RFlowScheduler:
    def __init__(
            self,
            num_timesteps=1000,
            num_sampling_steps=10,
            use_discrete_timesteps=False,
            sample_method=UNIFORM_CONSTANT,
            loc=0.0,
            scale=1.0,
            use_timestep_transform=False,
            transform_scale=1.0,
    ):
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.use_discrete_timesteps = use_discrete_timesteps

        # sample method
        if sample_method not in [UNIFORM_CONSTANT, LOGIT_NORMAL_CONSTANT]:
            logger.error("sample_method must be either 'uniform' or 'logit-normal'")
            raise ValueError("sample_method must be either 'uniform' or 'logit-normal'")

        if sample_method != UNIFORM_CONSTANT and use_discrete_timesteps:
            logger.error("Only uniform sampling is supported for discrete timesteps")
            raise ValueError("Only uniform sampling is supported for discrete timesteps")

        self.sample_method = sample_method
        if sample_method == LOGIT_NORMAL_CONSTANT:
            self.distribution = LogisticNormal(torch.tensor([loc]), torch.tensor([scale]))
            self.sample_t = self.sample_t_function

        # timestep transform
        self.use_timestep_transform = use_timestep_transform
        self.transform_scale = transform_scale

    def sample_t_function(self, x):
        return self.distribution.sample((x.shape[0],))[:, 0].to(x.device)

    def add_noise(
            self,
            original_samples: torch.FloatTensor,
            noise: torch.FloatTensor,
            timesteps: torch.IntTensor,
    ) -> torch.FloatTensor:
        """
        compatible with diffusers add_noise()
        """
        timepoints = timesteps.float() / self.num_timesteps
        timepoints = 1 - timepoints  # [1,1/1000]

        # timepoint  (bsz) noise: (bsz, 4, frame, w ,h)
        # expand timepoint to noise shape
        timepoints = timepoints.unsqueeze(1).unsqueeze(1).unsqueeze(1).unsqueeze(1)
        timepoints = timepoints.repeat(1, noise.shape[1], noise.shape[2], noise.shape[3], noise.shape[4])

        return timepoints * original_samples + (1 - timepoints) * noise
