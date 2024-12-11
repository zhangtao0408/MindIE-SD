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

from functools import wraps
from typing import List

import torch
from mindiesd.schedulers.scheduler_utils import DiffusionScheduler
from mindiesd.utils import ModelInitError, ParametersInvalid


UNIFORM_CONSTANT = "uniform"
LOGIT_NORMAL_CONSTANT = "logit-normal"
MAX_NUM_TIMESTEPS = 1000
MAX_NUM_SAMPLING_STEPS = 500


def validate_add_noise(func):
    @wraps(func)
    def wrapper(
            self,
            original_samples: torch.Tensor,
            noise: torch.Tensor,
            timesteps: torch.Tensor,
    ):
        # 检查入参
        if not isinstance(original_samples, torch.Tensor):
            raise (ParametersInvalid(
                f"Input original_samples must be a torch.Tensor, but got {type(original_samples)}"))
        if not isinstance(noise, torch.Tensor):
            raise ParametersInvalid(f"Input noise must be a torch.Tensor, but got {type(noise)}")
        if not isinstance(timesteps, torch.Tensor):
            raise ParametersInvalid(f"Input timesteps must be a torch.Tensor, but got {type(timesteps)}")
        if original_samples.dim() != 5:
            raise ParametersInvalid(f"The dimension of original_samples must be a 5D tensor, "
                                    f"but got {original_samples.dim()}")
        if noise.dim() != 5:
            raise ParametersInvalid(f"The dimension of noise must be a 5D tensor, but got {noise.dim()}")
        if timesteps.dim() != 1:
            raise ParametersInvalid(f"The dimension of timesteps must be a 1D tensor, but got {timesteps.dim()}")
        return func(self, original_samples, noise, timesteps)

    return wrapper


def validate_step(func):
    @wraps(func)
    def wrapper(
            self, pred: torch.Tensor,
            timesteps: List[float],
            i: int,
            noise: torch.Tensor,
            guidance_scale: float = 7.0
    ):
        # 检查入参
        if not isinstance(pred, torch.Tensor):
            raise ParametersInvalid(f'Input pred must be a torch.Tensor, but got {type(pred)})')
        if not isinstance(timesteps, List):
            raise ParametersInvalid(f'Input timesteps must be a List, but got {type(timesteps)}')
        if not isinstance(i, int):
            raise ParametersInvalid(f'Input i must be an int, but got {type(i)}')
        if not isinstance(noise, torch.Tensor):
            raise ParametersInvalid(f'Input noise must be a torch.Tensor, but got {type(noise)}')
        if not isinstance(guidance_scale, float):
            raise ParametersInvalid(f'Input guidance_scale must be a float, but got {type(guidance_scale)}')
        if pred.dim() != 5:
            raise ParametersInvalid(f"The dimension of pred must be a 5D tensor, but got {pred.dim()}")
        if len(timesteps) != self.num_sampling_steps:
            raise ParametersInvalid(f"The len of timesteps must be equal to {self.num_sampling_steps}, "
                                    f"but got {len(timesteps)}")
        if i < 0 or i >= self.num_sampling_steps:
            raise ModelInitError(f"Input i: {i} must be in [0, {self.num_sampling_steps})")
        if noise.dim() != 5:
            raise ParametersInvalid(f"The dimension of noise must be a 5D tensor, but got {noise.dim()}")
        return func(self, pred, timesteps, i, noise, guidance_scale)

    return wrapper


def validate_init_params(func):
    @wraps(func)
    def wrapper(
            self,
            num_timesteps: int,
            num_sampling_steps: int,
    ):
        if not isinstance(num_timesteps, int):
            raise ModelInitError(f"Input num_timesteps must be of type int"
                                 f"but got {type(num_timesteps)}")
        if not isinstance(num_sampling_steps, int):
            raise ModelInitError(f"Input num_sampling_steps must be of type int"
                                 f"but got {type(num_sampling_steps)}")
        if num_timesteps <= 0 or num_timesteps > MAX_NUM_TIMESTEPS:
            raise ModelInitError(f"Input num_timesteps:{num_timesteps}"
                                 f"must be in (0, {MAX_NUM_TIMESTEPS}]")
        if num_sampling_steps <= 0 or num_sampling_steps > MAX_NUM_SAMPLING_STEPS:
            raise ModelInitError(f"Input num_sampling_steps:{num_sampling_steps}"
                                 f"must be in (0, {MAX_NUM_SAMPLING_STEPS}]")
        return func(self, num_timesteps, num_sampling_steps)

    return wrapper


class RFlowScheduler(DiffusionScheduler):
    r""" 
    The scheduler for the Opensora1.2, which is used for sampling , denoising and managing step.
    Inherited from the DiffusionScheduler class.
       
    Args:
        num_timesteps (int): The number of timesteps. The supported range is (0, 1000].
        num_sampling_steps (int): The number of sampling steps. The supported range is (0, 500].
    """

    @validate_init_params
    def __init__(
            self,
            num_timesteps: int = 1000,
            num_sampling_steps: int = 30,
    ):
        super().__init__()

        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.use_discrete_timesteps = False
        self.sample_method = UNIFORM_CONSTANT
        self.loc = 0.0
        self.scale = 1.0
        self.use_timestep_transform = True
        self.transform_scale = 1.0

    @validate_add_noise
    def add_noise(
            self,
            original_samples: torch.Tensor,
            noise: torch.Tensor,
            timesteps: torch.Tensor,
    ) -> torch.Tensor:
        r"""
        Adds noise to the original samples based on the given noise and timesteps.
        compatible with diffusers add_noise()

        Args:
            original_samples (torch.Tensor): The original samples to which noise will be added.
            noise (torch.Tensor): The noise to be added to the original samples.
            timesteps (torch.Tensor): The timesteps at which the noise will be added.

        Returns:
            torch.Tensor: The original samples with noise added.
        """
        timepoints = timesteps.float() / self.num_timesteps
        timepoints = 1 - timepoints  # [1,1/1000]

        # timepoint  (bsz) noise: (bsz, 4, frame, w ,h)
        # expand timepoint to noise shape
        timepoints = timepoints.unsqueeze(1).unsqueeze(1).unsqueeze(1).unsqueeze(1)
        timepoints = timepoints.repeat(1, noise.shape[1], noise.shape[2], noise.shape[3], noise.shape[4])
        res = timepoints * original_samples + (1 - timepoints) * noise

        return res

    @validate_step
    def step(self, pred: torch.Tensor,
             timesteps: List[float],
             i: int,
             noise: torch.Tensor,
             guidance_scale: float = 7.0) -> torch.Tensor:
        r"""
        Updates the noise based on the given prediction, timesteps, noise, and guidance scale.

        Args:
            pred (torch.Tensor): The prediction used to update the noise.
            timesteps (List[float]): The list contains all the timesteps .
            i (int): The index of the current timestep.
            noise (torch.Tensor): The noise to be updated.
            guidance_scale (float): The guidance scale used to update the noise on the
                conditional predition and unconditional predition. Default is 7.0.

        Returns:
            torch.Tensor: The updated noise.
        """
        pred_cond, pred_uncond = pred.chunk(2, dim=0)
        v_pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)

        # update z
        dt = timesteps[i] - timesteps[i + 1] if i < len(timesteps) - 1 else timesteps[i]
        dt = dt / self.num_timesteps
        noise = noise + v_pred * dt[:, None, None, None, None]
        return noise