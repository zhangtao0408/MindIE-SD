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

import torch


class SkipStrategy:

    def __init__(self, if_skip=False, skip_thr=0.015, max_skip_steps=4, decay_ratio=0.99, device=None):
        # recommand 0.01(skip around 35 steps) ~ 0.015(skip around 50 steps)
        self.skip_thr = skip_thr   
        # recommand 3 ~ 4
        self.max_skip_steps = max_skip_steps    
        # recommand 0.95 ~ 0.99
        self.decay_ratio = decay_ratio
        
        self.set_status(if_skip=if_skip, device=device)

    def set_status(self, if_skip=False, device="npu"):
        self.if_skip = if_skip
        self.skip_mask = [False]
        self.skip_latents_diff = []
        self.skip_noise_pred = None
        self.skip_prev_latents = 0
        self.device = device
        if device is None:
            self.skip_vote = None
        else:
            self.skip_vote = torch.tensor([False], dtype=torch.bool, device=device)


    def update_strategy(self, latents, seqence_parallel=False, sp_group=None):

        if self.if_skip:
            diff = latents - self.skip_prev_latents
            self.skip_latents_diff.append(diff.abs().mean())
            if len(self.skip_latents_diff) >= 3:
                self.skip_mask.append(self._estimate())

            self.skip_prev_latents = latents

            mask_value = self.skip_mask[-1]
            mask_value = torch.tensor([mask_value], dtype=torch.bool, device=self.device)
            if seqence_parallel:
                skip_vote = torch.zeros(torch.distributed.get_world_size(sp_group), 
                                        dtype=torch.bool, device=self.device)
                torch.distributed.all_gather_into_tensor(skip_vote, mask_value, group=sp_group)
            else:
                skip_vote = mask_value
            self.skip_vote = skip_vote

    def run(self, transformer, *model_args, **model_kwargs):
        if self.if_skip and torch.all(self.skip_vote):
            noise_pred = self.skip_noise_pred
        else:
            noise_pred = transformer(
                *model_args,
                **model_kwargs
            )[0]
            self.skip_noise_pred = noise_pred
        return noise_pred
    

    def _estimate(self):
        cur_diff = self.skip_latents_diff[-1]
        prev_diff = self.skip_latents_diff[-2]
        prev_prev_diff = self.skip_latents_diff[-3]

        self.skip_thr = self.skip_thr * self.decay_ratio

        if len(self.skip_mask) >= self.max_skip_steps and \
            all(self.skip_mask[-self.max_skip_steps:]):
            return False

        if abs((cur_diff + prev_prev_diff) / 2 - prev_diff) <= prev_diff * self.skip_thr:
            return True
        return False