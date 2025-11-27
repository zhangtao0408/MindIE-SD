#!/bin/bash
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

torchrun --nproc_per_node=8 generate.py \
              --task i2v-14B \
              --size 832*480 \
              --ckpt_dir ${model_base} \
              --frame_num 81 \
              --sample_steps 40 \
              --dit_fsdp \
              --t5_fsdp \
              --cfg_size 1 \
              --ulysses_size 8 \
              --vae_parallel \
              --image examples/i2v_input.JPG \
              --base_seed 0 \
              --prompt "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage." \
              --use_attentioncache \
              --start_step 12 \
              --attentioncache_interval 4 \
              --end_step 37
