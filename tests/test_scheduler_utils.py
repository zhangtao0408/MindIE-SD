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

import unittest
import logging
import sys
import os
import json
sys.path.append('../')
from mindiesd.schedulers.scheduler_utils import DiffusionScheduler

logger = logging.getLogger()
logger.setLevel(logging.INFO)

CONFIG_NAME = "./configs"
SCHEDULER_CONFIG_NAME = 'scheduler_config_test.json'
SCHEDULER_CONFIG_INVALID_NAME = 'scheduler_config_invalid_test.json'

logger = logging.getLogger(__name__)


class Scheduler(DiffusionScheduler):
    config_name = SCHEDULER_CONFIG_NAME

    def __init__(self, num_timesteps, num_sampling_steps, sample_method, loc):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.sample_method = sample_method
        self.loc = loc


class InvalidScheduler(DiffusionScheduler):
    config_name = SCHEDULER_CONFIG_INVALID_NAME

    def __init__(self, num_timesteps, num_sampling_steps, sample_method, loc):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        self.sample_method = sample_method
        self.loc = loc


class TestDiffusionScheduler(unittest.TestCase):

    def test_from_config(self):
        scheduler = Scheduler.from_config(CONFIG_NAME)
        self.assertEqual(scheduler.num_timesteps, 30)
        self.assertEqual(scheduler.num_sampling_steps, 1000)
        self.assertEqual(scheduler.sample_method, "UNIFORM_CONSTANT")
        self.assertEqual(scheduler.loc, 0.0)

    def test_from_invalid_config(self):
        try:
            invalid_scheduler = InvalidScheduler.from_config(CONFIG_NAME)
        except Exception as e:
            logger.error(e)
            invalid_scheduler = None
        self.assertIsNone(invalid_scheduler)


if __name__ == '__main__':
    unittest.main()