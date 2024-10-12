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
<<<<<<< HEAD
SCHEDULER_CONFIG_NAME = 'scheduler_config_test.json'
SCHEDULER_CONFIG_INVALID_NAME = 'scheduler_config_invalid_test.json'

logger = logging.getLogger(__name__)
=======

SCHEDULER_CONFIG_NAME = 'scheduler_config_test.json'
SCHEDULER_CONFIG_INVALID_NAME = 'scheduler_config_invalid_test.json'

logger = logger.getLogger(__name__)
>>>>>>> 9b46eb9748161cc39c672340e2490971e6db28d8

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