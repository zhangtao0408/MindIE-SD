import unittest
import logging
import sys
import os
import json
sys.path.append('../')
from mindiesd.config_utils import ConfigMixin, _load_json_dict

logger = logging.getLogger()
logger.setLevel(logging.INFO)


class ModelConfig(ConfigMixin):
    config_name = "configmixin.json"
    def __init__(self, used_key):
        self.used_key = used_key


class InvalidModelConfig(ConfigMixin):
    config_name = "invalid.json"
    def __init__(self, used_key):
        self.used_key = used_key


class TestConfigMixin(unittest.TestCase):
    def test_load_config(self):
        init_dict, config_dict = ModelConfig.load_config("./configs")
        # used_key will in init_dict
        self.assertTrue("used_key" in init_dict)
        self.assertEqual(init_dict["used_key"], "used_key")
        self.assertTrue("used_key" not in config_dict)

        # noused_key will in config_dict
        self.assertTrue("noused_key" in config_dict)
        self.assertEqual(config_dict["noused_key"], "noused_key")
        self.assertTrue("noused_key" not in init_dict)

    def test_config_path_invalid(self):
        init_dict, config_dict = ModelConfig.load_config("./no_used_path")
        self.assertTrue(init_dict is None)
        self.assertTrue(config_dict is None)
    
    def test_config_path_none(self):
        init_dict, config_dict = ConfigMixin.load_config("./configs")
        self.assertTrue(init_dict is None)
        self.assertTrue(config_dict is None)
    
    def test_config_json_invalid(self):
        init_dict, config_dict = InvalidModelConfig.load_config("./configs")
        self.assertTrue(init_dict is None)
        self.assertTrue(config_dict is None)
        

if __name__ == '__main__':
    unittest.main()