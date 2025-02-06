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
import sys
import unittest

sys.path.append('../')

import unittest
from typing import Dict, List

from mindiesd.config_utils import ConfigMixin, QuantConfig, LayerQuantConfig
from mindiesd.quantization import QuantAlgo, QuantMode, W8A8_SQ_PLUGIN_LIST
from mindiesd.utils import QuantModeWrapper

logger = logging.getLogger()
logger.setLevel(logging.INFO)

USED_KEY = "used_key"
NOUSED_KEY = "noused_key"
CONFIG_NAME = "./configs"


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
        init_dict, config_dict = ModelConfig.load_config(CONFIG_NAME)
        # used_key will in init_dict
        self.assertIn(USED_KEY, init_dict)
        self.assertEqual(init_dict.get(USED_KEY), USED_KEY)
        self.assertNotIn(USED_KEY, config_dict)

        # noused_key will in config_dict
        self.assertIn(NOUSED_KEY, config_dict)
        self.assertEqual(config_dict.get(NOUSED_KEY), NOUSED_KEY)
        self.assertNotIn(NOUSED_KEY, init_dict)

    def test_config_path_invalid(self):
        try:
            init_dict, config_dict = ModelConfig.load_config("./no_used_path")
        except Exception as e:
            logger.error(e)
            init_dict, config_dict = None, None
        self.assertIsNone(init_dict)
        self.assertIsNone(config_dict)

    def test_config_path_none(self):
        try:
            init_dict, config_dict = ConfigMixin.load_config(CONFIG_NAME)
        except Exception as e:
            logger.error(e)
            init_dict, config_dict = None, None
        self.assertIsNone(init_dict)
        self.assertIsNone(config_dict)

    def test_config_json_invalid(self):
        try:
            init_dict, config_dict = InvalidModelConfig.load_config(CONFIG_NAME)
        except Exception as e:
            logger.error(e)
            init_dict, config_dict = None, None
        self.assertIsNone(init_dict)
        self.assertIsNone(config_dict)


class TestQuantConfig(unittest.TestCase):

    def test_use_plugin_sq(self):
        # Test when quant_algo is in W8A8_SQ_PLUGIN_LIST
        config = QuantConfig(quant_algo=W8A8_SQ_PLUGIN_LIST[0])
        self.assertTrue(config.use_plugin_sq)

        # Test when quant_algo is not in W8A8_SQ_PLUGIN_LIST
        config = QuantConfig(quant_algo=QuantAlgo.NO_QUANT)
        self.assertFalse(config.use_plugin_sq)

    def test_quant_mode(self):
        # Test when quant_algo is valid
        config = QuantConfig(quant_algo=QuantAlgo.W8A8)
        self.assertIsInstance(config.quant_mode, QuantModeWrapper)

        # Test when quant_algo is None
        config = QuantConfig(quant_algo=None)
        self.assertIsInstance(config.quant_mode, QuantModeWrapper)

    def test_from_dict(self):
        # Test creating QuantConfig from a dictionary
        config_dict = {'quant_algo': QuantAlgo.W8A8}
        config = QuantConfig.from_dict(config_dict)
        self.assertEqual(config.quant_algo, QuantAlgo.W8A8)

    def test_layer_quant_mode(self):
        # Test when quant_algo is valid
        config = QuantConfig(quant_algo=QuantAlgo.W8A8)
        self.assertIsInstance(config.layer_quant_mode, QuantMode)

        # Test when quant_algo is None
        config = QuantConfig(quant_algo=None)
        self.assertIsInstance(config.layer_quant_mode, QuantMode)

    def test_get_quant_cfg(self):
        # Test getting quant config for a layer
        config = QuantConfig()
        self.assertEqual(config.get_quant_cfg('layer_name'), config)

    def test_to_dict(self):
        # Test converting QuantConfig to a dictionary
        config = QuantConfig(quant_algo=QuantAlgo.W8A8)
        config_dict = config.to_dict()
        self.assertEqual(config_dict['quant_algo'], QuantAlgo.W8A8)


class TestLayerQuantConfig(unittest.TestCase):

    def test_init(self):
        # Test initializing LayerQuantConfig with valid parameters
        quantized_layers = {'layer1': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quant_algo=QuantAlgo.W8A8, quantized_layers=quantized_layers)
        self.assertEqual(config.quant_algo, QuantAlgo.W8A8)
        self.assertEqual(config.quantized_layers, quantized_layers)

    def test_quant_mode(self):
        # Test when quantized_layers is not empty
        quantized_layers = {'layer1': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quantized_layers=quantized_layers)
        self.assertIsInstance(config.quant_mode, QuantModeWrapper)

        # Test when quantized_layers is empty
        config = LayerQuantConfig(quantized_layers={})
        self.assertIsInstance(config.quant_mode, QuantModeWrapper)

    def test_layer_quant_mode(self):
        # Test when quantized_layers is not empty
        quantized_layers = {'layer1': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quantized_layers=quantized_layers)
        self.assertIsInstance(config.layer_quant_mode, Dict)

        # Test when quantized_layers is empty
        config = LayerQuantConfig(quantized_layers={})
        self.assertIsInstance(config.layer_quant_mode, Dict)

    def test_auto_quant_list(self):
        # Test when quantized_layers is not empty
        quantized_layers = {'layer1': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quantized_layers=quantized_layers)
        self.assertIsInstance(config.auto_quant_list, List)

        # Test when quantized_layers is empty
        config = LayerQuantConfig(quantized_layers={})
        self.assertIsInstance(config.auto_quant_list, List)

    def test_get_quant_cfg(self):
        # Test getting quant config for a layer
        quantized_layers = {'layer1.linear.weight': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quantized_layers=quantized_layers)
        self.assertIsInstance(config.get_quant_cfg('layer1'), QuantConfig)

        # Test getting quant config for a layer that does not exist
        self.assertIsNone(config.get_quant_cfg('layer2'))

    def test_to_dict(self):
        # Test converting LayerQuantConfig to a dictionary
        quantized_layers = {'layer1': QuantConfig(quant_algo=QuantAlgo.W8A8)}
        config = LayerQuantConfig(quantized_layers=quantized_layers)
        config_dict = config.to_dict()
        self.assertIsInstance(config_dict, Dict)

    def test_from_dict(self):
        # Test creating LayerQuantConfig from a dictionary
        config_dict = {'quantized_layers': {'layer1': {'quant_algo': QuantAlgo.W8A8}}}
        config = LayerQuantConfig.from_dict(config_dict)
        self.assertIsInstance(config, LayerQuantConfig)
        self.assertIsInstance(config.quantized_layers['layer1'], QuantConfig)


if __name__ == '__main__':
    unittest.main()
