#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from mindiesd.parallel.config.config import ParallelConfig


class TestParallelConfig(unittest.TestCase):
    def test_default_initialization(self):
        """Test ParallelConfig with default values"""
        config = ParallelConfig()
        
        # Check default values
        self.assertEqual(config.dp_degree, 1)
        self.assertEqual(config.sp_degree, 1)
        self.assertEqual(config.ring_degree, 1)
        self.assertEqual(config.tp_degree, 1)
        self.assertEqual(config.pp_degree, 1)
        self.assertEqual(config.ep_degree, 1)
        self.assertEqual(config.vae_degree, 1)
        self.assertEqual(config.cfg_degree, 1)
        self.assertEqual(config.order, "")
        self.assertEqual(config.device_id_list, [])
    
    def test_custom_initialization(self):
        """Test ParallelConfig with custom values"""
        custom_values = {
            "dp_degree": 2,
            "sp_degree": 2,
            "ring_degree": 2,
            "tp_degree": 4,
            "pp_degree": 2,
            "ep_degree": 2,
            "vae_degree": 2,
            "cfg_degree": 2,
            "order": "tp-sp-pp",
            "device_id_list": [0, 1, 2, 3]
        }
        
        config = ParallelConfig(**custom_values)
        
        # Check custom values
        for key, value in custom_values.items():
            self.assertEqual(getattr(config, key), value)
    
    def test_partial_custom_initialization(self):
        """Test ParallelConfig with partial custom values"""
        config = ParallelConfig(
            tp_degree=4,
            pp_degree=2,
            order="tp-pp"
        )
        
        # Check custom values
        self.assertEqual(config.tp_degree, 4)
        self.assertEqual(config.pp_degree, 2)
        self.assertEqual(config.order, "tp-pp")
        
        # Check default values for other fields
        self.assertEqual(config.dp_degree, 1)
        self.assertEqual(config.sp_degree, 1)
        self.assertEqual(config.ring_degree, 1)
        self.assertEqual(config.ep_degree, 1)
        self.assertEqual(config.vae_degree, 1)
        self.assertEqual(config.cfg_degree, 1)
        self.assertEqual(config.device_id_list, [])
    
    def test_device_id_list(self):
        """Test device_id_list with different values"""
        # Test with empty list
        config1 = ParallelConfig(device_id_list=[])
        self.assertEqual(config1.device_id_list, [])
        
        # Test with single device
        config2 = ParallelConfig(device_id_list=[0])
        self.assertEqual(config2.device_id_list, [0])
        
        # Test with multiple devices
        config3 = ParallelConfig(device_id_list=[0, 1, 2, 3, 4])
        self.assertEqual(config3.device_id_list, [0, 1, 2, 3, 4])
    
    def test_order_parameter(self):
        """Test order parameter with different values"""
        # Test with empty string
        config1 = ParallelConfig(order="")
        self.assertEqual(config1.order, "")
        
        # Test with single parallel type
        config2 = ParallelConfig(order="tp")
        self.assertEqual(config2.order, "tp")
        
        # Test with multiple parallel types
        config3 = ParallelConfig(order="tp-sp-pp-dp")
        self.assertEqual(config3.order, "tp-sp-pp-dp")
        
        # Test with different order
        config4 = ParallelConfig(order="dp-pp-sp-tp")
        self.assertEqual(config4.order, "dp-pp-sp-tp")


if __name__ == "__main__":
    unittest.main()
