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
from unittest.mock import patch, MagicMock
import torch
import torch.nn as nn

from mindiesd.parallel.booster import Booster
from mindiesd.parallel.config import ParallelConfig


class TestBooster(unittest.TestCase):
    def setUp(self):
        # Create a simple model for testing
        self.model = nn.Linear(100, 100)
        
        # Create a parallel config
        self.parallel_config = ParallelConfig()
        
        # Create a mock parallel policy
        self.parallel_policy = MagicMock()
    
    def test_booster_init(self):
        """Test the initialization of Booster class"""
        # Test basic initialization
        booster = Booster(self.model, self.parallel_config, self.parallel_policy)
        
        # Check that attributes are correctly set
        self.assertEqual(booster.model, self.model)
        self.assertEqual(booster.parallel_config, self.parallel_config)
        self.assertEqual(booster.parallel_policy, self.parallel_policy)
    
    @patch('mindiesd.parallel.booster.initialize')
    @patch('mindiesd.parallel.booster.ModelSharder')
    def test_booster_boost(self, mock_model_sharder, mock_initialize):
        """Test the boost method of Booster class"""
        # Create mock objects
        mock_launcher = MagicMock()
        mock_sharder_instance = MagicMock()
        mock_sharded_model = nn.Linear(100, 100)
        mock_sharder_instance.shard.return_value = mock_sharded_model
        mock_model_sharder.return_value = mock_sharder_instance
        
        # Create booster and call boost method
        booster = Booster(self.model, self.parallel_config, self.parallel_policy)
        result_model = booster.boost(mock_launcher)
        
        # Check that initialize was called
        mock_initialize.assert_called_once_with(mock_launcher, self.parallel_config)
        
        # Check that ModelSharder was instantiated correctly
        mock_model_sharder.assert_called_once_with(self.model, self.parallel_policy, self.parallel_config)
        
        # Check that shard method was called
        mock_sharder_instance.shard.assert_called_once()
        
        # Check that the result model is the sharded model
        self.assertEqual(result_model, mock_sharded_model)
    
    def test_booster_with_different_models(self):
        """Test Booster with different types of models"""
        # Test with a more complex model (sequential)
        complex_model = nn.Sequential(
            nn.Linear(100, 200),
            nn.ReLU(),
            nn.Linear(200, 100)
        )
        
        booster = Booster(complex_model, self.parallel_config, self.parallel_policy)
        self.assertEqual(booster.model, complex_model)
        
        # Test with a custom model
        class CustomModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(100, 200)
                self.linear2 = nn.Linear(200, 100)
            
            def forward(self, x):
                x = self.linear1(x)
                x = torch.relu(x)
                x = self.linear2(x)
                return x
        
        custom_model = CustomModel()
        booster = Booster(custom_model, self.parallel_config, self.parallel_policy)
        self.assertEqual(booster.model, custom_model)


if __name__ == "__main__":
    unittest.main()
