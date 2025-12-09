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
from mindiesd.parallel.sharder.sharder import ModelSharder
from mindiesd.parallel.sharder.policy import Policy, ModulePolicyDescription
from mindiesd.parallel.config.config import ParallelConfig


class TestModelSharder(unittest.TestCase):
    def setUp(self):
        # Create a simple ParallelConfig for testing
        self.parallel_config = ParallelConfig(
            dp_degree=1,
            tp_degree=1,
            sp_degree=1,
            pp_degree=1
        )
        
        # Create a simple model for testing
        self.test_model = nn.Sequential(
            nn.Linear(10, 20),
            nn.ReLU(),
            nn.Linear(20, 10)
        )
        
        # Create a mock policy that returns an empty module policy
        class MockPolicy(Policy):
            def __init__(self):
                super().__init__()
                self.model = None
                self.parallel_config = None
            
            def set_model(self, model):
                self.model = model
            
            def set_shard_config(self, parallel_config):
                self.parallel_config = parallel_config
            
            def preprocess(self):
                return self.model
            
            def module_policy(self):
                return {}
            
            def postprocess(self):
                return self.model
        
        self.mock_policy = MockPolicy()
    
    def test_model_sharder_init(self):
        """Test ModelSharder initialization"""
        # Initialize ModelSharder
        sharder = ModelSharder(
            model=self.test_model,
            policy=self.mock_policy,
            parallel_config=self.parallel_config
        )
        
        # Check attributes
        self.assertEqual(sharder.model, self.test_model)
        self.assertEqual(sharder.policy, self.mock_policy)
        self.assertEqual(sharder.parallel_config, self.parallel_config)
    
    @patch('mindiesd.parallel.sharder.sharder.ModelSharder._replace_module')
    def test_model_sharder_shard(self, mock_replace_module):
        """Test ModelSharder.shard method"""
        # Initialize ModelSharder
        sharder = ModelSharder(
            model=self.test_model,
            policy=self.mock_policy,
            parallel_config=self.parallel_config
        )
        
        # Mock the policy methods
        with patch.object(self.mock_policy, 'preprocess', return_value=self.test_model) as mock_preprocess:
            with patch.object(self.mock_policy, 'postprocess', return_value=self.test_model) as mock_postprocess:
                # Call shard method
                sharded_model = sharder.shard()
                
                # Check that the methods were called in order
                self.mock_policy.set_model.assert_called_once_with(self.test_model)
                self.mock_policy.set_shard_config.assert_called_once_with(self.parallel_config)
                mock_preprocess.assert_called_once()
                mock_replace_module.assert_called_once()
                mock_postprocess.assert_called_once()
                
                # Check that the returned model is the expected one
                self.assertEqual(sharded_model, self.test_model)
    
    def test_model_sharder_with_concrete_policy(self):
        """Test ModelSharder with a concrete policy"""
        # Create a concrete policy that returns a simple module policy
        class ConcretePolicy(Policy):
            def __init__(self):
                super().__init__()
                self.model = None
            
            def set_model(self, model):
                self.model = model
            
            def set_shard_config(self, parallel_config):
                self.parallel_config = parallel_config
            
            def preprocess(self):
                return self.model
            
            def module_policy(self):
                # Return a simple module policy
                return {
                    nn.Linear: ModulePolicyDescription(
                        attribute_replacement={"bias": None}
                    )
                }
            
            def postprocess(self):
                return self.model
        
        # Create a simple model with linear layers
        test_model = nn.Linear(10, 20)
        original_bias = test_model.bias.clone() if test_model.bias is not None else None
        
        # Initialize ModelSharder with concrete policy
        sharder = ModelSharder(
            model=test_model,
            policy=ConcretePolicy(),
            parallel_config=self.parallel_config
        )
        
        # Patch the _recursive_replace_layer method to test attribute replacement
        with patch.object(sharder, '_recursive_replace_layer') as mock_recursive_replace:
            # Call shard method
            sharded_model = sharder.shard()
            
            # Check that _recursive_replace_layer was called
            self.assertTrue(mock_recursive_replace.called)
    
    @patch('mindiesd.parallel.sharder.sharder.set_nested_attr')
    def test_model_sharder_replace_attr(self, mock_setattr):
        """Test ModelSharder._replace_attr method"""
        # Initialize ModelSharder
        sharder = ModelSharder(
            model=self.test_model,
            policy=self.mock_policy,
            parallel_config=self.parallel_config
        )
        
        # Create a simple test module
        test_module = nn.Linear(10, 20)
        
        # Define attribute replacements
        attr_replacement = {
            "in_features": 5,
            "out_features": 15,
            "bias": None
        }
        
        # Access the private method _replace_attr
        # Note: In Python, we can access private methods with _ClassName__method
        replace_attr_method = sharder._ModelSharder__replace_attr
        
        # Call the method
        replace_attr_method(test_module, attr_replacement)
        
        # Check that set_nested_attr was called for each attribute
        self.assertEqual(mock_setattr.call_count, len(attr_replacement))
    
    def test_model_sharder_with_different_models(self):
        """Test ModelSharder with different types of models"""
        # Test with a more complex sequential model
        complex_model = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 10)
        )
        
        # Initialize ModelSharder
        sharder = ModelSharder(
            model=complex_model,
            policy=self.mock_policy,
            parallel_config=self.parallel_config
        )
        
        # Check initialization
        self.assertEqual(sharder.model, complex_model)
        
        # Test with a custom model
        class CustomModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(10, 20)
                self.relu = nn.ReLU()
                self.linear2 = nn.Linear(20, 10)
            
            def forward(self, x):
                x = self.linear1(x)
                x = self.relu(x)
                x = self.linear2(x)
                return x
        
        custom_model = CustomModel()
        
        # Initialize ModelSharder
        sharder = ModelSharder(
            model=custom_model,
            policy=self.mock_policy,
            parallel_config=self.parallel_config
        )
        
        # Check initialization
        self.assertEqual(sharder.model, custom_model)


if __name__ == "__main__":
    unittest.main()
