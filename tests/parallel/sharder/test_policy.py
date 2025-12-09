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
import torch
import torch.nn as nn
from mindiesd.parallel.sharder.policy import (
    SubModuleReplacementDescription,
    ModulePolicyDescription,
    Policy
)
from mindiesd.parallel.config.config import ParallelConfig


class TestSubModuleReplacementDescription(unittest.TestCase):
    def test_sub_module_replacement_description_init(self):
        """Test SubModuleReplacementDescription initialization"""
        # Create a simple target module class for testing
        class MockTargetModule(nn.Module):
            def __init__(self):
                super().__init__()
            
            @classmethod
            def from_native_module(cls, native_module):
                return cls()
        
        # Test basic initialization
        suffix = "linear_layer"
        target_module = MockTargetModule
        kwargs = {"param1": "value1", "param2": 123}
        
        description = SubModuleReplacementDescription(
            suffix=suffix,
            target_module=target_module,
            kwargs=kwargs,
            ignore_if_not_exist=False
        )
        
        # Check attributes
        self.assertEqual(description.suffix, suffix)
        self.assertEqual(description.target_module, target_module)
        self.assertEqual(description.kwargs, kwargs)
        self.assertFalse(description.ignore_if_not_exist)
    
    def test_sub_module_replacement_description_with_defaults(self):
        """Test SubModuleReplacementDescription with default values"""
        # Create a simple target module class for testing
        class MockTargetModule(nn.Module):
            def __init__(self):
                super().__init__()
            
            @classmethod
            def from_native_module(cls, native_module):
                return cls()
        
        # Test with only required parameters
        description = SubModuleReplacementDescription(
            suffix="test_suffix",
            target_module=MockTargetModule
        )
        
        # Check default values
        self.assertIsNone(description.kwargs)
        self.assertFalse(description.ignore_if_not_exist)
    
    def test_sub_module_replacement_description_ignore_if_not_exist(self):
        """Test SubModuleReplacementDescription with ignore_if_not_exist=True"""
        # Create a simple target module class for testing
        class MockTargetModule(nn.Module):
            def __init__(self):
                super().__init__()
            
            @classmethod
            def from_native_module(cls, native_module):
                return cls()
        
        # Test with ignore_if_not_exist=True
        description = SubModuleReplacementDescription(
            suffix="test_suffix",
            target_module=MockTargetModule,
            ignore_if_not_exist=True
        )
        
        # Check that ignore_if_not_exist is True
        self.assertTrue(description.ignore_if_not_exist)


class TestModulePolicyDescription(unittest.TestCase):
    def test_module_policy_description_init(self):
        """Test ModulePolicyDescription initialization"""
        # Create test data
        attribute_replacement = {"attr1": "value1", "attr2": 123}
        
        def param_replacement_func(module):
            module.weight = nn.Parameter(torch.randn(10, 10))
        
        param_replacement = [param_replacement_func]
        
        class MockTargetModule(nn.Module):
            def __init__(self):
                super().__init__()
            
            @classmethod
            def from_native_module(cls, native_module):
                return cls()
        
        sub_module_replacement = [
            SubModuleReplacementDescription(
                suffix="linear",
                target_module=MockTargetModule
            )
        ]
        
        method_replacement = {
            "forward": lambda self, x: x + 1
        }
        
        # Initialize ModulePolicyDescription with all parameters
        description = ModulePolicyDescription(
            attribute_replacement=attribute_replacement,
            param_replacement=param_replacement,
            sub_module_replacement=sub_module_replacement,
            method_replacement=method_replacement
        )
        
        # Check attributes
        self.assertEqual(description.attribute_replacement, attribute_replacement)
        self.assertEqual(description.param_replacement, param_replacement)
        self.assertEqual(description.sub_module_replacement, sub_module_replacement)
        self.assertEqual(description.method_replacement, method_replacement)
    
    def test_module_policy_description_with_defaults(self):
        """Test ModulePolicyDescription with default values"""
        # Initialize with no parameters
        description = ModulePolicyDescription()
        
        # Check default values
        self.assertIsNone(description.attribute_replacement)
        self.assertIsNone(description.param_replacement)
        self.assertIsNone(description.sub_module_replacement)
        self.assertIsNone(description.method_replacement)


class TestPolicy(unittest.TestCase):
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
    
    def test_policy_subclass(self):
        """Test creating a subclass of Policy"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy
        policy = ConcretePolicy()
        
        # Check that it's a Policy instance
        self.assertIsInstance(policy, Policy)
    
    def test_policy_set_model(self):
        """Test Policy.set_model method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy and set the model
        policy = ConcretePolicy()
        policy.set_model(self.test_model)
        
        # Check that the model is set
        self.assertEqual(policy.model, self.test_model)
    
    def test_policy_set_shard_config(self):
        """Test Policy.set_shard_config method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy and set the shard config
        policy = ConcretePolicy()
        policy.set_shard_config(self.parallel_config)
        
        # Check that the shard config is set
        self.assertEqual(policy.parallel_config, self.parallel_config)
    
    def test_policy_preprocess(self):
        """Test Policy.preprocess method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy and set the model
        policy = ConcretePolicy()
        policy.set_model(self.test_model)
        
        # Call preprocess
        result_model = policy.preprocess()
        
        # Check that it returns the same model (default implementation)
        self.assertEqual(result_model, self.test_model)
    
    def test_policy_postprocess(self):
        """Test Policy.postprocess method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy and set the model
        policy = ConcretePolicy()
        policy.set_model(self.test_model)
        
        # Call postprocess
        result_model = policy.postprocess()
        
        # Check that it returns the same model (default implementation)
        self.assertEqual(result_model, self.test_model)
    
    def test_append_or_create_submodule_replacement(self):
        """Test Policy.append_or_create_submodule_replacement method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy
        policy = ConcretePolicy()
        
        # Create a submodule replacement description
        class MockTargetModule(nn.Module):
            def __init__(self):
                super().__init__()
            
            @classmethod
            def from_native_module(cls, native_module):
                return cls()
        
        submodule_desc = SubModuleReplacementDescription(
            suffix="linear",
            target_module=MockTargetModule
        )
        
        # Create an empty policy dictionary
        test_policy_dict = {}
        
        # Call append_or_create_submodule_replacement
        target_key = "test_module"
        updated_policy = policy.append_or_create_submodule_replacement(
            submodule_desc,
            test_policy_dict,
            target_key
        )
        
        # Check that the policy was updated
        self.assertIn(target_key, updated_policy)
        self.assertIsInstance(updated_policy[target_key], ModulePolicyDescription)
        self.assertEqual(len(updated_policy[target_key].sub_module_replacement), 1)
    
    def test_append_or_create_method_replacement(self):
        """Test Policy.append_or_create_method_replacement method"""
        # Create a concrete subclass of Policy
        class ConcretePolicy(Policy):
            def module_policy(self):
                return {}
        
        # Initialize the policy
        policy = ConcretePolicy()
        
        # Create a method replacement dictionary
        method_replacement = {
            "forward": lambda self, x: x * 2
        }
        
        # Create an empty policy dictionary
        test_policy_dict = {}
        
        # Call append_or_create_method_replacement
        target_key = "test_module"
        updated_policy = policy.append_or_create_method_replacement(
            method_replacement,
            test_policy_dict,
            target_key
        )
        
        # Check that the policy was updated
        self.assertIn(target_key, updated_policy)
        self.assertIsInstance(updated_policy[target_key], ModulePolicyDescription)
        self.assertEqual(updated_policy[target_key].method_replacement, method_replacement)


if __name__ == "__main__":
    unittest.main()
