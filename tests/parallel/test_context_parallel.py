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
from mindiesd.parallel.context_parallel import ContextParallel, create_context_parallel
from mindiesd.parallel.sharder.policy import Policy, ModulePolicyDescription
from mindiesd.parallel.config.config import ParallelConfig
from mindiesd.parallel.utils import (
    ContextParallelInput,
    ContextParallelOutput,
    EquipartitionSharder,
    split_context_parallel_input,
    gather_context_parallel_output,
    split_context_parallel_inputs,
    gather_context_parallel_outputs
)


class TestContextParallel(unittest.TestCase):
    def setUp(self):
        # Create a simple ParallelConfig for testing
        self.parallel_config = ParallelConfig(
            dp_degree=1,
            tp_degree=1,
            sp_degree=1,
            pp_degree=1
        )
        
        # Create a simple model for testing
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear1 = nn.Linear(10, 20)
                self.linear2 = nn.Linear(20, 10)
                self.relu = nn.ReLU()
            
            def forward(self, x):
                x = self.linear1(x)
                x = self.relu(x)
                x = self.linear2(x)
                return x
        
        self.test_model = TestModel()
        
        # Create a mock policy
        class MockPolicy(Policy):
            def module_policy(self):
                return {
                    nn.Linear: ModulePolicyDescription(
                        attribute_replacement={"test_attr": "test_value"}
                    )
                }
        
        self.mock_policy = MockPolicy()
    
    def test_create_context_parallel(self):
        """Test create_context_parallel function"""
        # Test creating a ContextParallel instance
        context_parallel = create_context_parallel(self.parallel_config)
        self.assertIsInstance(context_parallel, ContextParallel)
        self.assertEqual(context_parallel.parallel_config, self.parallel_config)
    
    def test_context_parallel_init(self):
        """Test ContextParallel initialization"""
        # Initialize ContextParallel
        context_parallel = ContextParallel(self.parallel_config)
        
        # Check attributes
        self.assertEqual(context_parallel.parallel_config, self.parallel_config)
        self.assertEqual(context_parallel.original_methods, {})
    
    def test_parallel_context_manager(self):
        """Test the parallel_context context manager"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Create a simple input tensor
        input_tensor = torch.randn(2, 10)
        
        # Test the context manager
        with context_parallel.parallel_context(self.test_model, self.mock_policy):
            # Test that the model still works in the context
            output = self.test_model(input_tensor)
            self.assertEqual(output.shape, (2, 10))
        
        # Test that the context was cleaned up
        self.assertEqual(context_parallel.original_methods, {})
    
    def test_integrate_with_policy(self):
        """Test integrate_with_policy method"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Test integrating with policy
        result_policy = context_parallel.integrate_with_policy(self.mock_policy)
        
        # For now, this method just returns the policy as-is
        self.assertEqual(result_policy, self.mock_policy)
    
    def test_create_context_policy_description(self):
        """Test create_context_policy_description method"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Test creating a policy description
        attr_replacement = {"attr1": "value1", "attr2": 123}
        method_replacement = {"forward": lambda self, x: x + 1}
        
        policy_desc = context_parallel.create_context_policy_description(
            attribute_replacement=attr_replacement,
            method_replacement=method_replacement
        )
        
        # Check that the policy description was created correctly
        self.assertIsInstance(policy_desc, ModulePolicyDescription)
        self.assertEqual(policy_desc.attribute_replacement, attr_replacement)
        self.assertEqual(policy_desc.method_replacement, method_replacement)
        self.assertIsNone(policy_desc.sub_module_replacement)
    
    def test_apply_context_to_module(self):
        """Test applying context to a module"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Create a more specific policy for testing
        class TestPolicy(Policy):
            def module_policy(self):
                return {
                    "linear1": ModulePolicyDescription(
                        attribute_replacement={"test_attr": "test_value"}
                    )
                }
        
        test_policy = TestPolicy()
        
        # Apply context to the model
        context_parallel._setup_parallel_context(self.test_model, test_policy)
        
        # Check that the attribute was added to the linear1 module
        self.assertEqual(getattr(self.test_model.linear1, "test_attr", None), "test_value")
        
        # Cleanup
        context_parallel._cleanup_parallel_context(self.test_model)
    
    def test_cleanup_parallel_context(self):
        """Test cleanup_parallel_context method"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Create a policy with method replacement
        def new_forward(self, x):
            return x * 2
        
        class TestPolicy(Policy):
            def module_policy(self):
                return {
                    nn.ReLU: ModulePolicyDescription(
                        method_replacement={"forward": new_forward}
                    )
                }
        
        test_policy = TestPolicy()
        
        # Store original forward method
        original_forward = self.test_model.relu.forward
        
        # Apply context to the model
        context_parallel._setup_parallel_context(self.test_model, test_policy)
        
        # Check that the method was replaced
        self.assertNotEqual(self.test_model.relu.forward, original_forward)
        
        # Cleanup context
        context_parallel._cleanup_parallel_context(self.test_model)
        
        # Check that the original method was restored
        self.assertEqual(self.test_model.relu.forward, original_forward)
        
        # Check that original_methods is empty
        self.assertEqual(context_parallel.original_methods, {})
    
    def test_get_module_by_name(self):
        """Test _get_module_by_name method"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Get module by name
        linear1 = context_parallel._get_module_by_name(self.test_model, "linear1")
        self.assertEqual(linear1, self.test_model.linear1)
        
        # Get non-existent module
        non_existent = context_parallel._get_module_by_name(self.test_model, "non_existent")
        self.assertIsNone(non_existent)
    
    def test_get_module_name(self):
        """Test _get_module_name method"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Get module name
        module_name = context_parallel._get_module_name(self.test_model.linear1)
        self.assertEqual(module_name, "linear1")
    
    def test_context_parallel_with_input_output(self):
        """Test ContextParallel with ContextParallelInput and ContextParallelOutput in policy"""
        # Create ContextParallel instance
        context_parallel = ContextParallel(self.parallel_config)
        
        # Create ContextParallelInput and ContextParallelOutput instances
        cp_input = ContextParallelInput(split_dim=1, expected_dims=2, split_output=False)
        cp_output = ContextParallelOutput(gather_dim=1, expected_dims=2)
        
        # Store references to the instances in the model for verification
        def store_cp_instances(self, cp_input_ref, cp_output_ref):
            self.cp_input = cp_input_ref
            self.cp_output = cp_output_ref
        
        # Create a policy that adds the ContextParallelInput and ContextParallelOutput as attributes
        class TestPolicy(Policy):
            def module_policy(self):
                return {
                    "linear1": ModulePolicyDescription(
                        attribute_replacement={
                            "cp_input": cp_input,
                            "cp_output": cp_output
                        }
                    )
                }
        
        test_policy = TestPolicy()
        
        # Apply context to the model
        context_parallel._setup_parallel_context(self.test_model, test_policy)
        
        # Verify that the ContextParallelInput and ContextParallelOutput were added as attributes
        self.assertIsInstance(getattr(self.test_model.linear1, "cp_input", None), ContextParallelInput)
        self.assertIsInstance(getattr(self.test_model.linear1, "cp_output", None), ContextParallelOutput)
        
        # Verify attribute values
        linear1 = self.test_model.linear1
        self.assertEqual(linear1.cp_input.split_dim, 1)
        self.assertEqual(linear1.cp_input.expected_dims, 2)
        self.assertEqual(linear1.cp_input.split_output, False)
        
        self.assertEqual(linear1.cp_output.gather_dim, 1)
        self.assertEqual(linear1.cp_output.expected_dims, 2)
        
        # Verify that we can use these instances with split and gather functions
        from mindiesd.parallel.utils import split_context_parallel_input, gather_context_parallel_output
        
        # Create a test tensor
        test_tensor = torch.randn(2, 10)
        
        # Split should return the same tensor when world size is 1 (mocked)
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                split_result = split_context_parallel_input(test_tensor, linear1.cp_input)
                # Should return the same shape when world size is 1
                self.assertEqual(split_result.shape, test_tensor.shape)
                
                # Gather should return the same tensor when world size is 1 (mocked)
                gather_result = gather_context_parallel_output(split_result, linear1.cp_output)
                self.assertEqual(gather_result.shape, test_tensor.shape)
        
        # Cleanup
        context_parallel._cleanup_parallel_context(self.test_model)


class TestContextParallelUtils(unittest.TestCase):
    """Test cases for context parallel utility functions"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.tensor = torch.randn(8, 16, 32)
        self.split_dim = 1
        self.gather_dim = 1
    
    def test_context_parallel_input_init(self):
        """Test ContextParallelInput initialization"""
        cp_input = ContextParallelInput(
            split_dim=1,
            expected_dims=3,
            split_output=False
        )
        self.assertEqual(cp_input.split_dim, 1)
        self.assertEqual(cp_input.expected_dims, 3)
        self.assertEqual(cp_input.split_output, False)
    
    def test_context_parallel_output_init(self):
        """Test ContextParallelOutput initialization"""
        cp_output = ContextParallelOutput(
            gather_dim=1,
            expected_dims=3
        )
        self.assertEqual(cp_output.gather_dim, 1)
        self.assertEqual(cp_output.expected_dims, 3)
    
    @patch('torch.distributed.get_world_size', return_value=1)
    @patch('torch.distributed.get_rank', return_value=0)
    def test_equipartition_sharder_single_rank(self, mock_rank, mock_world_size):
        """Test EquipartitionSharder with single rank"""
        # Test shard with single rank
        sharded = EquipartitionSharder.shard(self.tensor, self.split_dim)
        self.assertEqual(sharded.shape, self.tensor.shape)
        
        # Test unshard with single rank
        unsharded = EquipartitionSharder.unshard(sharded, self.gather_dim)
        self.assertEqual(unsharded.shape, self.tensor.shape)
    
    @patch('torch.distributed.get_world_size', return_value=2)
    @patch('torch.distributed.get_rank', return_value=0)
    def test_equipartition_sharder_shard(self, mock_rank, mock_world_size):
        """Test EquipartitionSharder shard method"""
        sharded = EquipartitionSharder.shard(self.tensor, self.split_dim)
        expected_shape = list(self.tensor.shape)
        expected_shape[self.split_dim] = expected_shape[self.split_dim] // 2
        self.assertEqual(sharded.shape, tuple(expected_shape))
    
    @patch('torch.distributed.get_world_size', return_value=2)
    @patch('torch.distributed.get_rank', return_value=0)
    @patch('torch.distributed.all_gather')
    def test_equipartition_sharder_unshard(self, mock_all_gather, mock_rank, mock_world_size):
        """Test EquipartitionSharder unshard method"""
        # Create a sharded tensor
        sharded_shape = list(self.tensor.shape)
        sharded_shape[self.split_dim] = sharded_shape[self.split_dim] // 2
        sharded = torch.randn(*sharded_shape)
        
        # Mock all_gather to return two copies of the sharded tensor
        mock_all_gather.side_effect = lambda tensor_list, tensor, **kwargs: [tensor_list[i].copy_(tensor) for i in range(2)]
        
        unsharded = EquipartitionSharder.unshard(sharded, self.gather_dim)
        self.assertEqual(unsharded.shape, self.tensor.shape)
    
    def test_split_context_parallel_input(self):
        """Test split_context_parallel_input function"""
        cp_input = ContextParallelInput(
            split_dim=self.split_dim,
            expected_dims=self.tensor.dim()
        )
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                split_tensor = split_context_parallel_input(self.tensor, cp_input)
                self.assertEqual(split_tensor.shape, self.tensor.shape)
    
    def test_gather_context_parallel_output(self):
        """Test gather_context_parallel_output function"""
        cp_output = ContextParallelOutput(
            gather_dim=self.gather_dim,
            expected_dims=self.tensor.dim()
        )
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                gathered_tensor = gather_context_parallel_output(self.tensor, cp_output)
                self.assertEqual(gathered_tensor.shape, self.tensor.shape)
    
    def test_split_context_parallel_inputs_tensor(self):
        """Test split_context_parallel_inputs with a single tensor"""
        cp_input = ContextParallelInput(split_dim=self.split_dim)
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                result = split_context_parallel_inputs(self.tensor, cp_input)
                self.assertEqual(result.shape, self.tensor.shape)
    
    def test_split_context_parallel_inputs_list(self):
        """Test split_context_parallel_inputs with a list of tensors"""
        tensor_list = [self.tensor, self.tensor.clone()]
        cp_input_list = [
            ContextParallelInput(split_dim=self.split_dim),
            ContextParallelInput(split_dim=self.split_dim)
        ]
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                result = split_context_parallel_inputs(tensor_list, cp_input_list)
                self.assertEqual(len(result), len(tensor_list))
                for i in range(len(result)):
                    self.assertEqual(result[i].shape, tensor_list[i].shape)
    
    def test_gather_context_parallel_outputs_tensor(self):
        """Test gather_context_parallel_outputs with a single tensor"""
        cp_output = ContextParallelOutput(gather_dim=self.gather_dim)
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                result = gather_context_parallel_outputs(self.tensor, cp_output)
                self.assertEqual(result.shape, self.tensor.shape)
    
    def test_gather_context_parallel_outputs_list(self):
        """Test gather_context_parallel_outputs with a list of tensors"""
        tensor_list = [self.tensor, self.tensor.clone()]
        cp_output_list = [
            ContextParallelOutput(gather_dim=self.gather_dim),
            ContextParallelOutput(gather_dim=self.gather_dim)
        ]
        
        with patch('torch.distributed.get_world_size', return_value=1):
            with patch('torch.distributed.get_rank', return_value=0):
                result = gather_context_parallel_outputs(tensor_list, cp_output_list)
                self.assertEqual(len(result), len(tensor_list))
                for i in range(len(result)):
                    self.assertEqual(result[i].shape, tensor_list[i].shape)


if __name__ == "__main__":
    unittest.main()
