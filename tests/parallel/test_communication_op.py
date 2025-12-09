#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from unittest.mock import patch, MagicMock
import torch
import torch.distributed as dist

from mindiesd.parallel.communication_op import (_gather, _split, all_to_all_4D, 
                                               set_vae_patch_parallel, get_vae_patch_parallel,
                                               enable_data_parallel, Parallel_VAE_SP)


class TestCommunicationOp(unittest.TestCase):
    def setUp(self):
        self.device = "npu"
        self.dtype = torch.float16
        self.test_tensor = torch.randn(2, 4, 8, dtype=self.dtype)
    
    @patch('torch.distributed.get_world_size')
    def test_gather_single_process(self, mock_get_world_size):
        """Test _gather function in single process mode"""
        # Mock single process
        mock_get_world_size.return_value = 1
        
        # Call _gather and check result
        result = _gather(self.test_tensor, dim=1)
        
        # In single process mode, the result should be the same as input
        self.assertTrue(torch.allclose(result, self.test_tensor))
        self.assertEqual(result.shape, self.test_tensor.shape)
    
    @patch('torch.distributed.get_world_size')
    @patch('torch.distributed.all_gather')
    def test_gather_multiple_processes(self, mock_all_gather, mock_get_world_size):
        """Test _gather function in multiple processes mode"""
        # Mock 2 processes
        mock_get_world_size.return_value = 2
        
        # Create mock tensor list for all_gather
        world_size = 2
        tensor_list = [torch.randn_like(self.test_tensor) for _ in range(world_size)]
        mock_all_gather.return_value = None
        
        # Call _gather and check behavior
        result = _gather(self.test_tensor, dim=1)
        
        # Check that all_gather was called
        mock_all_gather.assert_called_once()
        
        # Check that the result shape is correct (should be doubled in dim=1)
        expected_shape = list(self.test_tensor.shape)
        expected_shape[1] *= world_size
        self.assertEqual(result.shape, tuple(expected_shape))
    
    @patch('torch.distributed.get_world_size')
    def test_split_single_process(self, mock_get_world_size):
        """Test _split function in single process mode"""
        # Mock single process
        mock_get_world_size.return_value = 1
        
        # Call _split and check result
        result = _split(self.test_tensor, dim=1)
        
        # In single process mode, the result should be the same as input
        self.assertTrue(torch.allclose(result, self.test_tensor))
        self.assertEqual(result.shape, self.test_tensor.shape)
    
    @patch('torch.distributed.get_world_size')
    @patch('torch.distributed.get_rank')
    def test_split_multiple_processes(self, mock_get_rank, mock_get_world_size):
        """Test _split function in multiple processes mode"""
        # Mock 2 processes, rank 0
        mock_get_world_size.return_value = 2
        mock_get_rank.return_value = 0
        
        # Call _split and check result
        result = _split(self.test_tensor, dim=1)
        
        # Check that the result shape is correct (should be halved in dim=1)
        expected_shape = list(self.test_tensor.shape)
        expected_shape[1] //= 2
        self.assertEqual(result.shape, tuple(expected_shape))
    
    @patch('torch.distributed.get_world_size')
    @patch('torch.distributed.get_rank')
    def test_split_with_invalid_dimension(self, mock_get_rank, mock_get_world_size):
        """Test _split function with invalid dimension size"""
        # Mock 3 processes (dim=1 size is 4, which is not divisible by 3)
        mock_get_world_size.return_value = 3
        mock_get_rank.return_value = 0
        
        # Should raise assertion error
        with self.assertRaises(AssertionError):
            _split(self.test_tensor, dim=1)
    
    def test_gather_with_different_dimensions(self):
        """Test _gather function with different dimensions"""
        # Test with dim=0
        with patch('torch.distributed.get_world_size', return_value=2):
            with patch('torch.distributed.all_gather'):
                result = _gather(self.test_tensor, dim=0)
                expected_shape = list(self.test_tensor.shape)
                expected_shape[0] *= 2
                self.assertEqual(result.shape, tuple(expected_shape))
        
        # Test with dim=-1 (last dimension)
        with patch('torch.distributed.get_world_size', return_value=2):
            with patch('torch.distributed.all_gather'):
                result = _gather(self.test_tensor, dim=-1)
                expected_shape = list(self.test_tensor.shape)
                expected_shape[-1] *= 2
                self.assertEqual(result.shape, tuple(expected_shape))
    
    def test_split_with_different_dimensions(self):
        """Test _split function with different dimensions"""
        # Test with dim=0
        with patch('torch.distributed.get_world_size', return_value=2):
            with patch('torch.distributed.get_rank', return_value=0):
                result = _split(self.test_tensor, dim=0)
                expected_shape = list(self.test_tensor.shape)
                expected_shape[0] //= 2
                self.assertEqual(result.shape, tuple(expected_shape))
        
        # Test with dim=-1 (last dimension)
        with patch('torch.distributed.get_world_size', return_value=2):
            with patch('torch.distributed.get_rank', return_value=1):
                result = _split(self.test_tensor, dim=-1)
                expected_shape = list(self.test_tensor.shape)
                expected_shape[-1] //= 2
                self.assertEqual(result.shape, tuple(expected_shape))
    
    @patch('torch.distributed.get_world_size')
    def test_all_to_all_4D_scatter_2_gather_1(self, mock_get_world_size):
        """Test all_to_all_4D function with scatter_idx=2, gather_idx=1"""
        # Mock 2 processes
        mock_get_world_size.return_value = 2
        
        # Create 4D test tensor
        test_tensor = torch.randn(2, 2, 4, 8, dtype=self.dtype)  # (bs, seqlen/P, hc, hs)
        
        with patch('torch.distributed.all_to_all_single'):
            result = all_to_all_4D(test_tensor, scatter_idx=2, gather_idx=1)
            
            # Expected shape: (bs, seqlen, hc/P, hs)
            expected_shape = (2, 4, 2, 8)
            self.assertEqual(result.shape, expected_shape)
    
    @patch('torch.distributed.get_world_size')
    def test_all_to_all_4D_scatter_1_gather_2(self, mock_get_world_size):
        """Test all_to_all_4D function with scatter_idx=1, gather_idx=2"""
        # Mock 2 processes
        mock_get_world_size.return_value = 2
        
        # Create 4D test tensor
        test_tensor = torch.randn(2, 4, 2, 8, dtype=self.dtype)  # (bs, seqlen, hc/P, hs)
        
        with patch('torch.distributed.all_to_all_single'):
            result = all_to_all_4D(test_tensor, scatter_idx=1, gather_idx=2)
            
            # Expected shape: (bs, seqlen/P, hc, hs)
            expected_shape = (2, 2, 4, 8)
            self.assertEqual(result.shape, expected_shape)
    
    def test_all_to_all_4D_invalid_dim(self):
        """Test all_to_all_4D function with invalid dimension tensor"""
        # Create 3D test tensor (should raise assertion)
        test_tensor = torch.randn(2, 4, 8, dtype=self.dtype)
        
        # Should raise assertion error
        with self.assertRaises(AssertionError):
            all_to_all_4D(test_tensor)
    
    def test_parallel_vae_sp_init(self):
        """Test Parallel_VAE_SP initialization"""
        # Mock dist functions
        with patch('torch.distributed.get_rank', return_value=0):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.new_group'):
                    # Create Parallel_VAE_SP instance
                    vae_sp = Parallel_VAE_SP(h_split=2, w_split=2, all_pp_group_ranks=[[0, 1, 2, 3]])
                    
                    # Check attributes
                    self.assertEqual(vae_sp.h_split, 2)
                    self.assertEqual(vae_sp.w_split, 2)
                    self.assertEqual(vae_sp.world_size, 4)
                    self.assertEqual(vae_sp.rank, 0)
    
    def test_parallel_vae_sp_patch_dispatch(self):
        """Test Parallel_VAE_SP patch and dispatch methods"""
        # Mock dist functions
        with patch('torch.distributed.get_rank', return_value=0):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.new_group'):
                    # Create Parallel_VAE_SP instance
                    vae_sp = Parallel_VAE_SP(h_split=2, w_split=2, all_pp_group_ranks=[[0, 1, 2, 3]])
                    
                    # Create test tensor
                    test_tensor = torch.randn(2, 4, 8, 8, dtype=self.dtype)  # [b, c, h, w]
                    
                    # Test patch method
                    local_patch = vae_sp.patch(test_tensor)
                    
                    # Check shape (should be smaller in h and w dimensions)
                    self.assertEqual(local_patch.shape[0], test_tensor.shape[0])
                    self.assertEqual(local_patch.shape[1], test_tensor.shape[1])
                    self.assertLess(local_patch.shape[2], test_tensor.shape[2])
                    self.assertLess(local_patch.shape[3], test_tensor.shape[3])
                    
                    # Test dispatch method (with mocked all_gather)
                    with patch('torch.distributed.all_gather'):
                        with patch('torch.distributed.get_world_size', return_value=4):
                            result = vae_sp.dispatch(local_patch)
                            # Check shape (should be same as input)
                            self.assertEqual(result.shape, test_tensor.shape)
    
    def test_vae_patch_parallel(self):
        """Test vae_patch_parallel functions"""
        # Mock vae model
        mock_vae = MagicMock()
        
        # Mock dist functions
        with patch('torch.distributed.get_rank', return_value=0):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.new_group'):
                    # Test set_vae_patch_parallel
                    original_func = set_vae_patch_parallel(
                        mock_vae, h_split=2, w_split=2, all_pp_group_ranks=[[0, 1, 2, 3]]
                    )
                    
                    # Test get_vae_patch_parallel
                    vae_pp = get_vae_patch_parallel()
                    self.assertIsNotNone(vae_pp)
    
    def test_enable_data_parallel_decorator(self):
        """Test enable_data_parallel decorator"""
        # Create a test class with a method to decorate
        class TestClass:
            @enable_data_parallel
            def test_method(self, *args, **kwargs):
                return kwargs.get('prompt', [])
        
        # Create instance
        test_obj = TestClass()
        
        # Test with single prompt
        result = test_obj.test_method(prompt="test")
        self.assertEqual(result, ["test"])
        
        # Test with list prompt
        with patch('mindiesd.parallel.communication_op.get_runtime_state'):
            with patch('mindiesd.parallel.communication_op.get_world_group'):
                with patch('mindiesd.parallel.communication_op.get_dit_world_size'):
                    with patch('mindiesd.parallel.communication_op.get_data_parallel_world_size'):
                        result = test_obj.test_method(prompt=["test1", "test2", "test3", "test4"])
                        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
