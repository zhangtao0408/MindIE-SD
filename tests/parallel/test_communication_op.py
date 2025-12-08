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
import torch.distributed as dist

from mindiesd.parallel.communication_op import _gather, _split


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


if __name__ == "__main__":
    unittest.main()
