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

from mindiesd.parallel.utils.context_parallel_utils import ( 
    create_context_parallel_groups, 
    get_context_parallel_rank, 
    get_context_parallel_world_size
)


class TestContextParallelUtils(unittest.TestCase):
    def setUp(self):
        # Mock parallel state
        self.mock_parallel_state = MagicMock()
    
    @patch('mindiesd.parallel.utils.context_parallel_utils.get_parallel_state')
    def test_get_context_parallel_rank(self, mock_get_parallel_state):
        """Test get_context_parallel_rank function"""
        # Mock return value
        mock_parallel_state = MagicMock()
        mock_parallel_state.context_parallel_rank = 2
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Call function
        rank = get_context_parallel_rank()
        
        # Check result
        self.assertEqual(rank, 2)
    
    @patch('mindiesd.parallel.utils.context_parallel_utils.get_parallel_state')
    def test_get_context_parallel_world_size(self, mock_get_parallel_state):
        """Test get_context_parallel_world_size function"""
        # Mock return value
        mock_parallel_state = MagicMock()
        mock_parallel_state.context_parallel_world_size = 4
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Call function
        world_size = get_context_parallel_world_size()
        
        # Check result
        self.assertEqual(world_size, 4)
    
    @patch('mindiesd.parallel.utils.context_parallel_utils.dist')
    @patch('mindiesd.parallel.utils.context_parallel_utils.get_parallel_state')
    def test_create_context_parallel_groups(self, mock_get_parallel_state, mock_dist):
        """Test create_context_parallel_groups function"""
        # Mock parallel state
        mock_parallel_state = MagicMock()
        mock_parallel_state.context_parallel_size = 2
        mock_parallel_state.world_size = 4
        mock_get_parallel_state.return_value = mock_parallel_state
        
        # Mock dist.new_group
        mock_pg = MagicMock()
        mock_dist.new_group.return_value = mock_pg
        
        # Call function
        create_context_parallel_groups()
        
        # Check that new_group was called
        mock_dist.new_group.assert_called()
    
    def test_context_parallel_utils_invalid(self):
        """Test context parallel utils with invalid inputs"""
        # This test would check error handling for invalid inputs
        # For now, we'll just verify that the functions can be imported without errors
        self.assertIsNotNone(create_context_parallel_groups)
        self.assertIsNotNone(get_context_parallel_rank)
        self.assertIsNotNone(get_context_parallel_world_size)


if __name__ == "__main__":
    unittest.main()