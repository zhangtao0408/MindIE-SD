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

from mindiesd.parallel.distributed.group_coordinator import GroupCoordinator, TensorMetadata


class TestGroupCoordinator(unittest.TestCase):
    def setUp(self):
        # Mock basic distributed functions
        self.mock_dist = MagicMock()
        self.mock_dist.get_rank.return_value = 0
        self.mock_dist.get_world_size.return_value = 1
        
        # Mock process group
        self.mock_pg = MagicMock()
        self.mock_pg.size.return_value = 1
        self.mock_pg.rank.return_value = 0
    
    @patch('torch.distributed.new_group')
    @patch('torch.distributed.get_rank')
    @patch('torch.distributed.get_world_size')
    def test_tensor_metadata(self, mock_get_world_size, mock_get_rank, mock_new_group):
        """Test TensorMetadata namedtuple"""
        # Create a TensorMetadata instance
        device = torch.device('cuda:0')
        dtype = torch.float32
        size = (2, 3, 4)
        
        metadata = TensorMetadata(device=device, dtype=dtype, size=size)
        
        # Check attributes
        self.assertEqual(metadata.device, device)
        self.assertEqual(metadata.dtype, dtype)
        self.assertEqual(metadata.size, size)
    
    @patch('torch.distributed.new_group')
    @patch('torch.distributed.get_rank')
    @patch('torch.distributed.get_world_size')
    def test_group_coordinator_init(self, mock_get_world_size, mock_get_rank, mock_new_group):
        """Test GroupCoordinator initialization"""
        # Mock return values
        mock_get_rank.return_value = 0
        mock_get_world_size.return_value = 1
        mock_new_group.return_value = self.mock_pg
        
        # Create a simple process group
        ranks = [0]
        
        # Initialize GroupCoordinator
        coordinator = GroupCoordinator(ranks)
        
        # Check basic attributes
        self.assertEqual(coordinator.rank, 0)
        self.assertEqual(coordinator.ranks, ranks)
        self.assertEqual(coordinator.world_size, 1)
    
    @patch('torch.distributed.new_group')
    @patch('torch.distributed.get_rank')
    @patch('torch.distributed.get_world_size')
    def test_group_coordinator_with_multiple_ranks(self, mock_get_world_size, mock_get_rank, mock_new_group):
        """Test GroupCoordinator with multiple ranks"""
        # Mock return values
        mock_get_rank.return_value = 1  # Rank 1 in global group
        mock_get_world_size.return_value = 4
        mock_new_group.return_value = self.mock_pg
        
        # Create a process group with ranks [0, 1, 2, 3]
        ranks = [0, 1, 2, 3]
        
        # Initialize GroupCoordinator
        coordinator = GroupCoordinator(ranks)
        
        # Check attributes
        self.assertEqual(coordinator.rank, 1)
        self.assertEqual(coordinator.ranks, ranks)
        self.assertEqual(coordinator.world_size, 4)
    
    def test_has_long_ctx_attn(self):
        """Test HAS_LONG_CTX_ATTN constant"""
        from mindiesd.parallel.distributed.group_coordinator import HAS_LONG_CTX_ATTN
        self.assertIsInstance(HAS_LONG_CTX_ATTN, bool)


if __name__ == "__main__":
    unittest.main()
