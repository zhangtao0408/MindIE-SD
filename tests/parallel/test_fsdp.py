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
import torch.nn as nn

from mindiesd.parallel.fsdp.fsdp_wrapper import apply_fsdp


class TestFSDPWrapper(unittest.TestCase):
    def setUp(self):
        # Create a simple model for testing
        self.model = nn.Linear(100, 100)
    
    @patch('torch.distributed.fsdp.fully_shard')
    @patch('torch.__version__', '2.6.0')
    def test_apply_fsdp_torch_26(self, mock_fully_shard):
        """Test apply_fsdp with PyTorch 2.6+"""
        # Mock return value
        mock_fsdp_model = MagicMock()
        mock_fully_shard.return_value = mock_fsdp_model
        
        # Call apply_fsdp
        result = apply_fsdp(self.model, use_offloading=True)
        
        # Check that fully_shard was called
        mock_fully_shard.assert_called_once()
        
        # Check result
        self.assertEqual(result, mock_fsdp_model)
    
    @patch('torch.distributed.fsdp.FullyShardedDataParallel')
    @patch('torch.__version__', '2.5.0')
    def test_apply_fsdp_torch_legacy(self, mock_fsdp):
        """Test apply_fsdp with PyTorch < 2.6"""
        # Mock return value
        mock_fsdp_model = MagicMock()
        mock_fsdp.return_value = mock_fsdp_model
        
        # Call apply_fsdp
        result = apply_fsdp(self.model, use_offloading=False)
        
        # Check that FSDP was called
        mock_fsdp.assert_called_once()
        
        # Check result
        self.assertEqual(result, mock_fsdp_model)
    
    def test_apply_fsdp_with_different_models(self):
        """Test apply_fsdp with different types of models"""
        # Test with a sequential model
        sequential_model = nn.Sequential(
            nn.Linear(100, 200),
            nn.ReLU(),
            nn.Linear(200, 100)
        )
        
        # Test that apply_fsdp can handle sequential models
        with patch('torch.distributed.fsdp.FullyShardedDataParallel', return_value=sequential_model), \
             patch('torch.__version__', '2.5.0'):
            result = apply_fsdp(sequential_model)
            self.assertIsInstance(result, nn.Sequential)
        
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
        
        with patch('torch.distributed.fsdp.FullyShardedDataParallel', return_value=custom_model), \
             patch('torch.__version__', '2.5.0'):
            result = apply_fsdp(custom_model)
            self.assertIsInstance(result, CustomModel)


if __name__ == "__main__":
    unittest.main()