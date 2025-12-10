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
import os

from mindiesd.parallel.initialize.initialize import initialize


class TestInitialize(unittest.TestCase):
    def setUp(self):
        # Create mock objects for testing
        self.mock_parallel_config = MagicMock()
    
    @patch('mindiesd.parallel.initialize.initialize._is_launched_with_torchrun')
    @patch('mindiesd.parallel.initialize.initialize._initialize')
    def test_initialize_with_torchrun(self, mock__initialize, mock__is_launched_with_torchrun):
        """Test initialize function when launched with torchrun"""
        # Mock is launched with torchrun
        mock__is_launched_with_torchrun.return_value = True
        
        # Call initialize
        initialize(parallel_config=self.mock_parallel_config)
        
        # Check that _initialize was called
        mock__initialize.assert_called_once()
    
    @patch('mindiesd.parallel.initialize.initialize._is_launched_with_torchrun')
    @patch('mindiesd.parallel.initialize.initialize.get_process_group_manager')
    @patch('mindiesd.parallel.initialize.initialize._initialize')
    def test_initialize_with_launch(self, mock__initialize, mock_get_process_group_manager, mock__is_launched_with_torchrun):
        """Test initialize function when launched with launch"""
        # Mock is not launched with torchrun
        mock__is_launched_with_torchrun.return_value = False
        
        # Mock process group manager
        mock_pgm = MagicMock()
        mock_get_process_group_manager.return_value = mock_pgm
        mock_accelerator = MagicMock()
        mock_pgm.get_process_group.return_value = mock_accelerator
        
        # Call initialize
        initialize(parallel_config=self.mock_parallel_config)
        
        # Check that _initialize was called
        mock__initialize.assert_called_once()
        # Check that pgm.process_group was called
        mock_pgm.process_group.assert_called_once()
    
    @patch('mindiesd.parallel.initialize.initialize._is_launched_with_torchrun')
    @patch('mindiesd.parallel.initialize.initialize._initialize')
    def test_initialize_with_different_configs(self, mock__initialize, mock__is_launched_with_torchrun):
        """Test initialize with different parallel configs"""
        # Mock is launched with torchrun
        mock__is_launched_with_torchrun.return_value = True
        
        # Create different mock configs
        configs = [
            MagicMock(),
            MagicMock(tensor_parallel_size=2),
            MagicMock(pipeline_parallel_size=2),
            MagicMock(data_parallel_size=4)
        ]
        
        for config in configs:
            with self.subTest(config=config):
                # Call initialize with current config
                initialize(parallel_config=config)
                
                # Check that _initialize was called with the right config
                mock__initialize.assert_called()
        
        # Check that _initialize was called for each config
        self.assertEqual(mock__initialize.call_count, len(configs))


if __name__ == "__main__":
    unittest.main()