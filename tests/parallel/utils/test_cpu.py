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

from mindiesd.parallel.utils.cpu import get_cpu_count, is_cpu_available


class TestCPUUtils(unittest.TestCase):
    def setUp(self):
        pass
    
    @patch('os.cpu_count')
    def test_get_cpu_count(self, mock_os_cpu_count):
        """Test get_cpu_count function"""
        # Mock return values
        test_cases = [
            (None, 1),  # Default to 1 if os.cpu_count() returns None
            (4, 4),     # Return actual count
            (8, 8),     # Return actual count
        ]
        
        for mock_count, expected in test_cases:
            with self.subTest(mock_count=mock_count, expected=expected):
                # Set mock return value
                mock_os_cpu_count.return_value = mock_count
                
                # Call function
                result = get_cpu_count()
                
                # Check result
                self.assertEqual(result, expected)
    
    @patch('torch.cuda.is_available')
    def test_is_cpu_available(self, mock_cuda_available):
        """Test is_cpu_available function"""
        # Test when CUDA is not available
        mock_cuda_available.return_value = False
        self.assertTrue(is_cpu_available())
        
        # Test when CUDA is available
        mock_cuda_available.return_value = True
        self.assertTrue(is_cpu_available())
    
    def test_is_cpu_available_always_true(self):
        """Test that is_cpu_available always returns True"""
        # CPU should always be available
        self.assertTrue(is_cpu_available())


if __name__ == "__main__":
    unittest.main()