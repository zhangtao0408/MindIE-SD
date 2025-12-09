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

from mindiesd.parallel.utils.double_stream import get_double_stream


class TestDoubleStreamUtils(unittest.TestCase):
    def setUp(self):
        # Mock device properties
        self.mock_device = torch.device('npu:0')
    
    @patch('torch.npu.is_available')
    def test_get_double_stream_npu_available(self, mock_npu_available):
        """Test get_double_stream when NPU is available"""
        # Mock NPU availability
        mock_npu_available.return_value = True
        
        # Mock stream creation
        mock_stream = MagicMock()
        mock_event = MagicMock()
        
        with patch('torch.npu.current_stream', return_value=mock_stream), \
             patch('torch.npu.Stream', return_value=mock_stream), \
             patch('torch.npu.Event', return_value=mock_event):
            
            # Call get_double_stream
            double_stream, new_stream, current_event, new_event = get_double_stream()
            
            # Check results
            self.assertTrue(double_stream)  # Should be True when NPU is available
            self.assertEqual(new_stream, mock_stream)
            self.assertEqual(current_event, mock_event)
            self.assertEqual(new_event, mock_event)
    
    @patch('torch.npu.is_available')
    def test_get_double_stream_npu_not_available(self, mock_npu_available):
        """Test get_double_stream when NPU is not available"""
        # Mock NPU not available
        mock_npu_available.return_value = False
        
        # Call get_double_stream
        double_stream, new_stream, current_event, new_event = get_double_stream()
        
        # Check results
        self.assertFalse(double_stream)  # Should be False when NPU is not available
        self.assertIsNone(new_stream)    # Should be None when NPU is not available
        self.assertIsNone(current_event) # Should be None when NPU is not available
        self.assertIsNone(new_event)     # Should be None when NPU is not available
    
    def test_get_double_stream_multiple_calls(self):
        """Test multiple calls to get_double_stream"""
        # Call get_double_stream multiple times
        results = [get_double_stream() for _ in range(3)]
        
        # Check that all results have the same structure
        for result in results:
            self.assertEqual(len(result), 4)
            double_stream, new_stream, current_event, new_event = result
            self.assertIsInstance(double_stream, bool)
            if double_stream:
                self.assertIsNotNone(new_stream)
                self.assertIsNotNone(current_event)
                self.assertIsNotNone(new_event)
            else:
                self.assertIsNone(new_stream)
                self.assertIsNone(current_event)
                self.assertIsNone(new_event)


if __name__ == "__