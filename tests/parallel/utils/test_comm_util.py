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
from typing import Dict, Any

from mindiesd.parallel.utils.comm_util import split_tensor_dict


class TestCommUtil(unittest.TestCase):
    def setUp(self):
        # Create test tensors
        self.tensor1 = torch.randn(2, 3)
        self.tensor2 = torch.randn(4, 5, 6)
        
        # Create a nested tensor dictionary
        self.tensor_dict = {
            'tensor1': self.tensor1,
            'nested': {
                'tensor2': self.tensor2,
                'value': 42,
                'string': 'test'
            },
            'list': [1, 2, 3]
        }
    
    def test_split_tensor_dict_basic(self):
        """Test basic split_tensor_dict functionality"""
        # Call split_tensor_dict
        metadata_items, tensors = split_tensor_dict(self.tensor_dict)
        
        # Check that we got the right number of metadata items and tensors
        self.assertEqual(len(metadata_items), 2)  # Only tensors should be in metadata
        self.assertEqual(len(tensors), 2)  # Should have 2 tensors
        
        # Check that tensors list contains our tensors
        self.assertIn(self.tensor1, tensors)
        self.assertIn(self.tensor2, tensors)
    
    def test_split_tensor_dict_empty(self):
        """Test split_tensor_dict with empty dictionary"""
        # Call split_tensor_dict with empty dict
        metadata_items, tensors = split_tensor_dict({})
        
        # Check that we got empty lists
        self.assertEqual(len(metadata_items), 0)
        self.assertEqual(len(tensors), 0)
    
    def test_split_tensor_dict_no_tensors(self):
        """Test split_tensor_dict with no tensors"""
        # Create a dict with no tensors
        no_tensor_dict = {
            'value': 42,
            'string': 'test',
            'list': [1, 2, 3],
            'nested': {
                'key': 'value'
            }
        }
        
        # Call split_tensor_dict
        metadata_items, tensors = split_tensor_dict(no_tensor_dict)
        
        # Check that we got metadata but no tensors
        self.assertEqual(len(metadata_items), 0)  # No tensors means no metadata
        self.assertEqual(len(tensors), 0)  # No tensors in result
    
    def test_split_tensor_dict_parent_key(self):
        """Test split_tensor_dict with parent_key parameter"""
        # Call split_tensor_dict with parent_key
        metadata_items, tensors = split_tensor_dict(self.tensor_dict, parent_key='parent')
        
        # Check that metadata items have the correct parent key
        keys = [item[0] for item in metadata_items]
        self.assertIn('parent.tensor1', keys)
        self.assertIn('parent.nested.tensor2', keys)
    
    def test_split_tensor_dict_with_non_tensor_values(self):
        """Test split_tensor_dict with mixed tensor and non-tensor values"""
        # Create a dict with mixed values
        mixed_dict = {
            'tensor': self.tensor1,
            'integer': 123,
            'float': 3.14,
            'boolean': True,
            'none': None
        }
        
        # Call split_tensor_dict
        metadata_items, tensors = split_tensor_dict(mixed_dict)
        
        # Check that only tensor is processed
        self.assertEqual(len(metadata_items), 1)
        self.assertEqual(len(tensors), 1)
        self.assertIn(self.tensor1, tensors)


if __name__ == "__main__":
    unittest.main()