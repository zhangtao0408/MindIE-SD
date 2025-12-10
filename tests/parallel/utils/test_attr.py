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
from mindiesd.parallel.utils.attr import (
    get_obj_list_element,
    set_obj_list_element,
    has_nested_attr,
    set_nested_attr,
    get_nested_attr
)


class TestAttrUtils(unittest.TestCase):
    def setUp(self):
        # Create a test class with various attributes for testing
        class TestClass:
            def __init__(self):
                self.simple_attr = 123
                self.nested = NestedClass()
                self.layers = [LayerClass(1), LayerClass(2), LayerClass(3)]
        
        class NestedClass:
            def __init__(self):
                self.nested_attr = "nested_value"
                self.double_nested = DoubleNestedClass()
        
        class DoubleNestedClass:
            def __init__(self):
                self.double_nested_attr = 456
        
        class LayerClass:
            def __init__(self, value):
                self.value = value
        
        self.test_obj = TestClass()
    
    def test_get_obj_list_element_simple(self):
        """Test get_obj_list_element with simple attribute"""
        # Test with simple attribute
        result = get_obj_list_element(self.test_obj, "simple_attr")
        self.assertEqual(result, 123)
    
    def test_get_obj_list_element_list(self):
        """Test get_obj_list_element with list index"""
        # Test with list index
        result = get_obj_list_element(self.test_obj, "layers[0]")
        self.assertIsInstance(result, type(self.test_obj.layers[0]))
        self.assertEqual(result.value, 1)
        
        # Test with different index
        result = get_obj_list_element(self.test_obj, "layers[1]")
        self.assertEqual(result.value, 2)
    
    def test_set_obj_list_element_simple(self):
        """Test set_obj_list_element with simple attribute"""
        # Test setting simple attribute
        new_value = 456
        set_obj_list_element(self.test_obj, "simple_attr", new_value)
        self.assertEqual(self.test_obj.simple_attr, new_value)
    
    def test_set_obj_list_element_list(self):
        """Test set_obj_list_element with list index"""
        # Create a new layer
        new_layer = type(self.test_obj.layers[0])(999)
        
        # Set it to layers[1]
        set_obj_list_element(self.test_obj, "layers[1]", new_layer)
        
        # Check that it was set correctly
        self.assertEqual(self.test_obj.layers[1].value, 999)
    
    def test_hasattr_simple(self):
        """Test has_nested_attr with simple attribute"""
        # Test existing attribute
        self.assertTrue(has_nested_attr(self.test_obj, "simple_attr"))
        
        # Test non-existing attribute
        self.assertFalse(has_nested_attr(self.test_obj, "non_existent_attr"))
    
    def test_hasattr_nested(self):
        """Test has_nested_attr with nested attribute"""
        # Test nested attribute
        self.assertTrue(has_nested_attr(self.test_obj, "nested.nested_attr"))
        
        # Test double nested attribute
        self.assertTrue(has_nested_attr(self.test_obj, "nested.double_nested.double_nested_attr"))
        
        # Test non-existing nested attribute
        self.assertFalse(has_nested_attr(self.test_obj, "nested.non_existent_attr"))
    
    def test_hasattr_list(self):
        """Test has_nested_attr with list index"""
        # Test with list index
        self.assertTrue(has_nested_attr(self.test_obj, "layers[0]"))
        
        # Test with non-existing index
        self.assertFalse(has_nested_attr(self.test_obj, "layers[10]"))
    
    def test_getattr_simple(self):
        """Test get_nested_attr with simple attribute"""
        # Test getting simple attribute
        result = get_nested_attr(self.test_obj, "simple_attr")
        self.assertEqual(result, 123)
    
    def test_getattr_nested(self):
        """Test get_nested_attr with nested attribute"""
        # Test getting nested attribute
        result = get_nested_attr(self.test_obj, "nested.nested_attr")
        self.assertEqual(result, "nested_value")
        
        # Test getting double nested attribute
        result = get_nested_attr(self.test_obj, "nested.double_nested.double_nested_attr")
        self.assertEqual(result, 456)
    
    def test_getattr_with_ignore(self):
        """Test get_nested_attr with ignore parameter"""
        # Test getting non-existing attribute with ignore=True
        result = get_nested_attr(self.test_obj, "non_existent_attr", ignore=True)
        self.assertIsNone(result)
        
        # Test getting non-existing attribute with ignore=False (default), should raise AttributeError
        with self.assertRaises(AttributeError):
            result = get_nested_attr(self.test_obj, "non_existent_attr")
    
    def test_setattr_simple(self):
        """Test set_nested_attr with simple attribute"""
        # Test setting simple attribute
        new_value = "new_value"
        set_nested_attr(self.test_obj, "simple_attr", new_value)
        self.assertEqual(self.test_obj.simple_attr, new_value)
    
    def test_setattr_nested(self):
        """Test set_nested_attr with nested attribute"""
        # Test setting nested attribute
        new_value = "new_nested_value"
        set_nested_attr(self.test_obj, "nested.nested_attr", new_value)
        self.assertEqual(self.test_obj.nested.nested_attr, new_value)
    
    def test_setattr_list(self):
        """Test set_nested_attr with list index"""
        # Test setting attribute with list index
        new_value = 500
        new_layer = type(self.test_obj.layers[0])(new_value)
        set_nested_attr(self.test_obj, "layers[2]", new_layer)
        self.assertEqual(self.test_obj.layers[2].value, new_value)
    
    def test_setattr_with_ignore(self):
        """Test set_nested_attr with ignore parameter"""
        # Test setting non-existing attribute with ignore=True (should not raise error)
        set_nested_attr(self.test_obj, "non_existent_attr", "test_value", ignore=True)
        
        # Test setting non-existing attribute with ignore=False (default), should raise AttributeError
        with self.assertRaises(AttributeError):
            set_nested_attr(self.test_obj, "non_existent_attr", "test_value")
    
    def test_getattr_list(self):
        """Test get_nested_attr with list index"""
        # Test getting attribute with list index
        result = get_nested_attr(self.test_obj, "layers[0].value")
        self.assertEqual(result, 1)
        
        # Test getting with different index
        result = get_nested_attr(self.test_obj, "layers[1].value")
        self.assertEqual(result, 2)


if __name__ == "__main__":
    unittest.main()
