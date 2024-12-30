#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest
from unittest.mock import MagicMock

from mindiesd.utils import QuantModeWrapper, get_init_params


class TestQuantModeWrapper(unittest.TestCase):

    def setUp(self):
        # Create mock objects for testing
        self.obj1 = MagicMock()
        self.obj2 = MagicMock()
        self.obj3 = MagicMock()

        # Set return values for mock objects
        self.obj1.test_method.return_value = True
        self.obj2.test_method.return_value = False
        self.obj3.test_method.return_value = True

        # Initialize QuantModeWrapper with mock objects
        self.wrapper = QuantModeWrapper([self.obj1, self.obj2, self.obj3])

    def test_method_wrapper(self):
        # Test that the method_wrapper calls the method on all objects and returns the correct result
        result = self.wrapper.test_method()
        self.assertTrue(result)
        self.obj1.test_method.assert_called_once()
        self.obj2.test_method.assert_called_once()
        self.obj3.test_method.assert_called_once()

    def test_repr(self):
        # Test that the __repr__ method returns the correct string representation
        expected_repr = f"QuantModeWrapper([{self.obj1!r}, {self.obj2!r}, {self.obj3!r}])"
        self.assertEqual(repr(self.wrapper), expected_repr)

    def test_str(self):
        # Test that the __str__ method returns the correct string representation
        expected_str = f"[{str(self.obj1)}, {str(self.obj2)}, {str(self.obj3)}]"
        self.assertEqual(str(self.wrapper), expected_str)

    def test_getitem(self):
        # Test that the __getitem__ method returns the correct object
        self.assertEqual(self.wrapper[0], self.obj1)
        self.assertEqual(self.wrapper[1], self.obj2)
        self.assertEqual(self.wrapper[2], self.obj3)

        # Test that accessing an index out of range raises an IndexError
        with self.assertRaises(IndexError):
            _ = self.wrapper[3]


class TestGetInitParams(unittest.TestCase):

    def test_get_init_params(self):
        # Create a sample class with an __init__ method
        class SampleClass:
            def __init__(self, a, b, c=1):
                self.a = a
                self.b = b
                self.c = c

        # Create an instance of the sample class
        obj = SampleClass(1, 2, 3)

        # Test that get_init_params returns the correct parameters
        expected_params = {'a': 1, 'b': 2, 'c': 3}
        self.assertEqual(get_init_params(obj), expected_params)

        # Test that get_init_params with a class argument returns the correct parameters
        expected_params_with_class = {'a': 1, 'b': 2, 'c': 3}
        self.assertEqual(get_init_params(obj, SampleClass), expected_params_with_class)

if __name__ == '__main__':
    unittest.main()
