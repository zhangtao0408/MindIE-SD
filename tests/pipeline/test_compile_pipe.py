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
from unittest.mock import patch, MagicMock
from mindiesd.utils import is_npu_available
from mindiesd import compile_pipe

NPU = 'npu'


class TestCompilePipe(unittest.TestCase):

    @patch('mindiesd.utils.is_npu_available', return_value=True)
    def test_compile_pipe_with_npu_available(self, mock_is_npu_available):
        pipe = MagicMock()
        pipe.text_encoder = MagicMock()
        pipe.transformer = MagicMock()
        pipe.vae = MagicMock()

        result = compile_pipe(pipe)

        pipe.text_encoder.to.assert_called_once_with(NPU)
        pipe.transformer.to.assert_called_once_with(NPU)
        pipe.vae.to.assert_called_once_with(NPU)

        self.assertEqual(result, pipe)

    @patch('mindiesd.utils.is_npu_available', return_value=True)
    def test_compile_pipe_npu_not_available(self, mock_is_npu_available):
        # Mocking the pipe object
        pipe = MagicMock()

        # Call the function and expect a RuntimeError
        compile_pipe(pipe)

        # Assertions
        pipe.text_encoder.to.assert_not_called()
        pipe.transformer.to.assert_not_called()
        pipe.vae.to.assert_not_called()

if __name__ == '__main__':
    unittest.main()