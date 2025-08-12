#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License

import unittest
import sys

sys.path.append('../')
from tests.utils.utils.norm import PatchGroupNorm3d


class TestAttentionLayer(unittest.TestCase):
    def test_patch_group_norm3d(self):
        """
        测试init_register_parameter函数的功能
        """

        test_norm = PatchGroupNorm3d(num_groups=16, num_channels=256, affine=False)
        self.assertIsNone(test_norm.weight)
        self.assertIsNone(test_norm.bias)


if __name__ == '__main__':
    unittest.main()