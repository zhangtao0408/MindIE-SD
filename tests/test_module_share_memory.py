#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
import sys
import os
import math
import torch
import torch.nn as nn
import torch.distributed as dist
import torch_npu
from unittest.mock import Mock, patch, MagicMock

sys.path.append('../')
from device import DEVICE_ID
from mindiesd.module_share_memory import (
    ShareMemoryManager, get_share_memory_manager, memory_share_to, share_memory,
    GRANULARITY, ACL_HBM_MEM, ADDR_ALIGN, DTYPE_SIZE
)


class TestMemoryShareTo(unittest.TestCase):
    """测试 memory_share_to 函数"""
    
    def setUp(self):
        """测试前的准备工作"""
        self.mock_module = Mock(spec=nn.Module)
        self.mock_module.parameters = Mock(return_value=iter([torch.tensor([1.0])]))
        
    @patch('mindiesd.module_share_memory.torch_npu.npu.is_available')
    @patch('mindiesd.module_share_memory.dist.get_rank')
    @patch('mindiesd.module_share_memory.get_share_memory_manager')
    def test_memory_share_to_invalid_dtype(self, mock_get_manager, mock_get_rank, mock_is_available):
        """测试无效数据类型的处理"""
        mock_is_available.return_value = True
        mock_get_rank.return_value = 0
        mock_manager = Mock()
        mock_manager.get_all_pids_list.return_value = []
        mock_get_manager.return_value = mock_manager
        
        # 创建带有 int32 参数的模块
        mock_module = Mock(spec=nn.Module)
        mock_param = torch.tensor([1], dtype=torch.int32)
        mock_module.parameters = Mock(return_value=iter([mock_param]))
        mock_module.named_parameters = Mock(return_value=[('param1', mock_param)])
        mock_module.named_buffers = Mock(return_value=[])
        mock_module.cast_weight = Mock()
        
        # 测试无效数据类型
        with self.assertRaises(TypeError):
            memory_share_to(mock_module, dtype=torch.int32)
            
    @patch('mindiesd.module_share_memory.torch_npu.npu.is_available')
    @patch('mindiesd.module_share_memory.dist.get_rank')
    @patch('mindiesd.module_share_memory.get_share_memory_manager')
    def test_memory_share_to_npu_device(self, mock_get_manager, mock_get_rank, mock_is_available):
        """测试 NPU 设备的转换"""
        mock_is_available.return_value = True
        mock_get_rank.return_value = 0
        mock_manager = Mock()
        mock_manager.get_all_pids_list.return_value = []
        mock_get_manager.return_value = mock_manager
        
        # 创建带有 CPU 参数的模块
        mock_module = Mock(spec=nn.Module)
        mock_param = torch.tensor([1.0], dtype=torch.float32)
        mock_module.parameters = Mock(return_value=iter([mock_param]))
        mock_module.named_parameters = Mock(return_value=[('param1', mock_param)])
        mock_module.named_buffers = Mock(return_value=[])
        mock_module.cast_weight = Mock()
        
        # 测试 NPU 设备转换
        with patch('mindiesd.module_share_memory.torch.npu.current_device', return_value=0):
            with patch('mindiesd.module_share_memory.malloc_physical') as mock_malloc:
                with patch('mindiesd.module_share_memory.export_to_shareable_handle') as mock_export:
                    with patch('mindiesd.module_share_memory.set_pid_to_shareable_handle') as mock_set_pid:
                        with patch('mindiesd.module_share_memory.dist.broadcast') as mock_broadcast:
                            with patch('mindiesd.module_share_memory.reserve_mem_address_with_handle') as mock_reserve:
                                with patch('mindiesd.module_share_memory.memcpy_from_tensor') as mock_memcpy:
                                    with patch('mindiesd.module_share_memory.set_tensor_data_ptr') as mock_set_ptr:
                                        with patch('mindiesd.module_share_memory.torch.npu.empty_cache') as mock_empty_cache:
                                            # 设置模拟返回值
                                            mock_malloc.return_value = 12345
                                            mock_export.return_value = 67890
                                            mock_reserve.return_value = 0x1000
                                            
                                            result = memory_share_to(mock_module, f'npu:{0}', dtype=torch.float16)
                                            
                                            # 验证调用
                                            mock_malloc.assert_called_once()
                                            mock_export.assert_called_once()
                                            mock_set_pid.assert_called_once()
                                            mock_broadcast.assert_called_once()
                                            mock_reserve.assert_called_once()
                                            mock_memcpy.assert_called_once()
                                            mock_set_ptr.assert_called_once()
                                            mock_empty_cache.assert_called_once()
if __name__ == '__main__':
    torch.manual_seed(1234)
    torch_npu.npu.set_device(DEVICE_ID)
    unittest.main()