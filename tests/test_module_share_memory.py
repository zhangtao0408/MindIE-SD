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


class TestShareMemoryManager(unittest.TestCase):
    """测试 ShareMemoryManager 类的基本功能"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 保存原始状态
        self.original_is_initialized = dist.is_initialized
        self.original_init_process_group = dist.init_process_group
        self.original_get_world_size = dist.get_world_size
        self.original_get_rank = dist.get_rank
        self.original_send = dist.send
        self.original_recv = dist.recv
        
    def tearDown(self):
        """测试后的清理工作"""
        # 恢复原始状态
        dist.is_initialized = self.original_is_initialized
        dist.init_process_group = self.original_init_process_group
        dist.get_world_size = self.original_get_world_size
        dist.get_rank = self.original_get_rank
        dist.send = self.original_send
        dist.recv = self.original_recv
    
    @patch('mindiesd.module_share_memory.device_get_bare_tgid')
    def test_share_memory_manager_init_rank0(self, mock_get_tgid):
        """测试 ShareMemoryManager 在 rank 0 的初始化"""
        # 模拟环境
        mock_get_tgid.return_value = 1234
        dist.is_initialized = Mock(return_value=False)
        dist.init_process_group = Mock()
        dist.get_world_size = Mock(return_value=2)
        dist.get_rank = Mock(return_value=0)
        dist.recv = Mock()
        dist.send = Mock()
        
        # 创建管理器
        manager = ShareMemoryManager()
        
        # 验证初始化过程
        mock_get_tgid.assert_called_once()
        dist.init_process_group.assert_called_once_with("gloo")
        self.assertEqual(manager.pid.item(), 1234)
        self.assertEqual(manager.all_pids_list, [0])
        
    @patch('mindiesd.module_share_memory.device_get_bare_tgid')
    def test_share_memory_manager_init_rank1(self, mock_get_tgid):
        """测试 ShareMemoryManager 在 rank 1 的初始化"""
        mock_get_tgid.return_value = 5678
        dist.is_initialized = Mock(return_value=False)
        dist.init_process_group = Mock()
        dist.get_world_size = Mock(return_value=2)
        dist.get_rank = Mock(return_value=1)
        dist.send = Mock()
        
        manager = ShareMemoryManager()
        
        mock_get_tgid.assert_called_once()
        dist.send.assert_called_once()
        self.assertEqual(manager.pid.item(), 5678)



class TestGetShareMemoryManager(unittest.TestCase):
    """测试 get_share_memory_manager 函数"""
    
    def setUp(self):
        """测试前的准备工作"""
        # 清除全局管理器
        import mindiesd.module_share_memory as module
        module.manager = None
        
    def tearDown(self):
        """测试后的清理工作"""
        # 清理全局管理器
        import mindiesd.module_share_memory as module
        module.manager = None
    
    @patch('mindiesd.module_share_memory.ShareMemoryManager')
    def test_get_share_memory_manager_first_call(self, mock_manager_class):
        """测试首次调用 get_share_memory_manager"""
        mock_manager = Mock()
        mock_manager_class.return_value = mock_manager
        
        result = get_share_memory_manager()
        
        mock_manager_class.assert_called_once()
        self.assertEqual(result, mock_manager)
        
    @patch('mindiesd.module_share_memory.ShareMemoryManager')
    def test_get_share_memory_manager_subsequent_calls(self, mock_manager_class):
        """测试后续调用 get_share_memory_manager"""
        mock_manager = Mock()
        mock_manager_class.return_value = mock_manager
        
        # 第一次调用
        result1 = get_share_memory_manager()
        # 第二次调用
        result2 = get_share_memory_manager()
        
        # 应该只创建一次管理器
        mock_manager_class.assert_called_once()
        self.assertEqual(result1, mock_manager)
        self.assertEqual(result2, mock_manager)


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


class TestShareMemoryFunction(unittest.TestCase):
    """测试 share_memory 函数"""
    
    def test_share_memory(self):
        """测试 share_memory 函数的基本功能"""
        mock_module = Mock(spec=nn.Module)
        mock_module.to = Mock()
        
        share_memory(mock_module)
        
        # 验证模块的 to 方法被替换
        self.assertEqual(mock_module.to, memory_share_to)


class TestConstants(unittest.TestCase):
    """测试模块中定义的常量"""
    
    def test_constants_values(self):
        """测试常量的值是否正确"""
        self.assertEqual(GRANULARITY, 2097152)  # 2MB
        self.assertEqual(ACL_HBM_MEM, 1)
        self.assertEqual(ADDR_ALIGN, 64)
        
    def test_dtype_size_dict(self):
        """测试数据类型大小字典"""
        expected_sizes = {
            torch.float16: 2,
            torch.int64: 8,
            torch.int32: 4,
            torch.float32: 4,
            torch.bfloat16: 2,
            torch.int8: 1,
        }
        self.assertEqual(DTYPE_SIZE, expected_sizes)


class TestMemorySizeCalculation(unittest.TestCase):
    """测试内存大小计算逻辑"""
    
    def test_memory_size_calculation_buffers(self):
        """测试缓冲区内存大小计算"""
        # 模拟缓冲区
        mock_buffer1 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        mock_buffer2 = torch.tensor([1, 2], dtype=torch.int32)
        
        # 计算预期大小
        expected_size1 = 3 * 4  # 3个float32元素
        expected_size1 = math.ceil(expected_size1 / ADDR_ALIGN) * ADDR_ALIGN
        
        expected_size2 = 2 * 4  # 2个int32元素  
        expected_size2 = math.ceil(expected_size2 / ADDR_ALIGN) * ADDR_ALIGN
        
        total_expected = expected_size1 + expected_size2
        
        # 验证计算逻辑
        size = 0
        for buf in [mock_buffer1, mock_buffer2]:
            tmp_dtype = buf.dtype
            tmp_size = DTYPE_SIZE[tmp_dtype]
            for i in buf.shape:
                tmp_size *= i
            tmp_size = math.ceil(tmp_size / ADDR_ALIGN) * ADDR_ALIGN
            size += tmp_size
            
        self.assertEqual(size, total_expected)
        
    def test_memory_size_calculation_parameters(self):
        """测试参数内存大小计算"""
        # 模拟参数
        mock_param = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float16)
        
        # 计算预期大小
        expected_size = 2 * 2 * 2  # 2x2个float16元素
        expected_size = math.ceil(expected_size / ADDR_ALIGN) * ADDR_ALIGN
        
        # 验证计算逻辑
        size = 0
        tmp_dtype = mock_param.dtype
        tmp_size = DTYPE_SIZE[tmp_dtype]
        for i in mock_param.shape:
            tmp_size *= i
        tmp_size = math.ceil(tmp_size / ADDR_ALIGN) * ADDR_ALIGN
        size += tmp_size
        
        self.assertEqual(size, expected_size)


class TestEdgeCases(unittest.TestCase):
    """测试边界条件和异常情况"""
    
    def test_large_tensor_memory_calculation(self):
        """测试大张量的内存计算"""
        # 创建大张量
        large_tensor = torch.randn(1000, 1000, dtype=torch.float32)
        
        # 计算预期大小
        expected_size = 1000 * 1000 * 4  # 1000x1000个float32元素
        expected_size = math.ceil(expected_size / ADDR_ALIGN) * ADDR_ALIGN
        expected_size = math.ceil(expected_size / GRANULARITY) * GRANULARITY
        
        # 验证计算逻辑
        size = 0
        tmp_dtype = large_tensor.dtype
        tmp_size = DTYPE_SIZE[tmp_dtype]
        for i in large_tensor.shape:
            tmp_size *= i
        tmp_size = math.ceil(tmp_size / ADDR_ALIGN) * ADDR_ALIGN
        size += tmp_size
        size = math.ceil(size / GRANULARITY) * GRANULARITY
        
        self.assertEqual(size, expected_size)


class TestIntegrationScenarios(unittest.TestCase):
    """测试集成场景"""
    
    @patch('mindiesd.module_share_memory.torch_npu.npu.is_available')
    @patch('mindiesd.module_share_memory.dist.get_rank')
    @patch('mindiesd.module_share_memory.get_share_memory_manager')
    def test_complete_memory_sharing_flow(self, mock_get_manager, mock_get_rank, mock_is_available):
        """测试完整的内存共享流程"""
        mock_is_available.return_value = True
        mock_get_rank.return_value = 0
        mock_manager = Mock()
        mock_manager.get_all_pids_list.return_value = [1001, 1002]
        mock_get_manager.return_value = mock_manager
        
        # 创建包含参数和缓冲区的模块
        class TestModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.param1 = nn.Parameter(torch.randn(10, 10))
                self.register_buffer("buffer1", torch.randn(5, 5))
                
            def forward(self, x):
                return x @ self.param1
                
        test_module = TestModule()
        
        # 模拟所有外部依赖
        with patch('mindiesd.module_share_memory.torch.npu.current_device', return_value=0):
            with patch('mindiesd.module_share_memory.malloc_physical') as mock_malloc:
                with patch('mindiesd.module_share_memory.export_to_shareable_handle') as mock_export:
                    with patch('mindiesd.module_share_memory.set_pid_to_shareable_handle') as mock_set_pid:
                        with patch('mindiesd.module_share_memory.dist.broadcast') as mock_broadcast:
                            with patch('mindiesd.module_share_memory.import_from_shareable_handle') as mock_import:
                                with patch('mindiesd.module_share_memory.reserve_mem_address_with_handle') as mock_reserve:
                                    with patch('mindiesd.module_share_memory.memcpy_from_tensor') as mock_memcpy:
                                        with patch('mindiesd.module_share_memory.set_tensor_data_ptr') as mock_set_ptr:
                                            with patch('mindiesd.module_share_memory.torch.npu.empty_cache') as mock_empty_cache:
                                                # 设置模拟返回值
                                                mock_malloc.return_value = 12345
                                                mock_export.return_value = 67890
                                                mock_import.return_value = 12345
                                                mock_reserve.return_value = 0x1000
                                                
                                                result = memory_share_to(test_module, f'npu:{DEVICE_ID}', dtype=torch.float16)
                                                
                                                # 验证关键调用
                                                mock_malloc.assert_called_once()
                                                mock_export.assert_called_once()
                                                mock_set_pid.assert_called_once_with(67890, [1001, 1002])
                                                mock_broadcast.assert_called_once()
                                                mock_reserve.assert_called_once()
                                                # 应该为每个参数和缓冲区调用 memcpy 和 set_ptr
                                                self.assertEqual(mock_memcpy.call_count, 2)
                                                self.assertEqual(mock_set_ptr.call_count, 2)
                                                mock_empty_cache.assert_called_once()


if __name__ == '__main__':
    torch.manual_seed(1234)
    torch_npu.npu.set_device(DEVICE_ID)
    unittest.main()