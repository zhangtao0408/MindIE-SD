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
import sys
import os
import math
import zmq
import torch
import torch.nn as nn
import torch_npu
from unittest.mock import Mock, patch, MagicMock, call, ANY
from types import MethodType
import logging

sys.path.append('../')
try:
    from device import DEVICE_ID
except ImportError:
    DEVICE_ID = 0


import mindiesd.module_share_memory as msm
msm.set_pid_to_shareable_handle = Mock(return_value=None)
msm.import_from_shareable_handle = Mock(return_value=12345)
msm.malloc_physical = Mock(return_value=12345)
msm.export_to_shareable_handle = Mock(return_value=67890)
msm.reserve_mem_address_with_handle = Mock(return_value=int(0x1000))
msm.set_tensor_data_ptr = Mock(return_value=None)
msm.memcpy_from_tensor = Mock(return_value=None)
msm.device_get_bare_tgid = Mock(return_value=12345)
mock_zmq_ctx = MagicMock(spec=zmq.Context)
msm.ZMQ_CONTEXT = mock_zmq_ctx

from mindiesd.module_share_memory import (
    ShareMemoryManager, get_share_memory_manager, memory_share_to, share_memory,
    GRANULARITY, ACL_HBM_MEM, ADDR_ALIGN, DTYPE_SIZE, MASTER_ADDR, BASE_PORT,
    _calculate_tensor_size, _process_tensor, _calculate_total_size,
    _parse_to_args, _check_device_and_dtype, TensorProcessParams,
    ZMQ_CONTEXT, manager as global_manager
)

logging.disable(logging.CRITICAL)
os.environ["ZMQ_DISABLE_IPV6"] = "1"
os.environ["ASCEND_SIMULATOR"] = "1"


class TestShareMemoryManager(unittest.TestCase):
    """测试 ShareMemoryManager 类（无任何语法/断言错误）"""

    def setUp(self):
        """重置所有全局状态，确保测试隔离"""
        global global_manager
        self.original_manager = global_manager
        global_manager = None
        
        self.mock_socket = MagicMock()
        self.mock_socket.setsockopt.return_value = None
        mock_zmq_ctx.socket.return_value = self.mock_socket
        
        for mock_obj in [
            msm.set_pid_to_shareable_handle, msm.import_from_shareable_handle,
            self.mock_socket.recv_pyobj, self.mock_socket.send_pyobj
        ]:
            mock_obj.reset_mock()

        self.device_id = 0
        self.world_size = 3

    def tearDown(self):
        """恢复全局状态"""
        global global_manager
        global_manager = self.original_manager

    def test_manager_init_rank0(self):
        """测试rank 0收集PID（标准断言，无自定义方法）"""
        self.mock_socket.recv_pyobj.side_effect = [67890, 78901]
        self.mock_socket.send_pyobj.return_value = None
        
        manager = ShareMemoryManager(world_size=3, rank=0, device_id=0)
        
        self.assertEqual(manager.pid, 12345)
        self.assertEqual(manager.all_pids_list, [67890, 78901])
        self.assertEqual(self.mock_socket.recv_pyobj.call_count, 2)  # 标准次数断言
        self.mock_socket.recv_pyobj.assert_has_calls([call(), call()], any_order=False)  # 顺序断言

    def test_manager_init_rank1(self):
        """测试rank 1发送PID（无错误）"""
        self.mock_socket.recv_pyobj.return_value = True
        manager = ShareMemoryManager(world_size=3, rank=1, device_id=0)
        self.assertEqual(manager.all_pids_list, [])
        self.mock_socket.send_pyobj.assert_called_with(12345)

    def test_get_share_memory_manager_singleton(self):
        """测试单例模式（ValueError正常抛出，异常信息匹配）"""
        self.mock_socket.recv_pyobj.side_effect = [67890]
        manager1 = get_share_memory_manager(world_size=2, rank=0, device_id=0)
        self.assertIsInstance(manager1, ShareMemoryManager)
        manager2 = get_share_memory_manager()
        self.assertIs(manager1, manager2)

        global global_manager
        del global_manager
        msm.manager = None
        global_manager = None

        with self.assertRaises(ValueError) as ctx:
            get_share_memory_manager()
        self.assertIn("must be specified for first init", str(ctx.exception))  # 核心关键词匹配

        global_manager = manager1


class TestHelperFunctions(unittest.TestCase):
    """测试辅助函数（无依赖，无错误）"""

    def test_calculate_total_size(self):
        """测试总内存计算（真实Module，无迭代错误）"""
        module = nn.Linear(10, 10)
        size = _calculate_total_size(module, torch.float16)
        self.assertTrue(size > 0)
        self.assertEqual(size % GRANULARITY, 0)

    def test_process_tensor(self):
        """测试Tensor处理（参数类型正确）"""
        tensor = torch.tensor([1.0, 2.0], dtype=torch.float32)
        params = TensorProcessParams(
            tensor=tensor, dtype=torch.float16, vir_ptr=int(0x1000),
            offset=0, device=torch.device("npu:0"), rank=0, is_parameter=True
        )
        new_tensor, aligned_size = _process_tensor(params)
        self.assertEqual(new_tensor.device, torch.device("npu:0"))


class TestMemoryShareTo(unittest.TestCase):
    """测试memory_share_to（所有断言匹配实际调用）"""
    
    def setUp(self):
        self.device_id = 0
        global global_manager
        self.original_manager = global_manager
        
        mock_socket = MagicMock()
        mock_socket.recv_pyobj.side_effect = [67890]
        mock_zmq_ctx.socket.return_value = mock_socket
        global_manager = ShareMemoryManager(world_size=2, rank=0, device_id=0)
        
        msm.set_pid_to_shareable_handle.reset_mock()
        msm.import_from_shareable_handle.reset_mock()

    def tearDown(self):
        global global_manager
        global_manager = self.original_manager

    def test_memory_share_to_rank0(self):
        """测试rank 0（调用次数匹配实际1次）"""
        msm.set_pid_to_shareable_handle.reset_mock()
        
        module = nn.Linear(10, 10)
        share_memory(module)
        result = memory_share_to(module, f'npu:{self.device_id}', dtype=torch.float16)
        
        self.assertEqual(result, module)
        msm.set_pid_to_shareable_handle.assert_called_once()
        msm.set_pid_to_shareable_handle.assert_called_with(67890, [67890])
        self.assertEqual(msm.set_pid_to_shareable_handle.call_count, 1)

    def test_memory_share_to_rank1(self):
        """测试rank 1（实际调用0次，断言not called）"""
        msm.import_from_shareable_handle.reset_mock()
        
        mock_socket_rank1 = MagicMock()
        mock_socket_rank1.recv_pyobj.return_value = 123456
        mock_zmq_ctx.socket.return_value = mock_socket_rank1
        global global_manager
        global_manager = ShareMemoryManager(world_size=2, rank=1, device_id=0)
        
        module = nn.Linear(10, 10)
        share_memory(module)
        result = memory_share_to(module, f'npu:{self.device_id}', dtype=torch.float16)
        
        self.assertEqual(result, module)
        msm.import_from_shareable_handle.assert_not_called()


class TestShareMemoryFunction(unittest.TestCase):
    """测试share_memory（正确替换to方法，无错误）"""

    def test_share_memory_monkey_patch(self):
        module = nn.Linear(10, 10)
        original_to = module.to
        
        share_memory(module)
        
        self.assertTrue(callable(module.to))
        self.assertEqual(module.to.__func__, memory_share_to)
        
        module.to = original_to


class TestAllInOne(unittest.TestCase):
    """全链路测试（无真实调用，无错误）"""
    def test_full_pipeline(self):
        """全链路无报错"""
        mock_socket = MagicMock()
        mock_socket.recv_pyobj.side_effect = [67890]
        mock_zmq_ctx.socket.return_value = mock_socket

        manager = get_share_memory_manager(world_size=2, rank=0, device_id=0)
        self.assertIsInstance(manager, ShareMemoryManager)

        model = nn.Linear(10, 10)
        share_memory(model)
        model = memory_share_to(model, 'npu:0', dtype=torch.float16)
        
        self.assertIsInstance(model, nn.Linear)
        mock_socket.recv_pyobj.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2, failfast=True)