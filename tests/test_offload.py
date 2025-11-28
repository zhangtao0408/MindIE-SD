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
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock

sys.path.append('../')
from mindiesd.offload import parameter_to_device_hook, parameter_to_resize_hook, enable_dit_offload

# ------------------------------
# 模拟测试依赖的 DIT 模型结构
# ------------------------------
class MockDITBlock(torch.nn.Module):
    """模拟 DIT 模型的单个 Block"""
    def __init__(self, has_slice_tensor: bool = False):
        super().__init__()
        # 常规参数（模拟 weight/bias）
        self.weight = torch.nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.randn(16, dtype=torch.float32))
        # 模拟带 "img" 关键字的参数（适配原代码注释逻辑）
        self.img_feat = torch.nn.Parameter(torch.randn(32, 32, dtype=torch.float32))
        # 模拟 buffer（如 BatchNorm 的 running_mean）
        self.register_buffer('running_mean', torch.randn(16, dtype=torch.float32))
        # 模拟切片 Tensor（storage 大小 != numel）
        self.slice_param = None
        if has_slice_tensor:
            full_tensor = torch.randn(64, dtype=torch.float32)
            self.slice_param = torch.nn.Parameter(full_tensor[::2])  # storage=64, numel=32

    def forward(self, x):
        """简单前向逻辑，确保参数能被调用"""
        return x + self.weight.sum() + self.bias.sum() + self.img_feat.sum() + self.running_mean.sum()


class MockDITModel(torch.nn.Module):
    """模拟 DIT 模型（包含多个 Block）"""
    def __init__(self, num_blocks: int = 4):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        # 前 2 个 Block 无切片 Tensor，后 2 个有（覆盖切片场景）
        for i in range(num_blocks):
            self.blocks.append(MockDITBlock(has_slice_tensor=(i >= 2)))
        
        # 绑定钩子函数为实例方法（适配原代码调用方式）
        self.parameter_to_device_hook = parameter_to_device_hook.__get__(self)
        self.parameter_to_resize_hook = parameter_to_resize_hook.__get__(self)

    def forward(self, x):
        """模型前向传播"""
        for blk in self.blocks:
            x = blk(x)
        return x


# ------------------------------
# 单元测试类
# ------------------------------
class TestDITOffload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """全局初始化：检查 NPU 可用性"""
        if not torch.npu.is_available():
            raise unittest.SkipTest("NPU 环境不可用，跳过所有测试")
        torch.npu.set_device(0)  # 设置默认 NPU 设备
        cls.device = torch.device("npu:0")
        cls.cpu_device = torch.device("cpu")

    def setUp(self):
        """每个测试用例初始化：创建模型并保存原始参数"""
        self.num_blocks = 4  # 4个 Block：前2个常驻NPU，后2个卸载
        self.model = MockDITModel(num_blocks=self.num_blocks)
        self.model.to(self.cpu_device)  # 初始先放CPU，模拟加载流程

        # 保存原始参数（用于后续一致性校验）
        self.original_params = {}
        for blk_idx, blk in enumerate(self.model.blocks):
            self.original_params[blk_idx] = {
                'weight': blk.weight.data.clone(),
                'bias': blk.bias.data.clone(),
                'img_feat': blk.img_feat.data.clone(),
                'running_mean': blk.running_mean.clone()
            }
            if blk.slice_param is not None:
                self.original_params[blk_idx]['slice_param'] = blk.slice_param.data.clone()

    def tearDown(self):
        """每个测试用例清理：释放显存"""
        torch.npu.empty_cache()

    def test_enable_dit_offload_initialization(self):
        """测试初始化：参数分布、CPU副本、Storage状态是否正确"""
        # 执行卸载初始化
        enable_dit_offload(self.model, self.model.blocks)

        # 1. 验证模型新增属性
        self.assertTrue(hasattr(self.model, 'h2d_stream'))
        self.assertTrue(hasattr(self.model, 'd2h_stream'))
        self.assertEqual(self.model.block_on_npu_nums, 2)
        self.assertEqual(len(self.model.event), self.num_blocks)

        # 2. 验证前2个 Block（常驻NPU）
        for blk_idx in range(2):
            blk = self.model.blocks[blk_idx]
            # 参数/Buffer 都在 NPU，无 CPU 副本
            for name, param in blk.named_parameters():
                self.assertEqual(param.data.device, self.device)
                self.assertFalse(hasattr(param, 'p_cpu'))
            for name, buf in blk.named_buffers():
                self.assertEqual(buf.device, self.device)
                self.assertFalse(hasattr(buf, 'p_cpu'))

        # 3. 验证后2个 Block（卸载模式）
        for blk_idx in range(2, self.num_blocks):
            blk = self.model.blocks[blk_idx]
            for name, param in blk.named_parameters():
                # 存在 CPU 固定内存副本
                self.assertTrue(hasattr(param, 'p_cpu'))
                self.assertEqual(param.p_cpu.device, self.cpu_device)
                self.assertTrue(param.p_cpu.is_pinned())  # 验证 pin_memory=True
                # NPU 侧 Storage 已清空
                self.assertEqual(param.data.untyped_storage().size(), 0)
                # 验证 CPU 副本数据与原始一致
                self._assert_tensor_equal(param.p_cpu, self.original_params[blk_idx][name], param.is_slice_tensor)

            for name, buf in blk.named_buffers():
                self.assertTrue(hasattr(buf, 'p_cpu'))
                self.assertEqual(buf.p_cpu.device, self.cpu_device)
                self.assertTrue(buf.p_cpu.is_pinned())
                self.assertEqual(buf.data.untyped_storage().size(), 0)
                self._assert_tensor_equal(buf.p_cpu, self.original_params[blk_idx][name], buf.is_slice_tensor)

    def test_forward_hook_unloads_params(self):
        """测试前向钩子：参数是否从 NPU 卸载（清空 Storage）"""
        enable_dit_offload(self.model, self.model.blocks)
        target_blk_idx = 2
        target_blk = self.model.blocks[target_blk_idx]
        target_blk.index = target_blk_idx

        # 先加载参数到 NPU
        self.model.parameter_to_device_hook(target_blk, input=None)
        self.model.h2d_stream.synchronize()

        # 手动触发前向钩子（模拟推理后卸载）
        self.model.parameter_to_resize_hook(target_blk, input=None, output=None)
        self.model.d2h_stream.synchronize()  # 等待 D2H 流完成

        # 验证 NPU 侧 Storage 已清空
        for name, param in target_blk.named_parameters():
            self.assertEqual(param.data.untyped_storage().size(), 0)
        for name, buf in target_blk.named_buffers():
            self.assertEqual(buf.data.untyped_storage().size(), 0)

    def test_full_forward_flow(self):
        """测试完整前向流程：加载→推理→卸载 全链路"""
        enable_dit_offload(self.model, self.model.blocks)
        # 给所有 Block 设 index（钩子依赖）
        for idx, blk in enumerate(self.model.blocks):
            blk.index = idx

        # 构造输入并执行前向
        x = torch.randn(32, 16).npu()
        output = self.model(x)

        # 1. 验证输出有效
        self.assertIsNotNone(output)
        self.assertEqual(output.device, self.device)

        # 2. 验证后2个 Block 已卸载
        for blk_idx in range(2, self.num_blocks):
            blk = self.model.blocks[blk_idx]
            for name, param in blk.named_parameters():
                self.assertEqual(param.data.untyped_storage().size(), 0)
            for name, buf in blk.named_buffers():
                self.assertEqual(buf.data.untyped_storage().size(), 0)

        # 3. 验证前2个 Block 仍在 NPU
        for blk_idx in range(2):
            blk = self.model.blocks[blk_idx]
            for name, param in blk.named_parameters():
                self.assertEqual(param.data.device, self.device)

    def _assert_tensor_equal(self, tensor1, tensor2, is_slice_tensor: bool):
        """辅助函数：验证两个 Tensor 数据一致（处理切片 Tensor）"""
        if is_slice_tensor:
            # 切片 Tensor 直接比较
            self.assertTrue(torch.allclose(tensor1, tensor2, atol=1e-6))
        else:
            # 非切片 Tensor 比较 Storage
            storage1 = tensor1.untyped_storage().as_tensor()
            storage2 = tensor2.untyped_storage().as_tensor()
            self.assertTrue(torch.allclose(storage1, storage2, atol=1e-6))


# ------------------------------
# 测试执行入口
# ------------------------------
if __name__ == '__main__':
    # 运行所有测试用例（添加 verbosity=2 显示详细日志）
    unittest.main(verbosity=2)