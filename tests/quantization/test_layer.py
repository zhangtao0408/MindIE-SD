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
from unittest import mock
from unittest.mock import patch
import torch
import torch_npu

from mindiesd.quantization.layer import W8A8QuantLinear, WeightQuantLinear, W8A8TimeStepQuantLinear
from mindiesd.quantization.layer import W4A8MXFP4QuantLinear, W4A4MXFP4QuantLinear, W8A8FPDynQuantLinear, \
    FPWeightQuantLinear
from mindiesd.quantization.layer import QuantFA
from mindiesd.quantization.mode import QuantAlgorithm
from mindiesd.quantization.utils import get_quant_weight, TimestepManager


class MockSafeTensorHandler:
    def __init__(self, data):
        self.data = data

    def get_tensor(self, key):
        return self.data.get(key, None)

    def keys(self):
        return self.data.keys()


def create_mock_handler(mock_data):
    return MockSafeTensorHandler(mock_data)


def mock_npu_quant_matmul(*args, **kwargs):
    x1 = args[0] if len(args) >= 1 else None
    x2 = args[1] if len(args) >= 2 else None
    output_dtype = kwargs.get('output_dtype', torch.float16)

    batch_dims = x1.shape[:-1]
    out_features = x2.shape[-1] if x2 is not None else 0
    output_shape = batch_dims + (out_features,)

    output = torch.randn(*output_shape, dtype=output_dtype).to(x1.device)

    bias = kwargs.get('bias')
    if bias is not None:
        output += bias.to(output.dtype).to(output.device)
    return output


class TestQuantLinearFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        dtype_mocks = {
            'float4_e2m1': torch.int8,
            'float8_e4m3fn': torch.float16,
            'float8_e8m0': torch.float16,
            'float8_e5m2': torch.float16,  # 新增
            'hifloat8': torch.float16  # 新增
        }
        for dtype_name, dtype_val in dtype_mocks.items():
            if not hasattr(torch_npu, dtype_name):
                setattr(torch_npu, dtype_name, dtype_val)

        def mock_npu_dynamic_mx_quant(x, dst_type=None):
            scale = torch.ones(1, dtype=torch.float16).to(x.device)
            return x, scale

        if not hasattr(torch_npu, 'npu_dynamic_mx_quant'):
            torch_npu.npu_dynamic_mx_quant = mock_npu_dynamic_mx_quant

        def mock_npu_dtype_cast(tensor, dtype):
            return tensor

        if not hasattr(torch_npu, 'npu_dtype_cast'):
            torch_npu.npu_dtype_cast = mock_npu_dtype_cast

    def test_flatten_linear(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.int8),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True,
                                 weights=create_mock_handler(weights), prefix="0", dtype=torch.float16).npu()

        x = torch.randn(32, 8, 4, in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True,
                                 is_dynamic=False, weights=create_mock_handler(weights), prefix="0",
                                 dtype=torch.float16).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.quant_matmul(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_timestep_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(100, out_features, dtype=torch.int32),
            "0.weight_scale": torch.ones(1, out_features, dtype=torch.float16),
            "0.deq_scale": torch.ones(100, out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(100, 1, dtype=torch.float16),
            "0.input_offset": torch.ones(100, 1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        TimestepManager.set_timestep_idx_max(10)
        TimestepManager.set_timestep_idx(10)
        linear = W8A8TimeStepQuantLinear(in_features, out_features, bias=True,
                                         is_dynamic=False, weights=create_mock_handler(weights), prefix="0",
                                         dtype=torch.float16, t_idx=5).npu()
        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_timestep_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(100, out_features, dtype=torch.int32),
            "0.weight_scale": torch.ones(1, out_features, dtype=torch.float16),
            "0.deq_scale": torch.ones(100, out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(100, 1, dtype=torch.float16),
            "0.input_offset": torch.ones(100, 1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        TimestepManager.set_timestep_idx_max(10)
        TimestepManager.set_timestep_idx(1)
        linear = W8A8TimeStepQuantLinear(in_features, out_features, bias=True,
                                         is_dynamic=False, weights=create_mock_handler(weights), prefix="0",
                                         dtype=torch.float16, t_idx=5).npu()
        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static_with_anti(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W8A8QuantLinear(in_features, out_features, bias=True, is_dynamic=False,
                                 weights=create_mock_handler(weights), prefix="0", dtype=torch.float16,
                                 mul_scale=mul_scale).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static_with_fuse(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.int64),
            "0.input_scale": torch.ones(1, dtype=torch.float16),
            "0.input_offset": torch.ones(1, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True, is_dynamic=False,
                                 weights=create_mock_handler(weights), prefix="0",
                                 dtype=torch.float16, fuse_algo=QuantAlgorithm.W8A8).npu()

        x = torch.randn(2, 32, in_features).to(torch.int8).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True, is_dynamic=True,
                                 weights=create_mock_handler(weights), prefix="0", dtype=torch.float16).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic_with_anti(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W8A8QuantLinear(in_features, out_features, bias=True, is_dynamic=True,
                                 weights=create_mock_handler(weights), prefix="0", dtype=torch.float16,
                                 mul_scale=mul_scale).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_mxfp4_dynamic_no_bias(self, mock_quant_matmul):
        """测试W4A8MXFP4QuantLinear无bias+输入float32触发dtype转换+weight_scale二维压缩场景"""
        in_features = 128
        out_features = 64
        # 构造weight_scale为二维（模拟实际场景中可能的维度冗余，测试squeeze逻辑）
        weights = {
            "0.weight_scale": torch.ones(out_features, 1, dtype=torch.float16),  # 二维张量，squeeze后变为一维
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            # 无bias，覆盖bias=False分支
        }
        # 实例化：bias=False + dtype=float16 + 无mul_scale
        linear = W4A8MXFP4QuantLinear(
            in_features, out_features, bias=False,  # 核心：无bias
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16
        ).npu()

        # 构造float32输入（触发quant_matmul中x.dtype != self.dtype的转换分支）
        x = torch.randn(2, 32, in_features).to(torch.float32).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        # 核心断言：输出形状、dtype、无bias相关异常
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertEqual(output.dtype, torch.float16)  # 验证dtype转换生效
        self.assertIsNone(linear.bias)  # 验证bias未注册
        # 验证weight_scale被正确squeeze（从二维变为一维）
        self.assertEqual(linear.weight_scale.shape, (out_features,))
        # 验证mock被正确调用
        mock_quant_matmul.assert_called_once()

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_mxfp4_static_mode_two_dim_input(self, mock_quant_matmul):
        """测试W4A8MXFP4QuantLinear静态量化模式（is_dynamic=False）+二维输入张量+mul_scale非全1场景"""
        in_features = 128
        out_features = 64
        # 构造常规权重
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16) * 0.5,  # 非全1scale，覆盖更多数值场景
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32) * 0.1
        }
        # 构造非全1的mul_scale（覆盖更多数值分支）
        mul_scale = torch.randn(in_features, dtype=torch.float32)
        # 核心：is_dynamic=False（覆盖初始化的is_dynamic分支）
        linear = W4A8MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=False,  # 静态量化模式
            weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16,
            mul_scale=mul_scale
        ).npu()

        # 构造二维输入（现有测试是三维，覆盖不同维度输入场景）
        x = torch.randn(32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        # 核心断言
        self.assertEqual(output.shape, (32, out_features))  # 二维输入对应二维输出
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(linear.weight_scale.mean().item(), 0.5)  # 验证weight_scale数值正确加载
        # 验证bias被转换为float16
        self.assertEqual(linear.bias.dtype, torch.float16)
        self.assertAlmostEqual(linear.bias.mean().item(), 0.1, places=4)
        mock_quant_matmul.assert_called_once()
        # 额外验证weight的dtype转换逻辑（float4_e2m1转换）
        self.assertEqual(linear.weight.dtype, torch.int8)  # 原始weight是int8，内部转换由npu_dtype_cast处理

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_mxfp4_dynamic(self, mock_quant_matmul):
        """测试W4A8MXFP4QuantLinear基础动态量化场景"""
        in_features = 128
        out_features = 64
        # 构造MXFP4量化所需权重（匹配_init_dynamic_quant_param的读取逻辑）
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),  # 原始权重int8，内部转float4
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        # 实例化MXFP4量化线性层
        linear = W4A8MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16
        ).npu()

        # 构造输入（3维张量）
        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        # 断言输出形状和类型
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.dtype, torch.float16)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_mxfp4_dynamic_with_anti(self, mock_quant_matmul):
        """测试W4A8MXFP4QuantLinear带mul_scale的动态量化场景"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        # 构造mul_scale（反量化缩放因子）
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W4A8MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16, mul_scale=mul_scale
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.dtype, torch.float16)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_w4a4mxfp4_dynamic(self, _):
        """测试W4A4MXFP4QuantLinear基础动态量化场景"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W4A4MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.dtype, torch.float16)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_w4a4mxfp4_dynamic_with_anti(self, _):
        """测试W4A4MXFP4QuantLinear带mul_scale的动态量化场景"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        mul_scale = torch.ones(in_features, dtype=torch.float32)
        linear = W4A4MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16, mul_scale=mul_scale
        ).npu()

        x = torch.randn(2, 32, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.dtype, torch.float16)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_flatten_linear_w4a4mxfp4(self, _):
        """测试W4A4MXFP4QuantLinear多维度输入展平场景"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W4A4MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16
        ).npu()

        x = torch.randn(32, 8, 4, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.dtype, torch.float16)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_w4a4mxfp4_2d_input(self, _):
        """测试W4A4MXFP4QuantLinear 2维输入（不触发_flatten_linear）"""
        in_features = 64
        out_features = 32
        weights = {
            "0.weight_scale": torch.randn(out_features, dtype=torch.float16),  # 非全1权重（覆盖权重解析）
            "0.weight": torch.randint(-128, 127, (out_features, in_features), dtype=torch.int8),
            "0.bias": torch.randn(out_features, dtype=torch.float32)
        }
        linear = W4A4MXFP4QuantLinear(
            in_features, out_features, bias=True,
            is_dynamic=True, weights=create_mock_handler(weights),
            prefix="0", dtype=torch.float16
        ).npu()

        x = torch.randn(16, in_features).to(torch.float16).npu()  # 2维输入
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (16, out_features))
        self.assertEqual(output.dtype, torch.float16)

    # ========== W8A8FPDynQuantLinear 测试 ==========
    def test_quant_matmul_w8a8fpdyn_default_type(self):
        """测试W8A8FPDynQuantLinear默认float8类型（float8_e5m2）"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        # 初始化时使用默认quant_matmul_fp8_type
        linear = W8A8FPDynQuantLinear(
            in_features, out_features, bias=True,
            weights=create_mock_handler(weights), prefix="0", dtype=torch.float16
        ).npu()

        self.assertEqual(linear.quant_matmul_fp8_type, torch_npu.float8_e5m2)
        self.assertEqual(linear.input_feature, in_features)

    def test_quant_matmul_w8a8fpdyn_specify_type(self):
        """测试W8A8FPDynQuantLinear指定合法float8类型（float8_e4m3fn）"""
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        # 指定quant_matmul_fp8_type为float8_e4m3fn
        linear = W8A8FPDynQuantLinear(
            in_features, out_features, bias=True,
            weights=create_mock_handler(weights), prefix="0", dtype=torch.float16,
            quant_matmul_fp8_type=torch_npu.float8_e4m3fn
        ).npu()

        self.assertEqual(linear.quant_matmul_fp8_type, torch_npu.float8_e4m3fn)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_w8a8fpdyn_forward(self, _):
        """测试W8A8FPDynQuantLinear前向传播（适配_flatten_linear逻辑）"""
        in_features = 128
        out_features = 64  # 核心：确保输出特征数是64
        x_shape = (2, 32, in_features)  # 输入形状

        # 构造权重（最简）
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.float16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }

        # 初始化线性层
        linear = W8A8FPDynQuantLinear(
            in_features, out_features, bias=True,
            weights=create_mock_handler(weights), prefix="0", dtype=torch.float16,
            quant_matmul_fp8_type=torch_npu.hifloat8
        ).npu()

        # 极简mock：严格适配_flatten_linear的展平逻辑
        def mock_quant_matmul(x_flat):
            # x_flat是展平后的形状 (64,128)，返回 (64,64) 张量（元素数 4096）
            return torch.randn(x_flat.shape[0], out_features, dtype=torch.float16).to(x_flat.device)

        linear.quant_matmul = mock_quant_matmul

        # 构造输入+前向
        x = torch.randn(*x_shape).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        # 核心断言
        self.assertEqual(output.shape, (2, 32, out_features))  # (2,32,64)
        self.assertIsInstance(output, torch.Tensor)

    @patch('torch_npu.npu_quant_matmul', side_effect=mock_npu_quant_matmul)
    def test_quant_matmul_w8a8fpdyn_e4m3fn_forward(self, _):
        """测试W8A8FPDynQuantLinear float8_e4m3fn类型前向（覆盖类型分支）"""
        in_features = 256
        out_features = 128
        weights = {
            "0.weight_scale": torch.randn(out_features, dtype=torch.float16),
            "0.weight": torch.randint(-128, 127, (out_features, in_features), dtype=torch.int8),
            "0.bias": torch.randn(out_features, dtype=torch.float32)
        }
        linear = W8A8FPDynQuantLinear(
            in_features, out_features, bias=True,
            weights=create_mock_handler(weights), prefix="0", dtype=torch.float16,
            quant_matmul_fp8_type=torch_npu.float8_e4m3fn  # 覆盖e4m3fn分支
        ).npu()

        # mock适配展平逻辑
        def mock_quant_matmul(x_flat):
            return torch.randn(x_flat.shape[0], out_features, dtype=torch.float16).to(x_flat.device)

        linear.quant_matmul = mock_quant_matmul

        x = torch.randn(8, 4, in_features).to(torch.float16).npu()
        output = linear.forward(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (8, 4, out_features))
        self.assertEqual(linear.quant_matmul_fp8_type, torch_npu.float8_e4m3fn)


class TestQuantLinearBFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()

    def test_flatten_linear(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.float),
            "0.input_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.input_offset": torch.ones(1, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True,
                                 weights=create_mock_handler(weights), prefix="0").npu()

        x = torch.randn(32, 8, 4, in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (32, 8, 4, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_static(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.quant_bias": torch.ones(out_features, dtype=torch.int32),
            "0.deq_scale": torch.ones(out_features, dtype=torch.float),
            "0.input_scale": torch.ones(1, dtype=torch.bfloat16),
            "0.input_offset": torch.ones(1, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True,
                                 is_dynamic=False, weights=create_mock_handler(weights), prefix="0").npu()

        x = torch.randn(2, 32, in_features).to(torch.bfloat16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_quant_matmul_dynamic(self):
        in_features = 128
        out_features = 64
        weights = {
            "0.weight_scale": torch.ones(out_features, dtype=torch.bfloat16),
            "0.weight": torch.ones(out_features, in_features, dtype=torch.int8),
            "0.bias": torch.ones(out_features, dtype=torch.float32)
        }
        linear = W8A8QuantLinear(in_features, out_features, bias=True,
                                 is_dynamic=True, weights=create_mock_handler(weights), prefix="0").npu()

        x = torch.randn(2, 32, in_features).to(torch.bfloat16).npu()
        output = linear.forward(x)
        self.stream.synchronize()
        self.assertEqual(output.shape, (2, 32, out_features))
        self.assertIsInstance(output, torch.Tensor)


class TestFA3Float16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.weights = {
            "test_layer.fa_q.scale": torch.ones(8, 1, dtype=torch.float16),
            "test_layer.fa_k.scale": torch.ones(8, 1, dtype=torch.float16),
            "test_layer.fa_v.scale": torch.ones(8, 1, dtype=torch.float16),
            "test_layer.fa_q.offset": torch.ones(8, 1, dtype=torch.float16),
            "test_layer.fa_k.offset": torch.ones(8, 1, dtype=torch.float16),
            "test_layer.fa_v.offset": torch.ones(8, 1, dtype=torch.float16)
        }
        # Mock torch_atb.Operation to avoid hardware dependencies
        self.operation_patcher = mock.patch('torch_atb.Operation')
        self.mock_operation = self.operation_patcher.start()
        # Configure the mock to return a callable with a forward method
        self.mock_operation_instance = mock.MagicMock()
        self.mock_operation_instance.forward.return_value = [torch.ones(32, 8, 16, dtype=torch.bfloat16).npu()]
        self.mock_operation.return_value = self.mock_operation_instance

    def tearDown(self):
        self.operation_patcher.stop()

    def test_init(self):
        # Test initializing QuantFA with valid parameters
        fa3 = QuantFA(ori_head_num=8, ori_inner_dim=64, prefix="test_layer",
                      quant_weights=create_mock_handler(self.weights), dtype=torch.float16).npu()

        # Verify attributes are set correctly
        self.assertEqual(fa3.q_scale.shape, (8, 1))
        self.assertEqual(fa3.k_scale.shape, (8, 1))
        self.assertEqual(fa3.v_scale.shape, (8, 1))
        self.assertEqual(fa3.q_offset.shape, (8, 1))
        self.assertEqual(fa3.k_offset.shape, (8, 1))
        self.assertEqual(fa3.v_offset.shape, (8, 1))
        self.assertEqual(fa3.dtype, torch.float16)

        # Verify torch_atb.Operation was called the expected number of times
        self.assertEqual(self.mock_operation.call_count, 4)

    def test_forward(self):
        # Test forward pass of QuantFA
        fa3 = QuantFA(ori_head_num=8, ori_inner_dim=64, prefix="test_layer",
                      quant_weights=create_mock_handler(self.weights)).npu()

        # Create test inputs
        query = torch.randn(32, 8, 8, dtype=torch.float16).npu()
        key = torch.randn(32, 8, 8, dtype=torch.float16).npu()
        value = torch.randn(32, 8, 8, dtype=torch.float16).npu()
        seq_len = [32]

        # Call forward method
        output = fa3.forward(query, key, value, seq_len)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, 8, 16))
        self.assertIsInstance(output, torch.Tensor)

        # Verify quant operations were called
        self.assertEqual(self.mock_operation_instance.forward.call_count, 4)


class TestFA3BFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.weights = {
            "test_layer.fa_q.scale": torch.ones(8, 1, dtype=torch.bfloat16),
            "test_layer.fa_k.scale": torch.ones(8, 1, dtype=torch.bfloat16),
            "test_layer.fa_v.scale": torch.ones(8, 1, dtype=torch.bfloat16),
            "test_layer.fa_q.offset": torch.ones(8, 1, dtype=torch.bfloat16),
            "test_layer.fa_k.offset": torch.ones(8, 1, dtype=torch.bfloat16),
            "test_layer.fa_v.offset": torch.ones(8, 1, dtype=torch.bfloat16)
        }
        # Mock torch_atb.Operation to avoid hardware dependencies
        self.operation_patcher = mock.patch('torch_atb.Operation')
        self.mock_operation = self.operation_patcher.start()
        # Configure the mock to return a callable with a forward method
        self.mock_operation_instance = mock.MagicMock()
        self.mock_operation_instance.forward.return_value = [torch.ones(32, 8, 16, dtype=torch.bfloat16).npu()]
        self.mock_operation.return_value = self.mock_operation_instance

    def tearDown(self):
        self.operation_patcher.stop()

    def test_init(self):
        # Test initializing QuantFA with valid parameters
        fa3 = QuantFA(ori_head_num=8, ori_inner_dim=64, prefix="test_layer",
                      quant_weights=create_mock_handler(self.weights)).npu()

        # Verify attributes are set correctly
        self.assertEqual(fa3.q_scale.shape, (8, 1))
        self.assertEqual(fa3.k_scale.shape, (8, 1))
        self.assertEqual(fa3.v_scale.shape, (8, 1))
        self.assertEqual(fa3.q_offset.shape, (8, 1))
        self.assertEqual(fa3.k_offset.shape, (8, 1))
        self.assertEqual(fa3.v_offset.shape, (8, 1))
        self.assertEqual(fa3.dtype, torch.bfloat16)

        # Verify torch_atb.Operation was called the expected number of times
        self.assertEqual(self.mock_operation.call_count, 4)

    def test_forward(self):
        # Test forward pass of QuantFA
        fa3 = QuantFA(ori_head_num=8, ori_inner_dim=64, prefix="test_layer",
                      quant_weights=create_mock_handler(self.weights)).npu()

        # Create test inputs
        query = torch.randn(32, 8, 8, dtype=torch.bfloat16).npu()
        key = torch.randn(32, 8, 8, dtype=torch.bfloat16).npu()
        value = torch.randn(32, 8, 8, dtype=torch.bfloat16).npu()
        seq_len = [32]

        # Call forward method
        output = fa3.forward(query, key, value, seq_len)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, 8, 16))
        self.assertIsInstance(output, torch.Tensor)

        # Verify quant operations were called
        self.assertEqual(self.mock_operation_instance.forward.call_count, 4)


class TestWeightQuantLinearBFloat16(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.in_features = 128
        self.out_features = 64
        self.weights = {
            "0.weight_scale": torch.ones(self.out_features, dtype=torch.bfloat16),
            "0.weight_offset": torch.ones(self.out_features, dtype=torch.bfloat16),
            "0.weight": torch.ones(self.out_features, self.in_features, dtype=torch.int8),
            "0.bias": torch.ones(self.out_features, dtype=torch.float32)
        }

    def test_init(self):
        # Test initialization of WeightQuantLinear
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0"
        ).npu()

        # Verify attributes are set correctly
        self.assertEqual(linear.weight_scale.shape, (self.out_features,))
        self.assertEqual(linear.weight.shape, (self.in_features, self.out_features))
        self.assertEqual(linear.bias.shape, (self.out_features,))
        self.assertEqual(linear.input_feature, self.in_features)
        self.assertEqual(linear.output_feature, self.out_features)
        self.assertEqual(linear.weight_scale.dtype, torch.bfloat16)

    def test_forward_2d(self):
        # Test forward pass with 2D input
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0"
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_3d(self):
        # Test forward pass with 3D input (testing _flatten_linear)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0"
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_4d(self):
        # Test forward pass with 4D input (testing _flatten_linear with higher dimensions)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    # ---------------------- FPWeightQuantLinear 测试用例 ----------------------
    # 【新增】测试FPWeightQuantLinear基础初始化（is_w4=False, use_nz=False）
    def test_fp_init_basic(self):
        """测试FPWeightQuantLinear基础初始化（is_w4=False, use_nz=False）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.bfloat16,
            is_w4=False,
            use_nz=False
        ).npu()

        # 验证核心属性
        self.assertEqual(linear.input_feature, self.in_features)
        self.assertEqual(linear.output_feature, self.out_features)
        self.assertEqual(linear.dtype, torch.bfloat16)
        self.assertFalse(hasattr(linear, 'antiquant_group_size'))
        self.assertEqual(linear.weight_scale.shape, (self.out_features,))
        self.assertEqual(linear.weight.shape, (self.in_features, self.out_features))
        self.assertEqual(linear.bias.shape, (self.out_features,))

    # 【新增】测试FPWeightQuantLinear前向（2D输入 + is_w4=True）
    def test_fp_forward_2d(self):
        """测试FPWeightQuantLinear前向（2D输入 + is_w4=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.bfloat16,
            use_nz=False
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (32, self.out_features))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertEqual(output.device.type, 'npu')

    # 【新增】测试FPWeightQuantLinear前向（3D输入 + use_nz=True）
    def test_fp_forward_3d(self):
        """测试FPWeightQuantLinear前向（3D输入 + use_nz=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.bfloat16,
            is_w4=False,
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    # 【新增】测试FPWeightQuantLinear前向（4D输入 + is_w4=True + use_nz=True）
    def test_fp_forward_4d(self):
        """测试FPWeightQuantLinear前向（4D输入 + is_w4=True + use_nz=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.bfloat16,
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.bfloat16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertEqual(output.device.type, 'npu')


class TestWeightQuantLinearFloat(unittest.TestCase):
    def setUp(self):
        self.stream = torch_npu.npu.current_stream()
        self.in_features = 128
        self.out_features = 64
        self.weights = {
            "0.weight_scale": torch.ones(self.out_features, dtype=torch.float16),
            "0.weight_offset": torch.ones(self.out_features, dtype=torch.float16),
            "0.weight": torch.ones(self.out_features, self.in_features, dtype=torch.int8),
            "0.bias": torch.ones(self.out_features, dtype=torch.float16)
        }

    def test_init(self):
        # Test initialization of WeightQuantLinear
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16
        ).npu()

        # Verify attributes are set correctly
        self.assertEqual(linear.weight_scale.shape, (self.out_features,))
        self.assertEqual(linear.weight.shape, (self.in_features, self.out_features))
        self.assertEqual(linear.bias.shape, (self.out_features,))
        self.assertEqual(linear.input_feature, self.in_features)
        self.assertEqual(linear.output_feature, self.out_features)
        self.assertEqual(linear.weight_scale.dtype, torch.float16)

    def test_forward_2d(self):
        # Test forward pass with 2D input
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_3d(self):
        # Test forward pass with 3D input (testing _flatten_linear)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    def test_forward_4d(self):
        # Test forward pass with 4D input (testing _flatten_linear with higher dimensions)
        linear = WeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        # Verify output shape and type
        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    # ---------------------- FPWeightQuantLinear 测试用例 ----------------------
    # 【新增】测试FPWeightQuantLinear基础初始化（float16 + is_w4=False + use_nz=False）
    def test_fp_init_basic(self):
        """测试FPWeightQuantLinear基础初始化（float16 + is_w4=False + use_nz=False）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
            is_w4=False,
            use_nz=False
        ).npu()

        # 验证核心属性
        self.assertEqual(linear.input_feature, self.in_features)
        self.assertEqual(linear.output_feature, self.out_features)
        self.assertEqual(linear.dtype, torch.float16)
        self.assertFalse(hasattr(linear, 'antiquant_group_size'))
        self.assertEqual(linear.weight_scale.shape, (self.out_features,))
        self.assertEqual(linear.weight.shape, (self.in_features, self.out_features))
        self.assertEqual(linear.bias.shape, (self.out_features,))
        self.assertEqual(linear.weight_scale.dtype, torch.float16)

    # 【新增】测试FPWeightQuantLinear前向（float16 + 2D输入 + is_w4=True）
    def test_fp_forward_2d(self):
        """测试FPWeightQuantLinear前向（float16 + 2D输入 + is_w4=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
            use_nz=False
        ).npu()

        x = torch.randn(32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (32, self.out_features))
        self.assertEqual(output.dtype, torch.float16)
        self.assertEqual(output.device.type, 'npu')

    # 【新增】测试FPWeightQuantLinear前向（float16 + 3D输入 + use_nz=True）
    def test_fp_forward_3d(self):
        """测试FPWeightQuantLinear前向（float16 + 3D输入 + use_nz=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
            is_w4=False,
        ).npu()

        x = torch.randn(8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (8, 32, self.out_features))
        self.assertIsInstance(output, torch.Tensor)

    # 【新增】测试FPWeightQuantLinear前向（float16 + 4D输入 + is_w4=True + use_nz=True）
    def test_fp_forward_4d(self):
        """测试FPWeightQuantLinear前向（float16 + 4D输入 + is_w4=True + use_nz=True）"""
        linear = FPWeightQuantLinear(
            self.in_features,
            self.out_features,
            bias=True,
            weights=create_mock_handler(self.weights),
            prefix="0",
            dtype=torch.float16,
        ).npu()

        x = torch.randn(4, 8, 32, self.in_features).to(torch.float16).npu()
        output = linear(x)
        self.stream.synchronize()

        self.assertEqual(output.shape, (4, 8, 32, self.out_features))
        self.assertEqual(output.dtype, torch.float16)


if __name__ == '__main__':
    unittest.main()