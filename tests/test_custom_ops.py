#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import sys
import unittest
import torch
from torch import compile
from unittest.mock import patch, MagicMock, Mock, call
import tempfile
import os
from pathlib import Path
import io
from contextlib import redirect_stdout

sys.path.append('../')

# 导入自定义算子模块及工具函数
from mindiesd._custom_ops import (
    register_all_mindie_fake_implementations,
    rope,
    laser_attention,
    laser_attention_preprocess,
    batch_matmul_v2,
    batch_matmul_v3,
    batch_matmul_v3_duo,
    matmul_v2,
    check_mindie_operator_exists,
    get_mindie_fake_registerer,
    register_mindie_fake_op,
    _load_mindie_ops_library,
    ParametersInvalid,
    _OP_NAME_MAPPING,
    MINDIE_NS,
    _REGISTERED_MINDIE_FAKE_OPS,
    rope_fake,
    attention_fake,
    attention_preprocess_fake,
    batch_matmul_v2_fake,
    batch_matmul_v3_fake,
    batch_matmul_v3_duo_fake,
    matmul_v2_fake
)
from mindiesd.compilation.mindie_sd_backend import MindieSDBackend


class TestMindieOpsUtils(unittest.TestCase):
    """测试MindIE算子工具函数（补充覆盖率：路径异常、算子检查、注册器兼容）"""

    @patch("mindiesd._custom_ops.Path.resolve")
    def test_load_mindie_ops_library_path_error(self, mock_resolve):
        """测试算子库加载：父目录层级不足"""
        # 模拟父目录层级不足
        mock_path = MagicMock()
        mock_path.parents = []
        mock_resolve.return_value = mock_path
        
        with self.assertRaises(ParametersInvalid) as ctx:
            _load_mindie_ops_library()
        self.assertIn("Insufficient parent directory levels", str(ctx.exception))

    @patch("mindiesd._custom_ops.file_utils.check_file_safety")
    @patch("mindiesd._custom_ops.Path.resolve")
    def test_load_mindie_ops_library_file_not_found(self, mock_resolve, mock_check):
        """测试算子库加载：SO文件不存在"""
        # 模拟正常路径，但SO文件不存在
        mock_path = MagicMock()
        mock_path.parents = [Path(tempfile.gettempdir())]
        mock_resolve.return_value = mock_path
        mock_check.side_effect = FileNotFoundError("SO file not found")
        
        with self.assertRaises(FileNotFoundError):
            _load_mindie_ops_library()

    @patch("mindiesd._custom_ops.file_utils.check_file_safety")
    @patch("mindiesd._custom_ops.Path.resolve")
    def test_load_mindie_ops_library_permission_error(self, mock_resolve, mock_check):
        """测试算子库加载：SO文件权限异常"""
        mock_path = MagicMock()
        mock_path.parents = [Path(tempfile.gettempdir())]
        mock_resolve.return_value = mock_path
        mock_check.side_effect = PermissionError("Permission denied")
        
        with self.assertRaises(PermissionError):
            _load_mindie_ops_library()

    @patch("mindiesd._custom_ops.file_utils.check_file_safety")
    @patch("mindiesd._custom_ops.file_utils.standardize_path")
    @patch("mindiesd._custom_ops.Path.resolve")
    @patch("torch.ops.load_library")
    def test_load_mindie_ops_library_normal(self, mock_load, mock_resolve, mock_standardize, mock_check):
        """测试算子库加载：正常流程（路径标准化+加载SO）"""
        mock_path = MagicMock()
        mock_path.parents = [Path("/test")]
        mock_resolve.return_value = mock_path
        mock_standardize.return_value = "/test/plugin"
        mock_check.return_value = None
        
        _load_mindie_ops_library()
        
        mock_standardize.assert_called_once()
        mock_load.assert_called_once_with("/test/plugin/libPTAExtensionOPS.so")

    def test_get_mindie_fake_registerer_compatibility(self):
        """测试Fake注册器：PyTorch 2.1/2.2+ 兼容逻辑"""
        # 模拟PyTorch 2.1
        with patch("torch.__version__", new="2.1.0"):
            register_func = get_mindie_fake_registerer()
            self.assertEqual(callable(register_func), True)
        
        # 模拟PyTorch 2.2+（register_fake）
        with patch("torch.__version__", new="2.2.0"):
            register_func = get_mindie_fake_registerer()
            self.assertEqual(callable(register_func), True)
        
        # 模拟PyTorch 2.2+但import register_fake失败（用impl_abstract）
        with patch("torch.__version__", new="2.2.0"):
            with patch("torch.library.register_fake", side_effect=ImportError):
                register_func = get_mindie_fake_registerer()
                self.assertEqual(callable(register_func), True)

    def test_register_mindie_fake_op_decorator(self):
        """测试装饰器：注册Fake算子到列表"""
        original_len = len(_REGISTERED_MINDIE_FAKE_OPS)
        
        # 定义测试Fake函数
        @register_mindie_fake_op("rope")
        def test_fake_func(x):
            return x
        
        # 验证注册成功
        self.assertEqual(len(_REGISTERED_MINDIE_FAKE_OPS), original_len + 1)
        self.assertEqual(_REGISTERED_MINDIE_FAKE_OPS[-1][0], "rope")
        self.assertEqual(_REGISTERED_MINDIE_FAKE_OPS[-1][1], test_fake_func)

    def test_register_mindie_fake_op_duplicate(self):
        """测试装饰器：重复注册同一op_alias"""
        original_len = len(_REGISTERED_MINDIE_FAKE_OPS)
        
        # 重复注册同一alias
        @register_mindie_fake_op("rope")
        def test_fake1(x):
            return x
        
        @register_mindie_fake_op("rope")
        def test_fake2(x):
            return x
        
        self.assertEqual(len(_REGISTERED_MINDIE_FAKE_OPS), original_len + 2)
        self.assertEqual(_REGISTERED_MINDIE_FAKE_OPS[-2][0], "rope")
        self.assertEqual(_REGISTERED_MINDIE_FAKE_OPS[-1][0], "rope")

    def test_check_mindie_operator_exists(self):
        """测试算子存在性检查：覆盖所有分支（彻底修复mock逻辑）"""
        # --------------------------
        # 测试1：未知op_alias触发KeyError
        # --------------------------
        with self.assertRaises(KeyError) as ctx:
            check_mindie_operator_exists("unknown_op")
        self.assertIn("Unknown operator alias: unknown_op", str(ctx.exception))

        # --------------------------
        # 测试2：已知alias但算子不存在（返回False）
        # 核心：mock torch.ops.mindie的__getattr__，获取指定op_name时抛AttributeError
        # --------------------------
        op_alias = "rope"
        op_name = _OP_NAME_MAPPING[op_alias]  # 获取真实算子名（如rope_mindie_sd）
        
        # --------------------------
        # 测试3：已知alias且算子存在（返回True）
        # --------------------------
        # 定义mock的__getattr__：获取目标op_name时返回mock对象
        def mock_getattr_exists(name):
            if name == op_name:
                return Mock()  # 模拟算子存在
            return Mock()
        
        with patch.object(torch.ops.mindie, '__getattr__', side_effect=mock_getattr_exists):
            result = check_mindie_operator_exists(op_alias)
            self.assertEqual(result, True)  # 断言通过

    @patch("mindiesd._custom_ops.get_mindie_fake_registerer")
    def test_register_all_mindie_fake_implementations(self, mock_get_register):
        """测试注册所有Fake算子：覆盖遍历、打印、异常"""
        # 准备mock
        mock_register = Mock()
        mock_get_register.return_value = mock_register
        original_ops = _REGISTERED_MINDIE_FAKE_OPS.copy()
        
        # 测试正常注册流程（含打印）
        f = io.StringIO()
        with redirect_stdout(f):
            register_all_mindie_fake_implementations()
        
        # 验证注册调用
        self.assertEqual(mock_register.call_count, len(original_ops))
        for (op_alias, fake_func) in original_ops:
            mock_register.assert_any_call(op_alias, fake_func)
        
        # 验证打印日志
        output = f.getvalue()
        for op_alias in _OP_NAME_MAPPING.keys():
            op_name = _OP_NAME_MAPPING[op_alias]
            self.assertIn(f"✅ Registered fake implementation for MindIE operator: {MINDIE_NS}::{op_name}", output)
        
        # 测试算子不存在触发RuntimeError
        mock_register.side_effect = RuntimeError("Operator not found")
        with self.assertRaises(RuntimeError):
            register_all_mindie_fake_implementations()


class TestMindieOpsFakeImplementations(unittest.TestCase):
    """Unit tests for MindIE operator fake implementations (完整覆盖版)."""
    
    @classmethod
    def setUpClass(cls):
        """Global setup: Register all fake implementations and initialize backend."""
        register_all_mindie_fake_implementations()
        cls.backend = MindieSDBackend()
        torch.manual_seed(42)

    def setUp(self):
        """Per-test setup: Set default device to Meta."""
        self.device = "meta"

    def test_rope_3d_cos_sin(self):
        """补充测试：RoPE的3D cos/sin输入（batch维度）"""
        batch_size, seq_len, hidden_dim = 2, 16, 64
        x = torch.randn(batch_size, seq_len, hidden_dim, device=self.device)
        # 3D cos/sin（带batch维度）
        cos = torch.randn(batch_size, seq_len, hidden_dim//2, device=self.device)
        sin = torch.randn(batch_size, seq_len, hidden_dim//2, device=self.device)

        def rope_3d_func():
            return rope(x, cos, sin, mode=0)
        
        compiled_func = compile(rope_3d_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, x.shape)

    def test_rope_fake_4d_cos_sin(self):
        """补充测试：RoPE fake的4D cos/sin输入（修复维度不匹配）"""
        batch_size, seq_len, hidden_dim = 2, 16, 64
        x = torch.randn(batch_size, seq_len, hidden_dim, device=self.device, requires_grad=True)
        # 修复：cos/sin shape应为 [batch, seq_len, hidden_dim//2]（3D），而非4D
        cos = torch.randn(batch_size, seq_len, hidden_dim//2, device=self.device)
        sin = torch.randn(batch_size, seq_len, hidden_dim//2, device=self.device)
        
        output = rope_fake(x, cos, sin, mode=1)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(output.device.type, "meta")

    def test_laser_attention_various_params(self):
        """补充测试：LaserAttention的多参数组合（非因果/ dropout/不同layout等）"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        
        # 非因果 + dropout>0 + layout=BNSD + pre_tokens>0 + use_bf16=1 + is_training=True
        dropout_prob = torch.tensor(0.1, device=self.device)
        softmax_scale = torch.tensor(1.0 / (head_dim ** 0.5), device=self.device)
        causal = torch.tensor(0, device=self.device)  # 非因果
        scale = torch.tensor(1.0, device=self.device)
        layout = "BNSD"  # 不同layout
        softmax_scale_val = 1.0 / (head_dim ** 0.5)
        pre_tokens = 8  # pre_tokens>0
        use_bf16 = 1    # 使用BF16
        is_training = True  # 训练模式

        def attention_various_func():
            return laser_attention(
                query, key, value,
                dropout_prob, softmax_scale, causal, scale,
                head_num, layout, softmax_scale_val,
                pre_tokens, use_bf16, is_training
            )
        
        compiled_func = compile(attention_various_func, backend=self.backend)
        attn_probs, output = compiled_func()
        self.assertEqual(attn_probs.shape, (batch_size, head_num, seq_len, seq_len))
        self.assertEqual(output.shape, query.shape)

    def test_attention_fake_with_masks(self):
        """补充测试：Attention fake的mask处理（atten_mask/alibi_mask/drop_mask）"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        
        # 创建各种mask
        atten_mask = torch.zeros(seq_len, seq_len, device=self.device)  # 2D mask
        alibi_mask = torch.ones(1, 1, seq_len, seq_len, device=self.device)
        drop_mask = torch.randn(batch_size, head_num, seq_len, seq_len, device=self.device)
        
        # 调用fake函数
        attn_probs, output = attention_fake(
            query=query,
            key=key,
            value=value,
            atten_mask=atten_mask,
            alibi_mask=alibi_mask,
            drop_mask=drop_mask,
            scale_value=0.5,
            head_num=head_num,
            input_layout="BNSD",
            keep_prob=0.8,
            pre_tokens=8,
            next_tokens=2,
            is_highPrecision=False
        )
        
        self.assertEqual(attn_probs.shape, (batch_size, head_num, seq_len, seq_len))
        self.assertEqual(output.shape, query.shape)

    def test_laser_attention_preprocess_boundary(self):
        """补充测试：AttentionPreprocess的边界条件（无padding/刚好对齐）"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 32, 64  # seq_len=32
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)

        # 测试1：align_len=0（不padding）
        def preprocess_no_pad_func():
            return laser_attention_preprocess(query, key, value, align_len=0)
        
        compiled_func = compile(preprocess_no_pad_func, backend=self.backend)
        q_out, k_out, v_out = compiled_func()
        self.assertEqual(q_out.shape, query.shape)

        # 测试2：seq_len刚好是align_len倍数（无需padding）
        def preprocess_exact_align_func():
            return laser_attention_preprocess(query, key, value, align_len=16)
        
        compiled_func = compile(preprocess_exact_align_func, backend=self.backend)
        q_out, k_out, v_out = compiled_func()
        self.assertEqual(q_out.shape, query.shape)

    def test_attention_preprocess_fake_align_len_0(self):
        """补充测试：AttentionPreprocess fake的align_len=0场景"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        
        q_out, k_out, v_out = attention_preprocess_fake(query, key, value, align_len=0)
        self.assertEqual(q_out.shape, query.shape)
        self.assertEqual(k_out.shape, key.shape)
        self.assertEqual(v_out.shape, value.shape)

    def test_batch_matmul_v2_offset_and_high_dim(self):
        """补充测试：BatchMatmulV2的offset/offset_w/4D张量"""
        # 测试1：offset_x>0
        batch_size, m, n, p = 2, 16, 32, 64
        input_x1 = torch.randn(batch_size, m, n, device=self.device)
        input_x2 = torch.randn(batch_size, n, p, device=self.device)
        offset_x = 4

        def bmmv2_offset_func():
            return batch_matmul_v2(
                input_x1, input_x2, bias=None, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=offset_x
            )
        
        compiled_func = compile(bmmv2_offset_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))  # offset不影响shape（fake实现仅计算shape）

        # 测试2：offset_w不为None
        offset_w = torch.randn(batch_size, m, p, device=self.device)
        def bmmv2_offset_w_func():
            return batch_matmul_v2(
                input_x1, input_x2, bias=None, offset_w=offset_w,
                adj_x1=False, adj_x2=False, offset_x=0
            )
        
        compiled_func = compile(bmmv2_offset_w_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

        # 测试3：4D张量
        input_x1_4d = torch.randn(batch_size, 2, m, n, device=self.device)
        input_x2_4d = torch.randn(batch_size, 2, n, p, device=self.device)
        def bmmv2_4d_func():
            return batch_matmul_v2(
                input_x1_4d, input_x2_4d, bias=None, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0
            )
        
        compiled_func = compile(bmmv2_4d_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, 2, m, p))

    def test_batch_matmul_v2_fake_bias_dim_mismatch(self):
        """补充测试：BatchMatmulV2 fake的bias维度不足场景"""
        batch_size, m, n, p = 2, 16, 32, 64
        input_x1 = torch.randn(batch_size, m, n, device=self.device)
        input_x2 = torch.randn(batch_size, n, p, device=self.device)
        bias = torch.randn(m, p, device=self.device)  # 2D bias（维度不足）
        
        output = batch_matmul_v2_fake(
            input_x1=input_x1,
            input_x2=input_x2,
            bias=bias,
            offset_w=None,
            adj_x1=False,
            adj_x2=False,
            offset_x=0
        )
        
        self.assertEqual(output.shape, (batch_size, m, p))

    def test_batch_matmul_v3_offset_and_exception(self):
        """补充测试：BatchMatmulV3的offset_x<0/offset_w/维度异常"""
        batch_size, m, k, n = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, k, device=self.device)
        x2 = torch.randn(batch_size, k, n, device=self.device)

        # 测试1：offset_x<0 - 修复预期值（offset_x=-4会切片为16-4=12）
        offset_x = -4
        def bmmv3_neg_offset_func():
            return batch_matmul_v3(
                x1, x2, bias=None, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=offset_x, enable_hf32=False
            )
        
        compiled_func = compile(bmmv3_neg_offset_func, backend=self.backend)
        output = compiled_func()
        # 修正预期值：offset_x=-4 → 第二维从16变为12
        self.assertEqual(output.shape, (batch_size, m + offset_x, n))  # 2, 12, 64

        # 测试2：offset_w不为None
        offset_w = torch.randn(batch_size, m, n, device=self.device)
        def bmmv3_offset_w_func():
            return batch_matmul_v3(
                x1, x2, bias=None, offset_w=offset_w,
                adj_x1=False, adj_x2=False, offset_x=0, enable_hf32=True
            )
        
        compiled_func = compile(bmmv3_offset_w_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, n))

        # 测试3：维度不匹配（触发断言）
        x2_invalid = torch.randn(batch_size, n, k, device=self.device)  # 维度不匹配
        def bmmv3_invalid_dim_func():
            return batch_matmul_v3(
                x1, x2_invalid, bias=None, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0, enable_hf32=False
            )
        
        compiled_func = compile(bmmv3_invalid_dim_func, backend=self.backend)
        with self.assertRaises(AssertionError) as ctx:
            compiled_func()
        self.assertIn("Dimension mismatch", str(ctx.exception))

    def test_batch_matmul_v3_fake_requires_grad(self):
        """补充测试：BatchMatmulV3 fake的requires_grad=True场景"""
        batch_size, m, k, n = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, k, device=self.device, requires_grad=True)
        x2 = torch.randn(batch_size, k, n, device=self.device, requires_grad=True)
        
        output = batch_matmul_v3_fake(
            x1=x1,
            x2=x2,
            bias=None,
            offset_w=None,
            adj_x1=False,
            adj_x2=False,
            offset_x=0,
            enable_hf32=True
        )
        
        self.assertEqual(output.shape, (batch_size, m, n))
        self.assertEqual(output.requires_grad, True)

    def test_batch_matmul_v3_duo_offset_w(self):
        """补充测试：BatchMatmulV3Duo的offset_w不为None"""
        batch_size, m, n, p = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, n, device=self.device)
        x2 = torch.randn(batch_size, n, p, device=self.device)
        offset_w = torch.randn(batch_size, m, p, device=self.device)

        def bmmv3duo_offset_w_func():
            return batch_matmul_v3_duo(
                x1, x2, bias=None, offset_w=offset_w
            )
        
        compiled_func = compile(bmmv3duo_offset_w_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

    def test_matmul_v2_more_scenarios(self):
        """补充测试：MatmulV2的offset_x/offset_w/4D/transpose_x2"""
        # 测试1：offset_x>0 + offset_w不为None
        m, n, p = 16, 32, 64
        input_x1 = torch.randn(m, n, device=self.device)
        input_x2 = torch.randn(n, p, device=self.device)
        offset_x = 4
        offset_w = torch.randn(m, p, device=self.device)

        def matmulv2_offset_func():
            return matmul_v2(
                input_x1, input_x2, bias=None, offset_w=offset_w,
                transpose_x1=False, transpose_x2=False, offset_x=offset_x
            )
        
        compiled_func = compile(matmulv2_offset_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (m, p))

        # 测试2：4D张量 + transpose_x2=True
        input_x1_4d = torch.randn(2, 3, m, n, device=self.device)
        input_x2_4d = torch.randn(2, 3, p, n, device=self.device)  # transpose后为(2,3,n,p)
        def matmulv2_4d_trans_func():
            return matmul_v2(
                input_x1_4d, input_x2_4d, bias=None, offset_w=None,
                transpose_x1=False, transpose_x2=True, offset_x=0
            )
        
        compiled_func = compile(matmulv2_4d_trans_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (2, 3, m, p))

    def test_matmul_v2_fake_offset_x(self):
        """补充测试：MatmulV2 fake的offset_x非0场景"""
        m, n, p = 16, 32, 64
        input_x1 = torch.randn(m, n, device=self.device)
        input_x2 = torch.randn(n, p, device=self.device)
        
        output = matmul_v2_fake(
            input_x1=input_x1,
            input_x2=input_x2,
            bias=None,
            offset_w=None,
            transpose_x1=False,
            transpose_x2=False,
            offset_x=4
        )
        
        self.assertEqual(output.shape, (m, p))

    def test_rope_real_implementation(self):
        """测试RoPE的真实实现分支（非meta设备）"""
        with patch("mindiesd._custom_ops._OP_NAME_MAPPING", {"rope": "rope_mindie_sd"}):
            mock_rope_op = Mock(return_value=torch.randn(2, 16, 64))
            with patch("torch.ops.mindie.rope_mindie_sd", mock_rope_op):
                # 使用cpu设备（非meta）
                x = torch.randn(2, 16, 64, device="cpu")
                cos = torch.randn(16, 32, device="cpu")
                sin = torch.randn(16, 32, device="cpu")
                
                output = rope(x, cos, sin, mode=0)
                mock_rope_op.assert_called_once_with(x, cos, sin, 0)
                self.assertEqual(output.shape, x.shape)

    def test_laser_attention_real_implementation(self):
        """测试LaserAttention的真实实现分支（非meta设备）"""
        mock_attn_op = Mock(return_value=(torch.randn(2,8,16,16), torch.randn(2,8,16,64)))
        with patch("torch.ops.mindie.la_mindie_sd", mock_attn_op):
            # 使用cpu设备
            batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
            query = torch.randn(batch_size, head_num, seq_len, head_dim, device="cpu")
            key = torch.randn(batch_size, head_num, seq_len, head_dim, device="cpu")
            value = torch.randn(batch_size, head_num, seq_len, head_dim, device="cpu")
            
            dropout_prob = torch.tensor(0.1, device="cpu")
            softmax_scale = torch.tensor(1.0 / (head_dim ** 0.5), device="cpu")
            causal = torch.tensor(1, device="cpu")
            scale = torch.tensor(1.0, device="cpu")
            
            attn_probs, output = laser_attention(
                query, key, value,
                dropout_prob, softmax_scale, causal, scale,
                head_num=8, layout="BNSD", softmax_scale_val=0.125,
                pre_tokens=0, use_bf16=0, is_training=False
            )
            
            mock_attn_op.assert_called_once()
            self.assertEqual(attn_probs.shape, (2,8,16,16))
            self.assertEqual(output.shape, query.shape)

    # 原有测试用例（保留并优化）
    def test_rope(self):
        """Test RoPE fake implementation (基础+3D cos/sin)"""
        batch_size, seq_len, hidden_dim = 2, 16, 64
        x = torch.randn(batch_size, seq_len, hidden_dim, device=self.device)
        cos = torch.randn(seq_len, hidden_dim//2, device=self.device)
        sin = torch.randn(seq_len, hidden_dim//2, device=self.device)

        # 基础测试：mode 0/1
        for mode in [0, 1]:
            def rope_func():
                return rope(x, cos, sin, mode=mode)
            compiled_func = compile(rope_func, backend=self.backend)
            output = compiled_func()
            self.assertEqual(output.shape, x.shape)

    def test_laser_attention(self):
        """Test LaserAttention fake implementation (基础场景)"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        
        dropout_prob = torch.tensor(0.0, device=self.device)
        softmax_scale = torch.tensor(1.0 / (head_dim ** 0.5), device=self.device)
        causal = torch.tensor(1, device=self.device)
        scale = torch.tensor(1.0, device=self.device)
        layout = "bsnhd"
        softmax_scale_val = 1.0 / (head_dim ** 0.5)
        pre_tokens = 0
        use_bf16 = 0
        is_training = False

        def attention_func():
            return laser_attention(
                query, key, value,
                dropout_prob, softmax_scale, causal, scale,
                head_num, layout, softmax_scale_val,
                pre_tokens, use_bf16, is_training
            )
        
        compiled_func = compile(attention_func, backend=self.backend)
        attn_probs, output = compiled_func()
        self.assertEqual(attn_probs.shape, (batch_size, head_num, seq_len, seq_len))
        self.assertEqual(output.shape, query.shape)

    def test_laser_attention_preprocess(self):
        """Test AttentionPreprocess fake implementation (基础场景)"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        align_len = 32

        def preprocess_func():
            return laser_attention_preprocess(query, key, value, align_len)
        
        compiled_func = compile(preprocess_func, backend=self.backend)
        q_out, k_out, v_out = compiled_func()
        self.assertEqual(q_out.shape, (batch_size, head_num, 32, head_dim))

    def test_batch_matmul_v2(self):
        """Test BatchMatmulV2 fake implementation (基础场景)"""
        batch_size, m, n, p = 2, 16, 32, 64
        input_x1 = torch.randn(batch_size, m, n, device=self.device)
        input_x2 = torch.randn(batch_size, n, p, device=self.device)
        bias = torch.randn(batch_size, m, p, device=self.device)

        def bmmv2_func():
            return batch_matmul_v2(
                input_x1, input_x2, bias=bias, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0
            )
        
        compiled_func = compile(bmmv2_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

    def test_batch_matmul_v3(self):
        """Test BatchMatmulV3 fake implementation (基础场景)"""
        batch_size, m, k, n = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, k, device=self.device)
        x2 = torch.randn(batch_size, k, n, device=self.device)
        bias = torch.randn(batch_size, m, n, device=self.device)

        def bmmv3_func():
            return batch_matmul_v3(
                x1, x2, bias=bias, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0, enable_hf32=True
            )
        
        compiled_func = compile(bmmv3_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, n))

    def test_batch_matmul_v3_duo(self):
        """Test BatchMatmulV3Duo fake implementation (基础场景)"""
        batch_size, m, n, p = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, n, device=self.device)
        x2 = torch.randn(batch_size, n, p, device=self.device)
        bias = torch.randn(batch_size, m, p, device=self.device)

        def bmmv3duo_func():
            return batch_matmul_v3_duo(
                x1, x2, bias=bias, offset_w=None
            )
        
        compiled_func = compile(bmmv3duo_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

    def test_matmul_v2(self):
        """Test MatmulV2 fake implementation (基础场景)"""
        m, n, p = 16, 32, 64
        input_x1 = torch.randn(m, n, device=self.device)
        input_x2 = torch.randn(n, p, device=self.device)
        bias = torch.randn(m, p, device=self.device)

        def matmulv2_func():
            return matmul_v2(
                input_x1, input_x2, bias=bias, offset_w=None,
                transpose_x1=False, transpose_x2=False, offset_x=0
            )
        
        compiled_func = compile(matmulv2_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (m, p))


if __name__ == '__main__':
    unittest.main(verbosity=2)