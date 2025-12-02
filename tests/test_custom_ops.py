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


import sys
import unittest
import torch
from torch import compile
sys.path.append('../')
# 导入自定义算子模块（请根据实际文件路径调整）
from mindiesd._custom_ops import (
    register_all_mindie_fake_implementations,
    rope_mindie_sd,
    la_mindie_sd,
    la_preprocess_mindie_sd,
    batchmatmulv2_mindie_sd,
    batchmatmulv3_mindie_sd,
    batchmatmulv3duo_mindie_sd,
    matmulv2_mindie_sd,
)
from mindiesd.compilation.mindie_sd_backend import MindieSDBackend

class TestMindieOpsFakeImplementations(unittest.TestCase):
    """Mindie 算子 Fake 实现测试类（最终修复版）"""
    
    @classmethod
    def setUpClass(cls):
        """全局初始化：注册所有 Fake 实现"""
        register_all_mindie_fake_implementations()
        cls.backend = MindieSDBackend()
        torch.manual_seed(42)

    def setUp(self):
        """每个测试用例前置操作"""
        self.device = "meta"  # Fake 实现基于 Meta 设备

    def test_rope_mindie_sd(self):
        """测试 rope_mindie_sd 算子 Fake 实现（终极修复）"""
        batch_size, seq_len, hidden_dim = 2, 16, 64
        x = torch.randn(batch_size, seq_len, hidden_dim, device=self.device)
        cos = torch.randn(seq_len, hidden_dim//2, device=self.device)
        sin = torch.randn(seq_len, hidden_dim//2, device=self.device)

        # 测试 mode=0
        def rope_mode0_func():
            return rope_mindie_sd(x, cos, sin, mode=0)
        compiled_func = compile(rope_mode0_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, x.shape)

        # 测试 mode=1（终极修复）
        def rope_mode1_func():
            return rope_mindie_sd(x, cos, sin, mode=1)
        compiled_func = compile(rope_mode1_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, x.shape)

    def test_la_mindie_sd(self):
        """测试 la_mindie_sd 算子 Fake 实现（修复参数顺序）"""
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        
        # 严格匹配算子声明的参数顺序（核心修复！）
        # 算子参数：query, key, value, atten_mask, alibi_mask, drop_mask, scale_value, head_num, input_layout, keep_prob, pre_tokens, next_tokens, is_highPrecision
        atten_mask = None  # Optional[Tensor]
        alibi_mask = None  # Optional[Tensor]
        drop_mask = None   # Optional[Tensor]
        scale_value = 1.0 / (head_dim ** 0.5)  # float
        input_layout = "bsnhd"
        keep_prob = 1.0  # float (dropout keep prob)
        pre_tokens = 0
        next_tokens = 1
        is_highPrecision = False

        # 测试因果掩码场景（正确传参）
        def la_causal_func():
            return la_mindie_sd(
                query, key, value,
                atten_mask, alibi_mask, drop_mask,
                scale_value, head_num, input_layout,
                keep_prob, pre_tokens, next_tokens, is_highPrecision
            )
        
        compiled_func = compile(la_causal_func, backend=self.backend)
        attn_probs, output = compiled_func()
        self.assertEqual(attn_probs.shape, (batch_size, head_num, seq_len, seq_len))
        self.assertEqual(output.shape, query.shape)

    def test_la_preprocess_mindie_sd(self):
        """测试 la_preprocess_mindie_sd 算子 Fake 实现"""
        # 构造测试数据
        batch_size, head_num, seq_len, head_dim = 2, 8, 16, 64
        query = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        key = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        value = torch.randn(batch_size, head_num, seq_len, head_dim, device=self.device)
        align_len = 32

        # 编译并执行
        def preprocess_func():
            return la_preprocess_mindie_sd(query, key, value, align_len)
        
        compiled_func = compile(preprocess_func, backend=self.backend)
        q_out, k_out, v_out = compiled_func()
        # 验证输出
        self.assertEqual(q_out.shape, (batch_size, head_num, 32, head_dim))
        self.assertEqual(k_out.shape, (batch_size, head_num, 32, head_dim))
        self.assertEqual(v_out.shape, (batch_size, head_num, 32, head_dim))
        self.assertEqual(q_out.device.type, self.device)

    def test_batchmatmulv2_mindie_sd(self):
        """测试 batchmatmulv2_mindie_sd 算子 Fake 实现（最终修复）"""
        # 构造测试数据
        batch_size, m, n, p = 2, 16, 32, 64
        input_x1 = torch.randn(batch_size, m, n, device=self.device)  # [2,16,32]
        input_x2 = torch.randn(batch_size, n, p, device=self.device)  # [2,32,64]
        bias_base = torch.randn(batch_size, m, p, device=self.device)  # [2,16,64]

        # 测试基础场景（无转置、无 bias）
        def bmmv2_base_func():
            return batchmatmulv2_mindie_sd(
                input_x1, input_x2, bias=None, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0
            )
        
        compiled_func = compile(bmmv2_base_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

        # 测试转置场景（核心修复：调整 bias 形状匹配转置后 result）
        input_x2_adj = torch.randn(batch_size, m, p, device=self.device)  # [2,16,64]
        # 转置后 result 形状为 [2,32,64]，调整 bias 形状
        bias_adj = torch.randn(batch_size, 32, 64, device=self.device)
        def bmmv2_adj_bias_func():
            return batchmatmulv2_mindie_sd(
                input_x1, input_x2_adj, bias=bias_adj, offset_w=None,
                adj_x1=True, adj_x2=False, offset_x=0
            )
        
        compiled_func = compile(bmmv2_adj_bias_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, n, p))  # [2,32,64]

    def test_batchmatmulv3_mindie_sd(self):
        """测试 batchmatmulv3_mindie_sd 算子 Fake 实现（彻底修复）"""
        batch_size, m, k, n = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, k, device=self.device)  # (2,16,32)
        x2 = torch.randn(batch_size, k, n, device=self.device)  # (2,32,64)
        bias = torch.randn(batch_size, m, n, device=self.device)

        # 测试基础场景（正常）
        def bmmv3_base_func():
            return batchmatmulv3_mindie_sd(
                x1, x2, bias=bias, offset_w=None,
                adj_x1=False, adj_x2=False, offset_x=0, enable_hf32=True
            )
        compiled_func = compile(bmmv3_base_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, n))

        # 测试双转置场景（彻底修复x2形状！）
        # adj_x1=True → x1(2,16,32) → (2,32,16)
        # 要求x2转置后是(2,16,64) → 转置前x2必须是(2,64,16)（核心修复！）
        x2_double_adj = torch.randn(batch_size, n, m, device=self.device)  # (2,64,16)
        def bmmv3_double_adj_func():
            return batchmatmulv3_mindie_sd(
                x1, x2_double_adj, bias=None, offset_w=None,
                adj_x1=True, adj_x2=True, offset_x=0, enable_hf32=False
            )
        
        compiled_func = compile(bmmv3_double_adj_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, k, n))  # (2,32,64)

    def test_batchmatmulv3duo_mindie_sd(self):
        """测试 batchmatmulv3duo_mindie_sd 算子 Fake 实现"""
        # 构造测试数据
        batch_size, m, n, p = 2, 16, 32, 64
        x1 = torch.randn(batch_size, m, n, device=self.device)
        x2 = torch.randn(batch_size, n, p, device=self.device)
        bias = torch.randn(batch_size, m, p, device=self.device)

        # 测试无 bias 场景
        def bmmv3duo_base_func():
            return batchmatmulv3duo_mindie_sd(
                x1, x2, bias=None, offset_w=None
            )
        
        compiled_func = compile(bmmv3duo_base_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

        # 测试带 bias 场景
        def bmmv3duo_bias_func():
            return batchmatmulv3duo_mindie_sd(
                x1, x2, bias=bias, offset_w=None
            )
        
        compiled_func = compile(bmmv3duo_bias_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (batch_size, m, p))

    def test_matmulv2_mindie_sd(self):
        """测试 matmulv2_mindie_sd 算子 Fake 实现"""
        # 构造测试数据（2D 张量）
        m, n, p = 16, 32, 64
        input_x1 = torch.randn(m, n, device=self.device)
        input_x2 = torch.randn(n, p, device=self.device)
        bias = torch.randn(m, p, device=self.device)

        # 测试基础场景（无转置、带 bias）
        def matmulv2_base_func():
            return matmulv2_mindie_sd(
                input_x1, input_x2, bias=bias, offset_w=None,
                transpose_x1=False, transpose_x2=False, offset_x=0
            )
        
        compiled_func = compile(matmulv2_base_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (m, p))

        # 测试转置场景（维度匹配）
        input_x1_trans = torch.randn(m, n, device=self.device)
        input_x2_trans = torch.randn(m, p, device=self.device)
        def matmulv2_trans_func():
            return matmulv2_mindie_sd(
                input_x1_trans, input_x2_trans, bias=None, offset_w=None,
                transpose_x1=True, transpose_x2=False, offset_x=0
            )
        
        compiled_func = compile(matmulv2_trans_func, backend=self.backend)
        output = compiled_func()
        self.assertEqual(output.shape, (n, p))

if __name__ == '__main__':
    unittest.main(verbosity=2)
    

    
    
