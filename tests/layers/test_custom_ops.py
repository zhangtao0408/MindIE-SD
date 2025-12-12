#!/usr/bin/env python
import unittest
import torch
from packaging.version import Version

from mindiesd.layers._custom_ops import (
    rope,
    laser_attention,
    laser_attention_preprocess,
    batch_matmul_v2,
    batch_matmul_v3,
    batch_matmul_v3_duo,
    matmul_v2
)

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from mindiesd.compilation import MindieSDBackend


class TestCustomOps(unittest.TestCase):
    
    def setUp(self):
        self.torch_version = Version(torch.__version__.split("+")[0])
        self.skip_compilation = self.torch_version < Version("2.8.0")
    
    def test_rope(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class RopeModel(torch.nn.Module):
            def forward(self, x, cos, sin, mode):
                return rope(x, cos, sin, mode)
        
        x = torch.randn(2, 64, 8, 16, dtype=torch.float32)
        cos = torch.randn(1, 64, 1, 16, dtype=torch.float32)
        sin = torch.randn(1, 64, 1, 16, dtype=torch.float32)
        mode = 0
        
        model = RopeModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(x, cos, sin, mode)
        output_compiled = compiled_model(x, cos, sin, mode)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_laser_attention(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class LaserAttentionModel(torch.nn.Module):
            def forward(self, query, key, value, dropout_prob, softmax_scale, causal, scale,
                        head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training):
                return laser_attention(
                    query, key, value, dropout_prob, softmax_scale, causal, scale,
                    head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training
                )[0]
        
        batch_size = 2
        seq_len = 64
        head_num = 8
        head_dim = 16
        
        query = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        key = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        value = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        dropout_prob = torch.tensor(0.0, dtype=torch.float32)
        softmax_scale = torch.tensor(1.0, dtype=torch.float32)
        causal = torch.tensor(0, dtype=torch.int32)
        scale = torch.tensor(1.0, dtype=torch.float32)
        layout = "BNSD"
        softmax_scale_val = 1.0
        pre_tokens = 0
        use_bf16 = 0
        is_training = False
        
        model = LaserAttentionModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(query, key, value, dropout_prob, softmax_scale, causal, scale,
                               head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training)
        output_compiled = compiled_model(query, key, value, dropout_prob, softmax_scale, causal, scale,
                                      head_num, layout, softmax_scale_val, pre_tokens, use_bf16, is_training)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_laser_attention_preprocess(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class LaserAttentionPreprocessModel(torch.nn.Module):
            def forward(self, query, key, value, align_len):
                return laser_attention_preprocess(query, key, value, align_len)
        
        batch_size = 2
        seq_len = 64
        head_num = 8
        head_dim = 16
        align_len = 32
        
        query = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        key = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        value = torch.randn(batch_size, seq_len, head_num, head_dim, dtype=torch.float32)
        
        model = LaserAttentionPreprocessModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(query, key, value, align_len)
        output_compiled = compiled_model(query, key, value, align_len)
        
        self.assertEqual(len(output_original), len(output_compiled))
        for orig, comp in zip(output_original, output_compiled):
            self.assertEqual(orig.shape, comp.shape)
            self.assertAlmostEqual(torch.sum(orig - comp).item(), 0.0, places=5)
    
    def test_batch_matmul_v2(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class BatchMatmulV2Model(torch.nn.Module):
            def forward(self, input_x1, input_x2, bias):
                return batch_matmul_v2(input_x1, input_x2, bias=bias)
        
        batch_size = 2
        m = 4
        k = 8
        n = 6
        
        input_x1 = torch.randn(batch_size, m, k, dtype=torch.float32)
        input_x2 = torch.randn(batch_size, k, n, dtype=torch.float32)
        bias = torch.randn(batch_size, m, n, dtype=torch.float32)
        
        model = BatchMatmulV2Model()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(input_x1, input_x2, bias)
        output_compiled = compiled_model(input_x1, input_x2, bias)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_batch_matmul_v3(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class BatchMatmulV3Model(torch.nn.Module):
            def forward(self, x1, x2, bias):
                return batch_matmul_v3(x1, x2, bias=bias, enable_hf32=False)
        
        batch_size = 2
        m = 4
        k = 8
        n = 6
        
        x1 = torch.randn(batch_size, m, k, dtype=torch.float32)
        x2 = torch.randn(batch_size, k, n, dtype=torch.float32)
        bias = torch.randn(batch_size, m, n, dtype=torch.float32)
        
        model = BatchMatmulV3Model()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(x1, x2, bias)
        output_compiled = compiled_model(x1, x2, bias)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_batch_matmul_v3_duo(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class BatchMatmulV3DuoModel(torch.nn.Module):
            def forward(self, x1, x2):
                return batch_matmul_v3_duo(x1, x2)
        
        batch_size = 2
        m = 4
        k = 8
        n = 6
        
        x1 = torch.randn(batch_size, m, k, dtype=torch.float32)
        x2 = torch.randn(batch_size, k, n, dtype=torch.float32)
        
        model = BatchMatmulV3DuoModel()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(x1, x2)
        output_compiled = compiled_model(x1, x2)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_matmul_v2(self):
        if self.skip_compilation:
            self.skipTest(f"Torch version {self.torch_version} < 2.8.0, skipping compilation test")
        
        class MatmulV2Model(torch.nn.Module):
            def forward(self, input_x1, input_x2, bias):
                return matmul_v2(input_x1, input_x2, bias=bias)
        
        m = 4
        k = 8
        n = 6
        
        input_x1 = torch.randn(m, k, dtype=torch.float32)
        input_x2 = torch.randn(k, n, dtype=torch.float32)
        bias = torch.randn(m, n, dtype=torch.float32)
        
        model = MatmulV2Model()
        compiled_model = torch.compile(model, backend=MindieSDBackend())
        
        output_original = model(input_x1, input_x2, bias)
        output_compiled = compiled_model(input_x1, input_x2, bias)
        
        self.assertEqual(output_original.shape, output_compiled.shape)
        self.assertAlmostEqual(torch.sum(output_original - output_compiled).item(), 0.0, places=5)
    
    def test_rope_basic_functionality(self):
        x = torch.randn(2, 64, 8, 16, dtype=torch.float32)
        cos = torch.randn(1, 64, 1, 16, dtype=torch.float32)
        sin = torch.randn(1, 64, 1, 16, dtype=torch.float32)
        mode = 0
        
        output = rope(x, cos, sin, mode)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(output.dtype, x.dtype)
    
    def test_rope_different_dtypes(self):
        dtypes = [torch.float16, torch.float32, torch.bfloat16]
        
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                x = torch.randn(2, 64, 8, 16, dtype=dtype)
                cos = torch.randn(1, 64, 1, 16, dtype=dtype)
                sin = torch.randn(1, 64, 1, 16, dtype=dtype)
                mode = 0
                
                output = rope(x, cos, sin, mode)
                self.assertEqual(output.dtype, dtype)
    
    def test_batch_matmul_v2_with_adj_flags(self):
        batch_size = 2
        m = 4
        k = 8
        n = 6
        
        input_x1 = torch.randn(batch_size, m, k, dtype=torch.float32)
        input_x2 = torch.randn(batch_size, k, n, dtype=torch.float32)
        
        test_cases = [(False, False), (True, False), (False, True), (True, True)]
        
        for adj_x1, adj_x2 in test_cases:
            with self.subTest(adj_x1=adj_x1, adj_x2=adj_x2):
                output = batch_matmul_v2(input_x1, input_x2, adj_x1=adj_x1, adj_x2=adj_x2)
                
                expected_m = k if adj_x1 else m
                expected_n = k if adj_x2 else n
                self.assertEqual(output.shape, (batch_size, expected_m, expected_n))


if __name__ == '__main__':
    unittest.main()