#!/usr/bin/env python
# coding=utf-8

import torch
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_rope_op():
    """测试rope_mindie_sd算子的包装和register_fake实现"""
    print("Testing rope_mindie_sd operator...")
    
    try:
        # 导入自定义算子
        from mindiesd import _custom_ops as ops
        print("Successfully imported _custom_ops module")
        
        # 创建测试输入
        batch_size, seq_len, dim = 2, 4, 8
        x = torch.randn(batch_size, seq_len, dim)
        rope = torch.randn(seq_len, dim)
        
        # 测试原始调用（如果库可用）
        try:
            output = ops.rope_mindie_sd(x, rope, True)  # rotated_half=True
            print("Original rope_mindie_sd call succeeded")
        except Exception as e:
            print(f"Original rope_mindie_sd call failed (might be expected if library not available): {e}")
        
        # 测试torch.compile的兼容性
        try:
            # 定义一个简单的函数使用rope算子
            def rope_function(x, rope):
                return ops.rope_mindie_sd(x, rope, True)
            
            # 尝试编译函数 - 这应该会使用我们的register_fake实现
            compiled_fn = torch.compile(rope_function, fullgraph=True, backend="inductor")
            print("Successfully compiled rope_function")
            
            # 即使库不可用，编译后的函数也应该能运行（使用fake实现）
            compiled_output = compiled_fn(x, rope)
            print("Compiled rope_function executed successfully")
            print(f"Output shape: {compiled_output.shape}")
            
        except Exception as e:
            print(f"Torch compile test failed: {e}")
            import traceback
            traceback.print_exc()
            
    except Exception as e:
        print(f"Error in test_rope_op: {e}")
        import traceback
        traceback.print_exc()

def test_batchmatmul_op():
    """测试batchmatmulv2_mindie_sd算子的包装"""
    print("\nTesting batchmatmulv2_mindie_sd operator...")
    
    try:
        from mindiesd import _custom_ops as ops
        
        # 创建测试输入
        x1 = torch.randn(2, 3, 4)
        x2 = torch.randn(2, 4, 5)
        
        # 测试torch.compile的兼容性
        try:
            def matmul_function(x1, x2):
                return ops.batchmatmulv2_mindie_sd(x1, x2, False, False)
            
            compiled_fn = torch.compile(matmul_function, fullgraph=True, backend="inductor")
            print("Successfully compiled batchmatmul function")
            
            compiled_output = compiled_fn(x1, x2)
            print("Compiled batchmatmul function executed successfully")
            print(f"Output shape: {compiled_output.shape}")
            
            # 验证结果是否与PyTorch原生matmul一致
            torch_output = torch.matmul(x1, x2)
            if torch.allclose(compiled_output, torch_output, atol=1e-6):
                print("Output matches PyTorch native matmul!")
            else:
                print("Warning: Output differs from PyTorch native matmul")
                
        except Exception as e:
            print(f"Batchmatmul compile test failed: {e}")
            
    except Exception as e:
        print(f"Error in test_batchmatmul_op: {e}")

if __name__ == "__main__":
    print("Testing MindIE-SD custom ops with register_fake support...")
    print(f"PyTorch version: {torch.__version__}")
    
    test_rope_op()
    test_batchmatmul_op()
    
    print("\nTests completed!")
