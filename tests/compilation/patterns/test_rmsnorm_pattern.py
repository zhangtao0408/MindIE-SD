import re
import unittest
import time

import torch
import torch.nn.functional as F

from mindiesd.compilation import MindieSDBackend


class RMSNormPatternModelFunctional(torch.nn.Module):
    """基于 torch.nn.functional.rms_norm 的实现，贴近真实模型调用路径。"""

    def __init__(self, hidden_size: int = 128, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # 这里把 weight 作为 forward 的第二个参数，确保与 RMSNormPattern.inputs 的入参顺序一致
        return F.rms_norm(hidden_states, normalized_shape=(self.hidden_size,), weight=weight, eps=self.eps)


class RMSNormPatternModelManual(torch.nn.Module):
    """按 RMSNormPattern.pattern 里描述的计算顺序手写，尽量保证能命中 pattern。"""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.eps)
        hidden_states = hidden_states * weight
        return hidden_states.to(input_dtype)


class TestRMSNormCompilationCase(unittest.TestCase):
    def _run_test_and_measure_time(self, model, x, weight):
        compiled_model = torch.compile(model, backend=MindieSDBackend())

        t1 = time.perf_counter()
        output_compiled = compiled_model(x, weight)
        t2 = time.perf_counter()

        output_original = model(x, weight)
        t3 = time.perf_counter()

        # 验证输出一致性（bf16 上用 cosine similarity 更稳）
        output_compiled = output_compiled.reshape(1, -1).to(torch.float32)
        output_original = output_original.reshape(1, -1).to(torch.float32)
        self.assertGreater(
            torch.cosine_similarity(output_compiled, output_original)[0],
            2**-7,
            msg="模式替换后输出不一致！",
        )

        # 验证编译期首次执行耗时明显大于原始 eager（主要用于避免测错基准）
        self.assertLess(t3 - t2, t2 - t1, msg="函数耗时超过预期阈值")

    def test_rmsnorm_pattern_functional(self):
        model = RMSNormPatternModelFunctional(hidden_size=128, eps=1e-6)
        x = torch.randn(1, 4096, 24, 128, dtype=torch.bfloat16, device="npu")
        weight = torch.randn(128, dtype=torch.bfloat16, device="npu")
        self._run_test_and_measure_time(model, x, weight)

    def test_rmsnorm_pattern_manual(self):
        model = RMSNormPatternModelManual(eps=1e-6)
        x = torch.randn(1, 4096, 24, 128, dtype=torch.bfloat16, device="npu")
        weight = torch.randn(128, dtype=torch.bfloat16, device="npu")
        self._run_test_and_measure_time(model, x, weight)


if __name__ == "__main__":
    unittest.main()
