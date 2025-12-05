import torch
from ..passes.register_pattern_to_pass import PatternBase

try:
    if hasattr(torch, "is_npu_available"):
        npu_available = torch.is_npu_available()
    else:
        import torch_npu
        npu_available = torch_npu.is_available()
    if npu_available:
        import mindiesd
except:
    pass


class RMSNormPattern(PatternBase):
    @staticmethod
    def inputs():
        hidden_states = torch.empty(1, 1, dtype=torch.bfloat16, device="meta")
        weight = torch.empty(1, dtype=torch.bfloat16, device="meta")
        return [hidden_states, weight]

    @staticmethod
    def pattern(query, dim_head):
        def func(query, dim_head):
            norm_q = torch.nn.RMSNorm(dim_head, eps=1e-6)
            return norm_q(query)
        return func(query, dim_head)

    @staticmethod
    def replacement(query, dim_head):
        def func(query, dim_head):
            norm_q = mindiesd.RMSNorm(dim_head, eps=1e-6)
            return norm_q(query)
        return func(query, dim_head)
