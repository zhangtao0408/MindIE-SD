import torch
from ..passes.register_pattern_to_pass import PatternBase

try:
    if hasattr(torch.npu, "is_available"):
        npu_available = torch.npu.is_available()
    if npu_available:
        import torch_npu
        import mindiesd
except:
    pass


class RMSNormPattern(PatternBase):
    @staticmethod
    def inputs():
        hidden_states = torch.empty(2, 2, dtype=torch.bfloat16, device="meta")
        weight = torch.empty(2, dtype=torch.bfloat16, device="meta")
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
