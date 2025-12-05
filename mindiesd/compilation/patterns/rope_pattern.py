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


class RopeRattern(PatternBase):
    @staticmethod
    def inputs():
        x = torch.empty(2,2,2,2, dtype=torch.bfloat16, device='meta')
        cos = torch.empty(1,2,1,2, dtype=torch.bfloat16, device='meta')
        sin = torch.empty(1,2,1,2, dtype=torch.bfloat16, device='meta')
        return [x, cos, sin]

    @staticmethod
    def pattern(x, cos, sin):
        def func(x, cos, sin):
            x_in = x.to(cos.dtype)
            x_real, x_img = x_in.reshape(*x_in.shape[:-1], -1, -2).unbind(-1)
            x_rotated = torch.stack([-x_img, x_real], dim=-1)
            x_out = x_in * cos + x_rotated * sin
            return x_out
        return func(x, cos, sin)

    @staticmethod
    def replacements(x, cos, sin):
        def func(x, cos, sin):
            norm_q = mindised.rotary_position_embedding(x, cos, sin, rotated_mode="rotated_interleaved",
                                                        head_first = False, fused = True)
            return norm_q
        return func(x, cos, sin)