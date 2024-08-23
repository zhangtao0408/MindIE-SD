import sys
import unittest
import torch
import torch_npu
sys.path.append("../../mindiesd")
from models.stdit import STDiT3Block
from models.compile import compile
from models.compile_config import ModelCompileConfig

class TestDiTBlock(unittest.TestCase):
    def test_dit_block(self):
        dit = STDiT3Block(1280, 16, enable_flash_attn=True, enable_npu=True)
        cfg = ModelCompileConfig()
        dit = compile(dit, cfg)
        torch_npu.npu.set_device(0)
        dit.to("npu")
        input_x = torch.randn([2, 4096, 1280], dtype=torch.float32)
        input_y = torch.randn([2, 240, 1280], dtype=torch.float32)
        input_t = torch.randn([2, 1280 * 6], dtype=torch.float32)
        result = dit(input_x.to("npu"), input_y.to("npu"), input_t.to("npu"), T=16, S=24)

    def test_dit_block_from_pretrained(self):
        dit = STDiT3Block(1280, 16, enable_flash_attn=True, enable_npu=True)
        cfg = ModelCompileConfig()
        dit = compile(dit, cfg)
        torch_npu.npu.set_device(0)
        dit.to("npu")
        input_x = torch.randn([2, 4096, 1280], dtype=torch.float32)
        input_y = torch.randn([2, 240, 1280], dtype=torch.float32)
        input_t = torch.randn([2, 1280 * 6], dtype=torch.float32)
        result = dit(input_x.to("npu"), input_y.to("npu"), input_t.to("npu"), T=16, S=24)

if __name__ == '__main__':
    unittest.main()