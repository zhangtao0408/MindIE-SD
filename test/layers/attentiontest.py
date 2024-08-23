#!/usr/bin/env python3
# coding=utf-8

"""
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
Description: python test test.
Author: MindIE SD
Create: 2024
History: NA
"""
import sys
import unittest
import torch
from open_sora import blocks
sys.path.append("../../mindiesd")
from layers.attention import Attention, MultiHeadCrossAttention
from utils import torch_compile


def load_attn_weights_from_dict(attn, state_dict):
    with torch.no_grad():
        for name, param in attn.named_parameters():
            if 'qkv.weight' in name:
                print(state_dict['qkv.weight'].dtype)
                param.copy_(state_dict['qkv.weight'])
            if 'qkv.bias' in name:
                print(state_dict['qkv.bias'].dtype)
                param.copy_(state_dict['qkv.bias'])
            if 'proj.weight' in name:
                param.copy_(state_dict['proj.weight'])
            if 'proj.bias' in name:
                param.copy_(state_dict['proj.bias'])


def load_cross_attn_weights_from_dict(attn, state_dict):
    with torch.no_grad():
        for name, param in attn.named_parameters():
            if 'q_linear.weight' in name:
                param.copy_(state_dict['q_linear.weight'])
            if 'q_linear.bias' in name:
                param.copy_(state_dict['q_linear.bias'])
            if 'kv_linear.weight' in name:
                param.copy_(state_dict['kv_linear.weight'])
            if 'kv_linear.bias' in name:
                param.copy_(state_dict['kv_linear.bias'])
            if 'proj.weight' in name:
                param.copy_(state_dict['proj.weight'])
            if 'proj.bias' in name:
                param.copy_(state_dict['proj.bias'])


class TestAttention(unittest.TestCase):
    @unittest.skip("跳过这个测试方法")
    def test_attention(self):
        import mindietorch
        torch.manual_seed(1234)
        attn_input = torch.randn([2, 1024, 1280], dtype=torch.float32)
        open_sora_attn = blocks.Attention(1280, num_heads=16, qkv_bias=True)
        mindiesd_attn = Attention(1280, num_heads=16, qkv_bias=True)
        load_attn_weights_from_dict(mindiesd_attn, open_sora_attn.state_dict())

        cpu_result = mindiesd_attn.forward(attn_input)
        open_sora_result = open_sora_attn.forward(attn_input)
        
        mindietorch.set_device(0)
        compile_options = {
            'inputs': [mindietorch.Input((2, 1024, 1280), dtype=torch.float32)],
            'precision_policy': mindietorch.PrecisionPolicy.FP16,
            'soc_version': "Ascend310P3",
        }
        compile_model = torch_compile(mindiesd_attn, [attn_input], compile_options)
        sd_result = compile_model(attn_input.to("npu:0")).to("cpu")
        print(sd_result)
        sd_cpu_cosins = torch.cosine_similarity(sd_result.reshape((1, -1)), cpu_result.reshape((1, -1)))
        print("Compire sd npu result with sd cpu result: cosins : ", sd_cpu_cosins[0])
        self.assertTrue(sd_cpu_cosins[0] > 0.99)
        sd_opensora_cosins = torch.cosine_similarity(sd_result.reshape((1, -1)), open_sora_result.reshape((1, -1)))
        print("Compire sd npu result with open-sora cpu result: cosins : ", sd_opensora_cosins[0])
        self.assertTrue(sd_opensora_cosins[0] > 0.99)
    
    def test_attention_npu(self):
        import torch_npu
        torch_npu.npu.set_device(0)
        torch.manual_seed(1234)
        attn_input = torch.randn([2, 1024, 1280], dtype=torch.float32)
        open_sora_attn = blocks.Attention(1280, num_heads=16, qkv_bias=True)
        mindiesd_attn = Attention(1280, num_heads=16, qkv_bias=True, enable_flash_attn=True, enable_npu=True)
        # load_attn_weights_from_dict(mindiesd_attn, open_sora_attn.state_dict())

        open_sora_result = open_sora_attn.forward(attn_input)
        
        mindiesd_attn.to("npu")
        sd_result = mindiesd_attn(attn_input.to(torch.float).to("npu:0")).to("cpu")

        sd_opensora_cosins = torch.cosine_similarity(sd_result.reshape((1, -1)), open_sora_result.reshape((1, -1)))
        print("Compire sd npu result with open-sora cpu result: cosins : ", sd_opensora_cosins[0])
        self.assertTrue(sd_opensora_cosins[0] > 0.99)

    @unittest.skip("跳过这个测试方法")
    def test_mutil_head_cross_attention(self):
        import mindietorch
        torch.manual_seed(0)
        attn_input = torch.randn([2, 1024, 1280], dtype=torch.float32)
        cond_input = torch.randn([2, 240, 1280], dtype=torch.float32)

        # open_sora_attn = blocks.MultiHeadCrossAttention(1280, num_heads=16)
        mindiesd_attn = MultiHeadCrossAttention(1280, num_heads=16)

        # load_cross_attn_weights_from_dict(mindiesd_attn, open_sora_attn.state_dict())
        cpu_result = mindiesd_attn.forward(attn_input, cond_input)
        # open_sora_result = open_sora_attn.forward(attn_input, cond_input)
        
        mindietorch.set_device(0)
        compile_options = {
            'inputs': [mindietorch.Input((2, 1024, 1280), dtype=torch.float32),
                       mindietorch.Input((2, 240, 1280), dtype=torch.float32),],
            'precision_policy': mindietorch.PrecisionPolicy.FP16,
            'soc_version': "Ascend310P3",
        }
        model = torch_compile(mindiesd_attn, [attn_input, cond_input], compile_options)
        sd_result = model(attn_input.to("npu:0"), cond_input.to("npu:0"))
        print(sd_result[1].to("cpu"), sd_result[2].to("cpu"))
        print("====================================================")
        print(cpu_result[1], cpu_result[2])
        sd_cpu_cosins = torch.cosine_similarity(sd_result[0].to("cpu").reshape((1, -1)), cpu_result[0].reshape((1, -1)))
        print("Compire sd npu result with sd cpu result: cosins : ", sd_cpu_cosins[0])
        self.assertTrue(sd_cpu_cosins[0] > 0.99)
        # sd_opensora_cosins = torch.cosine_similarity(sd_result.reshape((1, -1)), open_sora_result.reshape((1, -1)))
        # print("Compire sd npu result with open-sora cpu result: cosins : ", sd_opensora_cosins[0])
        # self.assertTrue(sd_opensora_cosins[0] > 0.99)


if __name__ == '__main__':
    unittest.main()