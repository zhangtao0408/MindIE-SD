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

import torch


def parameter_to_device_hook(self, module, input):
        to_device_index = module.index + self.block_on_npu_nums
        forward_event = torch.npu.Event()
        forward_event.record()
        if to_device_index < len(self.blocks):
            # print("to_device_index", to_device_index)
            with torch.npu.stream(self.h2d_stream):
                self.h2d_stream.wait_event(forward_event)  # 等待前面推理结束开始拷贝
                
                for name, p in self.blocks[to_device_index].named_parameters():
                    # if "img" in name and "norm" not in name and "scale" not in name and "bias" not in name:  # 只对img部分做异步拷贝
                        p.data.untyped_storage().resize_(p.storage_size)
                        
                        # print(f"{dist.get_rank()}, loading tensor named_parameters {name}, {p.storage_size}")
                        if p.is_slice_tensor:
                            p.data.copy_(p.p_cpu, non_blocking=True)
                        else:
                            p.data.untyped_storage().copy_(p.p_cpu.untyped_storage(), non_blocking=True)
                
                for name, p in self.blocks[to_device_index].named_buffers():
                    # if "img" in name and "norm" not in name and "scale" not in name and "bias" not in name:  # 只对img部分做异步拷贝
                        p.data.untyped_storage().resize_(p.storage_size)
                        # print(f"{dist.get_rank()}, loading tensor named_buffers {name}, {p.storage_size}")
                        if p.is_slice_tensor:
                            p.data.copy_(p.p_cpu, non_blocking=True)
                        else:
                            p.data.untyped_storage().copy_(p.p_cpu.untyped_storage(), non_blocking=True)
                self.event[to_device_index].record()
        torch.npu.current_stream().wait_event(self.event[module.index])
    
def parameter_to_resize_hook(self, module, input, output):
    to_device_index = module.index
    if to_device_index >= self.block_on_npu_nums:
        forward_event = torch.npu.Event()
        with torch.npu.stream(self.d2h_stream):
            self.d2h_stream.wait_event(forward_event)  # 等待前面推理结束开始卸载
            
            for name, p in module.named_parameters():
                # if "img" in name and "norm" not in name and "scale" not in name and "bias" not in name:
                    p.data.untyped_storage().resize_(0)  # npu拷贝到cpu
            
            for name, p in module.named_buffers():
                # if "img" in name and "norm" not in name and "scale" not in name and "bias" not in name:
                    p.data.untyped_storage().resize_(0)  # npu拷贝到cpu
    torch.npu.current_stream().wait_stream(self.d2h_stream)

def enable_dit_offload(model, blocks, block_on_npu_nums=2):
    """
    启用 DiT 模型层级的显存换入换出（offload）机制。

    该函数通过将暂时不使用的层卸载到 CPU，并在需要时异步拷贝回 NPU，
    从而显著降低 NPU 显存峰值，支持更大模型或更长序列的推理。

    Args:
        model (torch.nn.Module): 需要启用 offload 的目标模型。
        blocks (List[torch.nn.Module]): 模型中按顺序排列的 block 列表，
            通常对应 Transformer 的各层。
        block_on_npu_nums (int, optional): 始终保留在 NPU 上的 block 数量。
            其余 block 的权重将在 CPU 与 NPU 之间动态换入换出。默认值为 2。

    Returns:
        None: 该函数为原地修改，不返回任何值。

    Raises:
        RuntimeError: 当 NPU 相关资源初始化失败时抛出。
    
    Note:
        1. 该函数会注册两个 hook：
           - `parameter_to_device_hook`: 在 block 前向计算前，将其后续 block
             的权重从 CPU 异步拷贝到 NPU。
           - `parameter_to_resize_hook`: 在 block 前向计算后，将其权重从 NPU
             卸载（resize 为 0）以释放显存。
        2. 拷贝流 (`h2d_stream`, `d2h_stream`) 与计算流分离，实现拷贝与计算
           并行，降低延迟。

    Example:
        >>> import torch
        >>> import torch.nn as nn
        >>> from mindiesd.offload import enable_dit_offload
        >>>
        >>> # 定义一个简单的 DiT 模型
        >>> class SimpleDiTBlock(nn.Module):
        ...     def __init__(self, dim):
        ...         super().__init__()
        ...         self.norm = nn.LayerNorm(dim)
        ...         self.mlp = nn.Sequential(
        ...             nn.Linear(dim, dim * 4),
        ...             nn.GELU(),
        ...             nn.Linear(dim * 4, dim)
        ...         )
        ...     def forward(self, x):
        ...         return x + self.mlp(self.norm(x))
        >>>
        >>> class SimpleDiT(nn.Module):
        ...     def __init__(self, num_blocks=12, dim=768):
        ...         super().__init__()
        ...         self.blocks = nn.ModuleList([SimpleDiTBlock(dim) for _ in range(num_blocks)])
        ...     def forward(self, x):
        ...         for block in self.blocks:
        ...             x = block(x)
        ...         return x
        >>>
        >>> # 创建模型实例
        >>> model = SimpleDiT(num_blocks=12, dim=768)
        >>>
        >>> # 启用 offload 机制
        >>> enable_dit_offload(model, model.blocks, block_on_npu_nums=2)
        >>> model.to("npu")  # 将模型移动到 NPU
        >>>
        >>> # 准备输入数据
        >>> x = torch.randn(1, 16, 768).to("npu")  # (batch_size, seq_len, dim)
        >>>
        >>> # 执行推理
        >>> with torch.no_grad():
        ...     output = model(x)
        >>>
    """
    model.h2d_stream = torch.npu.Stream()
    model.d2h_stream = torch.npu.Stream()
    model.block_on_npu_nums = block_on_npu_nums  # 超参，用来记录出事保留多少个block
    model.event = []
    model.blocks = blocks
    for i in range(len(model.blocks)):
        model.blocks[i].index = i
        model.event.append(torch.npu.Event())

    with torch.npu.stream(model.h2d_stream):
        for blk_idx in range(len(model.blocks)):
            # 前n层直接全部转到npu上
            model.blocks[blk_idx].to("npu")
            if blk_idx >= model.block_on_npu_nums:
                # 后面的层，txt部分转npu，img部分转
                
                for name, p in model.blocks[blk_idx].named_parameters():
                        p_cpu = torch.empty(p.data.shape, dtype=p.dtype, pin_memory=True, device="cpu")
                        setattr(p, "p_cpu", p_cpu)  # 创建一个cpu的副本

                        is_slice_tensor = p.data.untyped_storage().size() != p.data.numel()  # 切片tensor处理
                        storage_size = p.data.untyped_storage().size()
                        if is_slice_tensor:
                            p.p_cpu.copy_(p.data, non_blocking=True)  # 拷贝内存到cpu，持久保存
                        else:
                            p.p_cpu.untyped_storage().copy_(p.data.untyped_storage(), non_blocking=True)
                        
                        setattr(p, "storage_size", storage_size)
                        setattr(p, "is_slice_tensor", is_slice_tensor)

                        p.data.untyped_storage().resize_(0)  # 清空内存块

                
                for name, p in model.blocks[blk_idx].named_buffers():
                        p_cpu = torch.empty(p.data.shape, dtype=p.dtype, pin_memory=True, device="cpu")
                        setattr(p, "p_cpu", p_cpu)  # 创建一个cpu的副本

                        is_slice_tensor = p.data.untyped_storage().size() != p.data.numel()  # 切片tensor处理
                        storage_size = p.data.untyped_storage().size()
                        if is_slice_tensor:
                            p.p_cpu.copy_(p.data, non_blocking=True)  # 拷贝内存到cpu，持久保存
                        else:
                            p.p_cpu.untyped_storage().copy_(p.data.untyped_storage(), non_blocking=True)
                        
                        setattr(p, "storage_size", storage_size)
                        setattr(p, "is_slice_tensor", is_slice_tensor)

                        p.data.untyped_storage().resize_(0)  # 清空内存块
    torch.npu.current_stream().wait_stream(model.h2d_stream)  # 等待拷贝结束

    for blk_idx in range(len(model.blocks)):
        model.blocks[blk_idx].register_forward_pre_hook(model.parameter_to_device_hook)  # 推理前执行模型拷贝
        if blk_idx >= model.block_on_npu_nums:
            model.blocks[blk_idx].register_forward_hook(model.parameter_to_resize_hook)  # 推理后执行模型权重卸载
