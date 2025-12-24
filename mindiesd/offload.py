#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import torch


def enable_offload(model, mudules, mudules_on_npu_nums=2):
    """
    启用 DiT 模型层级的显存换入换出（offload）机制。

    该函数通过将暂时不使用的层卸载到 CPU，并在需要时异步拷贝回 NPU，
    从而显著降低 NPU 显存峰值，支持更大模型或更长序列的推理。

    Args:
        model (torch.nn.Module): 需要启用 offload 的目标模型。
        mudules (List[torch.nn.Module]): 模型中按顺序排列的 mudules 列表，
            通常对应 Transformer 的各层。
        mudules_on_npu_nums (int, optional): 始终保留在 NPU 上的 block 数量。
            其余 block 的权重将在 CPU 与 NPU 之间动态换入换出。默认值为 2。

    Returns:
        None: 该函数为原地修改，不返回任何值。

    Raises:
        RuntimeError: 当 NPU 相关资源初始化失败时抛出。
    
    Note:
        1. 该函数会注册两个 hook：
           - 前向预 Hook：在 module 前向计算前，将其后续 module 的权重从 CPU 异步拷贝到 NPU。
           - 前向 Hook：在 module 前向计算后，将其权重从 NPU 卸载（resize 为 0）以释放显存。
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
        ...     def __init__(self, num_mudules=12, dim=768):
        ...         super().__init__()
        ...         self.mudules = nn.ModuleList([SimpleDiTBlock(dim) for _ in range(num_mudules)])
        ...     def forward(self, x):
        ...         for block in self.mudules:
        ...             x = block(x)
        ...         return x
        >>>
        >>> # 创建模型实例
        >>> model = SimpleDiT(num_mudules=12, dim=768)
        >>>
        >>> # 启用 offload 机制
        >>> enable_offload(model, model.mudules, mudules_on_npu_nums=2)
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
    model.block_on_npu_nums = mudules_on_npu_nums
    model.event = []
    model.mudules = mudules
    for i, mudules in enumerate(model.mudules):
        mudule.index = i
        model.event.append(torch.npu.Event())


    def parameter_to_device_hook(module, _input):
        to_device_index = module.index + model.block_on_npu_nums
        forward_event = torch.npu.Event()
        forward_event.record()
        if to_device_index < len(model.mudules):
            with torch.npu.stream(model.h2d_stream):
                model.h2d_stream.wait_event(forward_event)
                
                for _, p in model.mudules[to_device_index].named_parameters():
                    p.data.untyped_storage().resize_(p.storage_size)
                    if p.is_slice_tensor:
                        p.data.copy_(p.p_cpu, non_blocking=True)
                    else:
                        p.data.untyped_storage().copy_(p.p_cpu.untyped_storage(), non_blocking=True)
                
                for _, p in model.mudules[to_device_index].named_buffers():
                    p.data.untyped_storage().resize_(p.storage_size)
                    if p.is_slice_tensor:
                        p.data.copy_(p.p_cpu, non_blocking=True)
                    else:
                        p.data.untyped_storage().copy_(p.p_cpu.untyped_storage(), non_blocking=True)
                
                model.event[to_device_index].record()
        torch.npu.current_stream().wait_event(model.event[module.index])


    def parameter_to_resize_hook(module, _input, _output):
        to_device_index = module.index
        if to_device_index >= model.block_on_npu_nums:
            forward_event = torch.npu.Event()
            with torch.npu.stream(model.d2h_stream):
                model.d2h_stream.wait_event(forward_event)
                
                for _, p in module.named_parameters():
                    p.data.untyped_storage().resize_(0)
                
                for _, p in module.named_buffers():
                    p.data.untyped_storage().resize_(0)
        torch.npu.current_stream().wait_stream(model.d2h_stream)

    with torch.npu.stream(model.h2d_stream):
        for i, mudule in enumerate(model.mudules):
            mudule.to("npu")
            if i >= model.block_on_npu_nums:
                for _, p in mudule.named_parameters():
                    p_cpu = torch.empty(p.data.shape, dtype=p.dtype, pin_memory=True, device="cpu")
                    setattr(p, "p_cpu", p_cpu)

                    is_slice_tensor = p.data.untyped_storage().size() != p.data.numel()
                    storage_size = p.data.untyped_storage().size()
                    
                    if is_slice_tensor:
                        p.p_cpu.copy_(p.data, non_blocking=True)
                    else:
                        p.p_cpu.untyped_storage().copy_(p.data.untyped_storage(), non_blocking=True)
                    
                    setattr(p, "storage_size", storage_size)
                    setattr(p, "is_slice_tensor", is_slice_tensor)
                    
                    p.data.untyped_storage().resize_(0)
                
                for _, p in mudule.named_buffers():
                    p_cpu = torch.empty(p.data.shape, dtype=p.dtype, pin_memory=True, device="cpu")
                    setattr(p, "p_cpu", p_cpu)

                    is_slice_tensor = p.data.untyped_storage().size() != p.data.numel()
                    storage_size = p.data.untyped_storage().size()
                    
                    if is_slice_tensor:
                        p.p_cpu.copy_(p.data, non_blocking=True)
                    else:
                        p.p_cpu.untyped_storage().copy_(p.data.untyped_storage(), non_blocking=True)
                    
                    setattr(p, "storage_size", storage_size)
                    setattr(p, "is_slice_tensor", is_slice_tensor)
                    
                    p.data.untyped_storage().resize_(0)
    torch.npu.current_stream().wait_stream(model.h2d_stream)

    for mudule_idx, mudule in enumerate(model.mudules):
        mudule.register_forward_pre_hook(parameter_to_device_hook)
        if mudule_idx >= model.block_on_npu_nums:
            mudule.register_forward_hook(parameter_to_resize_hook)