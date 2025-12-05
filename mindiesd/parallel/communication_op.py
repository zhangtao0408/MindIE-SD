import torch
import torch.distributed as dist


def _gather(inputs, dim=-1, group=None):
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return inputs

    # all gather
    inputs = inputs.contiguous()
    tensor_list = [torch.empty_like(inputs) for _ in range(world_size)]
    dist.all_gather(tensor_list, inputs, group=group)

    output = torch.cat(tensor_list, dim=dim).contiguous()

    return output


def _split(inputs, dim=-1, group=None):
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return inputs

    # Split along dimension.
    dim_size = inputs.size(dim)
    assert dim_size % world_size == 0, (
        f"The dimension to split ({dim_size}) is not a multiple of world size ({world_size}), "
        f"cannot split tensor evenly"
    )

    tensor_list = torch.split(inputs, dim_size // world_size, dim=dim)
    rank = dist.get_rank(group)
    output = tensor_list[rank].contiguous()

    return output


#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0  
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import torch.distributed as dist
import torch_npu
from functools import reduce
import functools
import os
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F
import torch_npu
from einops import rearrange
from diffusers.models.attention_processor import Attention
from .unet import prepare_causal_attention_mask, CausalConv3d, UNetMidBlockCausal3D, UpsampleCausal3D
from mindiesd.parallel.distributed.parallel_state import get_vae_parallel_mesh
from typing import Union

class Parallel_Vae():
    def __init__(self, local_rank=None, world_size=None, gather_rank=None):
        self.gather_rank = gather_rank
        self.local_rank = local_rank
        self.world_size = world_size or dist.get_world_size()
        self.rank = dist.get_rank()
        self.last = (self.world_size - 1) == self.rank
        self.warm_stage = True
        self.all_policy = [None] * self.world_size
        self.policy = None
        self.tiling_num = 0
        self.cache_result = []
        self.init_decoder_decode()
        self.init_vae_decode()

    def init_decoder_decode(self):
        self.record_shape = {}
        self.first = True
        self.count = -1
    
    def decoder_decode(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.warm_stage:
                self.tiling_num += 1
                result = func(*args, **kwargs)
                self.record_shape[self.tiling_num - 1] = result.shape
                return result
            elif self.first:
                self.count += 1
                if self.count == self.tiling_num - 1:
                    self.first = False
                if self.count in self.policy:
                    result = func(*args, **kwargs)
                    self.cache_result[self.count] = result
                return torch.empty(self.record_shape[self.count], device="meta")
            else:
                self.count += 1
                if self.count == self.tiling_num - 1:
                    self.first = True
                return self.cache_result[self.count]
        return wrapper
    
    def init_vae_decode(self):
        self.decode_warmup_stage = True
        self.device = None
        self.dtype = None
    
    def vae_decode(self, func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if self.decode_warmup_stage:
                self.decode_warmup_stage = False
                result = func(*args, **kwargs)
                if isinstance(result, tuple):
                    self.device = result[0].device
                    self.dtype = result[0].dtype
                else:
                    self.device = result.device
                    self.dtype = result.dtype
                self.generate_policy()
                self.init_cache_result()
                self.init_gather_shape()
                return result
            else:
                self.warm_stage = False
                self.count = -1
                func(*args, **kwargs)
                self.count = -1
                self.gather_result()
                return func(*args, **kwargs)
        return wrapper
    
    def gather_result(self):
        gather_list = [torch.empty(self.gather_shape[i], device=self.device, dtype=self.dtype)
                       for i in range(self.world_size)]
        rank_cache_list = [None] * len(self.policy)
        for i, tile_idx in enumerate(self.policy):
            rank_cache_list[i] = self.cache_result[tile_idx].view(-1)
        gather_tensor = torch.cat(rank_cache_list)
        dist.all_gather(gather_list, gather_tensor)

        for i in range(self.world_size):
            for j, tile_idx in enumerate(self.all_policy[i]):
                idx_start = self.split_shape[i][j]
                idx_end = self.split_shape[i][j+1]
                self.cache_result[tile_idx] = gather_list[i][idx_start:idx_end].view(self.record_shape[tile_idx])
    
    def generate_policy(self):
        for i in range(self.world_size):
            self.all_policy[i] = set(list(range(i, self.tiling_num, self.world_size)))
        self.policy = self.all_policy[self.rank]
    
    def init_cache_result(self):
        self.cache_result = [None] * self.tiling_num
    
    def init_gather_shape(self):
        self.gather_shape = [0] * self.world_size
        self.split_shape = [[0] for _ in range(self.world_size)]
        for i in range(self.world_size):
            for tiling_idx in self.all_policy[i]:
                flattshape = torch.prod(torch.tensor(self.record_shape[tiling_idx]))
                self.gather_shape[i] += flattshape
                self.split_shape[i].append(flattshape)
            self.split_shape[i] = torch.cumsum(torch.tensor(self.split_shape[i]), dim=0)


def parallel_vae_tile(vae, decode, decoder_decode, local_rank=None):
    parallel_vae = Parallel_Vae(local_rank)

    decode_lst = decode.split(".")
    ori_decode = reduce(getattr, decode_lst, vae)
    decode_func = decode_lst.pop()
    ori_vae = reduce(getattr, decode_lst, vae)

    decoder_decode_lst = decoder_decode.split(".")
    ori_decoder_decode = reduce(getattr, decoder_decode_lst, vae)
    decoder_decode_func = decoder_decode_lst.pop()
    ori_vae_decoder = reduce(getattr, decoder_decode_lst, vae)

    new_decode = parallel_vae.vae_decode(ori_decode)
    new_decoder_decode = parallel_vae.decoder_decode(ori_decoder_decode)
    setattr(ori_vae, decode_func, new_decode)
    setattr(ori_vae_decoder, decoder_decode_func, new_decoder_decode)
    return vae, ori_decode, ori_decoder_decode


import torch
import torch_npu
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from functools import reduce
import functools

class Parallel_VAE_SP:
    def __init__(self, h_split=1, w_split=1, all_pp_group_ranks=None, **kwargs):
        """
        Initialize distributed parallel processing parameters
        
        Args:
            h_split (int): Number of splits along height dimension
            w_split (int): Number of splits along width dimension
            world_size (int): Total number of processes (default: current world size)
        """
        if all_pp_group_ranks is None:
            all_pp_group_ranks = [list(range(0, dist.get_world_size()))]
        all_pp_group_size = [ len(pp_group_ranks) for pp_group_ranks in all_pp_group_ranks]
        for s in all_pp_group_size:
            assert s == all_pp_group_size[0], ( f" every group size should be same")
             
        world_size = all_pp_group_size[0]  # Get total process count [[1]][[6]]
            
        # Validate world_size matches grid dimensions
        assert w_split * h_split == world_size, (
            f"world_size must be {w_split} * {h_split} = {w_split*h_split}, but got {world_size}"
        )

        # self.rank is the rank in current_pp_group
        self.rank = dist.get_rank(self.current_pp_group)  # Current process rank [[6]]
        self.world_size = dist.get_world_size(self.current_pp_group)
        self.w_split = w_split
        self.h_split = h_split
        
        # Calculate grid coordinates
        self.row_rank = self.rank // w_split  # Row index (0 to w_split-1) [[6]]
        self.col_rank = self.rank % w_split   # Column index (0 to h_split-1) [[6]]
        
        # Create communication groups
        self._create_group_by_row(h_split, w_split, all_pp_group_ranks)
        self._create_group_by_col(h_split, w_split, all_pp_group_ranks)
        self._row_col_to_global_rank()
        
        self.ori_conv3d = None

    # world a list of list
    def _creat_pp_group(self, all_pp_group_ranks=None):
        for pp_group_ranks in all_pp_group_ranks:
            group = dist.new_group(ranks=pp_group_ranks)
            if dist.get_rank() in pp_group_ranks:
                self.current_pp_group = group
                # current_pp_group_ranks is  the global rank of the current_pp_group
                # the reason of need it , is irend irecv need global rank
                self.current_pp_group_ranks = pp_group_ranks


    def _create_group_by_row(self, h_split, w_split, all_pp_group_ranks):
        """Create process groups for row-wise communication"""
        for pp_group_ranks in all_pp_group_ranks:
            for r in range(h_split):
                ranks_in_row = []
                for c in range(w_split):
                    global_rank = pp_group_ranks[r * w_split + c]
                    ranks_in_row.append(global_rank)
                    row_group = dist.new_group(ranks=ranks_in_row)
                    if r == self.row_rank and dist.get_rank() in pp_group_ranks:
                        self.row_group = row_group

    def _create_group_by_col(self, h_split, w_split, all_pp_group_ranks):
        """Create process groups for column-wise communication"""
        for pp_group_ranks in all_pp_group_ranks:
            for c in range(self.w_split):
                ranks_in_col = []
                for r in range(self.h_split):
                    global_rank = pp_group_ranks[r * self.w_split + c]
                    ranks_in_col.append(global_rank)
                    col_group = dist.new_group(ranks=ranks_in_col)
                    if c == self.col_rank and dist.get_rank() in pp_group_ranks:
                        self.col_group = col_group


    def _row_col_to_global_rank(self):
        # Create rank mappings for communication
        self.row_to_global_rank = {
            r: self.current_pp_group_ranks[
                r * self.w_split + self.col_rank
                ] 
            for r in range(self.h_split)
        }
        self.col_to_global_rank = {
            c: self.current_pp_group_ranks[
                self.row_rank * self.w_split + c 
                ]
            for c in range(self.w_split)
        }

    def __call__(self, x):
        """Split input tensor across last two dimensions"""
        x = x.chunk(self.w_split, dim=-1)[self.col_rank]
        x = x.chunk(self.h_split, dim=-2)[self.row_rank]
        return x

    def patch(self, x, return_lst = False):
        """
        Partition input tensor into grid blocks and record partition shapes
        
        Args:
            x (torch.Tensor): Input tensor with shape [b, c, t, h, w]
            
        Returns:
            torch.Tensor: Local partition tensor for current process
        """
        # Get input dimensions
        height, width = x.shape[-2:]
        
        # Calculate base partition dimensions
        base_patch_height = height // self.h_split
        base_patch_width = width // self.w_split
        remainder_height = height % self.h_split
        remainder_width = width % self.w_split
        
        # Generate partitions
        patches = []
        for r in range(self.h_split):
            for c in range(self.w_split):
                # Calculate current partition dimensions
                patch_height = base_patch_height + (1 if r < remainder_height else 0)
                patch_width = base_patch_width + (1 if c < remainder_width else 0)
                
                # Calculate partition boundaries
                start_h = r * base_patch_height + min(r, remainder_height)
                end_h = start_h + patch_height
                start_w = c * base_patch_width + min(c, remainder_width)
                end_w = start_w + patch_width
                
                # Extract partition
                patch = x[..., start_h:end_h, start_w:end_w]
                patches.append(patch.contiguous())
        
        # Get local partition
        local_patch = patches[self.rank]

        return patches if return_lst else local_patch

    def dispatch(self, local_patch):
        """
        Reconstruct full tensor through two-stage all-gather
        
        Args:
            local_patch (torch.Tensor): Local partition tensor
            
        Returns:
            torch.Tensor: Reconstructed full tensor
        """
        # First all-gather to collect partition shapes
        local_shape = torch.tensor(local_patch.shape[-2:], 
                                   device=local_patch.device, dtype=torch.int32)
        shape_list = [torch.empty(2, dtype=torch.int32, 
                     device=local_patch.device) for _ in range(self.world_size)]
        dist.all_gather(shape_list, local_shape, group=self.current_pp_group)
        
        all_shapes = [tuple(shape.tolist()) for shape in shape_list]
        
        # Calculate original dimensions
        total_h = 0
        total_w = 0
        row_heights = {}  # Track row heights
        col_widths = {}   # Track column widths
        
        for rank in range(self.world_size):
            r_rank = rank // self.w_split
            c_rank = rank % self.w_split
            h_part, w_part = all_shapes[rank]
            
            # Record first occurrence of row height
            if r_rank not in row_heights:
                row_heights[r_rank] = h_part
            # Record first occurrence of column width
            if c_rank not in col_widths:
                col_widths[c_rank] = w_part
                
        total_h = sum(row_heights.values())
        total_w = sum(col_widths.values())
        # TODO dispatch should be release to process the [B C W H]
        # Prepare buffers for data gathering
        batch_size, channels, time_steps = local_patch.shape[:3]

        gathered_data = [
            torch.empty(
                (batch_size * channels * time_steps * h_part * w_part,),
                device=local_patch.device,
                dtype=local_patch.dtype
            ) for h_part, w_part in all_shapes
        ]
        # 执行 all_gather，确保所有进程发送相同长度的一维数据（需保证 local_patch 展平后长度与 element_counts 一致）
        dist.all_gather(gathered_data, local_patch.view(-1).clone(), group=self.current_pp_group)

        # 将一维数据重新调整为目标形状
        for i, (h_part, w_part) in enumerate(all_shapes):
            gathered_data[i] = gathered_data[i].view(batch_size, channels, time_steps, h_part, w_part)

        # Reconstruct full tensor
        full_tensor = torch.empty(
            (batch_size, channels, time_steps, total_h, total_w),
            device=local_patch.device, 
            dtype=local_patch.dtype
        )
        
        current_row = 0
        for r in range(self.h_split):
            current_col = 0
            row_height = row_heights[r]
            for c in range(self.w_split):
                rank = r * self.w_split + c
                h_part, w_part = all_shapes[rank]
                
                # Place partition in correct position
                full_tensor[:, :, :, current_row:current_row+h_part, 
                            current_col:current_col+w_part] = gathered_data[rank]
                current_col += col_widths[c]
            current_row += row_height
            
        return full_tensor

    def exchange_columns(self, local_patch, pad=None):
        """
        Perform column-wise data exchange with adjacent processes
        
        Args:
            local_patch (torch.Tensor): Local partition tensor
            pad (bool): Whether to add zero-padding for edge processes
            
        Returns:
            torch.Tensor: Tensor with exchanged column data
        """
        send_ops = []
        recv_ops = []
        left_recv = None
        right_recv = None
        
        if self.w_split > 1:
            # Send/receive left column
            if self.col_rank > 0:
                prev_rank = self.col_to_global_rank[self.col_rank - 1]
                left_col = local_patch[..., :, :1].contiguous()
                left_recv = torch.empty_like(left_col)
                send_ops.append(dist.P2POp(dist.isend, left_col, prev_rank, group=self.row_group))
                recv_ops.append(dist.P2POp(dist.irecv, left_recv, prev_rank, group=self.row_group))
                
            # Send/receive right column
            if self.col_rank < self.w_split - 1:
                next_rank = self.col_to_global_rank[self.col_rank + 1]
                right_col = local_patch[..., :, -1:].contiguous()
                right_recv = torch.empty_like(right_col)
                send_ops.append(dist.P2POp(dist.isend, right_col, next_rank, group=self.row_group))
                recv_ops.append(dist.P2POp(dist.irecv, right_recv, next_rank, group=self.row_group))
                
            # Execute communication
            reqs = dist.batch_isend_irecv(send_ops + recv_ops)
            for req in reqs:
                req.wait()
                
        # Handle padding for edge cases
        if pad:
            left_pad = torch.zeros_like(local_patch[..., :, :1]) if self.col_rank == 0 else left_recv
            right_pad = torch.zeros_like(local_patch[..., :, -1:]) if self.col_rank == self.w_split - 1 else right_recv
            return torch.cat([left_pad, local_patch, right_pad], dim=-1).contiguous()
        else:
            if self.w_split > 1:
                if self.col_rank == 0:
                    return torch.cat([local_patch, right_recv], dim=-1).contiguous()
                elif self.col_rank == self.w_split - 1:
                    return torch.cat([left_recv, local_patch], dim=-1).contiguous()
                else:
                    return torch.cat([left_recv, local_patch, right_recv], dim=-1).contiguous()
            else:
                return local_patch

    def exchange_rows(self, local_patch, pad=None):
        """
        Perform row-wise data exchange with adjacent processes
        
        Args:
            local_patch (torch.Tensor): Local partition tensor
            pad (bool): Whether to add zero-padding for edge processes
            
        Returns:
            torch.Tensor: Tensor with exchanged row data
        """
        send_ops = []
        recv_ops = []
        top_recv = None
        bottom_recv = None
        
        if self.h_split > 1:
            # Send/receive top row
            if self.row_rank > 0:
                prev_rank = self.row_to_global_rank[self.row_rank - 1]
                top_row = local_patch[..., :1, :].contiguous()
                top_recv = torch.empty_like(top_row)
                send_ops.append(dist.P2POp(dist.isend, top_row, prev_rank, group=self.col_group))
                recv_ops.append(dist.P2POp(dist.irecv, top_recv, prev_rank, group=self.col_group))
                
            # Send/receive bottom row
            if self.row_rank < self.h_split - 1:
                next_rank = self.row_to_global_rank[self.row_rank + 1]
                bottom_row = local_patch[..., -1:, :].contiguous()
                bottom_recv = torch.empty_like(bottom_row)
                send_ops.append(dist.P2POp(dist.isend, bottom_row, next_rank, group=self.col_group))
                recv_ops.append(dist.P2POp(dist.irecv, bottom_recv, next_rank, group=self.col_group))
                
            # Execute communication
            reqs = dist.batch_isend_irecv(send_ops + recv_ops)
            for req in reqs:
                req.wait()
                
        # Handle padding for edge cases
        if pad:
            top_pad = torch.zeros_like(local_patch[..., :1, :]) if self.row_rank == 0 else top_recv
            bottom_pad = torch.zeros_like(local_patch[..., -1:, :]) if self.row_rank == self.h_split - 1 else bottom_recv
            return torch.cat([top_pad, local_patch, bottom_pad], dim=-2).contiguous()
        else:
            if self.h_split > 1:
                if self.row_rank == 0:
                    return torch.cat([local_patch, bottom_recv], dim=-2).contiguous()
                elif self.row_rank == self.h_split - 1:
                    return torch.cat([top_recv, local_patch], dim=-2).contiguous()
                else:
                    return torch.cat([top_recv, local_patch, bottom_recv], dim=-2).contiguous()
            else:
                return local_patch

    def wraps_f_conv3d(self, f_conv3d=F.conv3d):
        """
        Decorator to handle distributed 3D convolution with padding
        
        Args:
            f_conv3d: Original convolution function
            
        Returns:
            Wrapped convolution function with distributed padding handling
        """
        self.ori_conv3d = f_conv3d
        
        def wrapped_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            # Process padding parameters
            if isinstance(padding, int):
                padding = (padding, padding, padding)
            else:
                padding = tuple(padding)
                if len(padding) != 3:
                    raise ValueError("padding must be an int or a 3-element tuple")
                    
            # Validate parameters
            if padding[-1] not in {0, 1} or padding[-2] not in {0, 1}:
                raise NotImplementedError("Only support padding[1]/padding[2] as 0 or 1")
            if not all(s == 1 for s in (stride[-2:] if isinstance(stride, tuple) else (stride,))):
                raise NotImplementedError("Only support stride=1 for dim H, W")
            if not all(d == 1 for d in (dilation if isinstance(dilation, tuple) else (dilation,))):
                raise NotImplementedError("Only support dilation=1")

            # Validate kernel size and padding relationship [[3]][[6]]
            kernel_size = weight.shape[2:5]  # Get kernel dimensions (depth, height, width)
            if padding[1] * 2 + 1 != kernel_size[1] or padding[2] * 2 + 1 != kernel_size[2]:
                raise ValueError(
                    f"3D Convolution requires: "
                    f"padding[1]*2+1 == kernel_size[1] and padding[2]*2+1 == kernel_size[2]. "
                    f"Got padding={padding}, kernel_size={kernel_size}"
                )
                
            # Handle row and column exchanges for padding
            if padding[-2] == 1:
                input = self.exchange_rows(input, pad=True)
            if padding[-1] == 1:
                input = self.exchange_columns(input, pad=True)
                
            # Call original convolution with adjusted padding
            return self.ori_conv3d(input, weight, bias, stride=stride, padding=(padding[0],0,0), 
                                   dilation=1, groups=groups)
        return wrapped_conv3d

    def wraps_f_conv2d(self, f_conv2d=F.conv2d):
        """
        Decorator to handle distributed 2D convolution with padding
        
        Args:
            f_conv2d: Original 2D convolution function
            
        Returns:
            Wrapped 2D convolution function with distributed padding handling
        """
        self.ori_conv2d = f_conv2d
        
        def wrapped_conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):

            # Handle stride parameter
            if not isinstance(stride, tuple):
                stride = (stride, stride)  # Convert to tuple if not already

            if not all(s == 1 for s in stride):
                # Dispatch input if any stride value is not 1
                input = self.dispatch(input.unsqueeze(2)).squeeze(2)
 
                # Dynamically calculate the split range
                total_out_channels = weight.size(0)
                base = total_out_channels // self.world_size
                remainder = total_out_channels % self.world_size
                
                # Record the number of channels assigned to each device
                channels_per_rank = [
                    base + (1 if r < remainder else 0) for r in range(self.world_size)
                ]
                
                # Current process channel range
                start = sum(channels_per_rank[:self.rank])
                end = start + channels_per_rank[self.rank]
                
                weight_chunk = weight.narrow(0, start, end - start)
                bias_chunk = bias.narrow(0, start, end - start) if bias is not None else None
                
                # Call original convolution with adjusted parameters
                output = self.ori_conv2d(
                    input, weight_chunk, bias_chunk, stride, padding, dilation, groups)
                
                # On r-th NPU  output  [B, C/N_r, H, W] -> list of  [B, C/N_r, H/h_split _i , W/w_split _i] for i = 0  ~ world size-1
                patches = self.patch(output, return_lst=True)
                
                # Construct the list of receiving shapes
                # On i-th NPU [B,  C/N_r, H/h_split _i , W/w_split _i] , for r = 0  ~ world size-1
                h_part, w_part = patches[self.rank].shape[-2:] 
                recv_shapes = [
                    (output.shape[0], channels_per_rank[r], h_part, w_part)
                    for r in range(self.world_size)
                ]
                # Prepare buffers for all-to-all communication
                gathered_outputs = [
                    torch.empty(recv_shapes[r], dtype=output.dtype, device=output.device)
                    for r in range(self.world_size)
                ]
                
                # Perform all-to-all communication to exchange data across processes
                dist.all_to_all(gathered_outputs, patches, group=self.current_pp_group) 
                
                # Concatenate gathered outputs along the channel dimension
                full_output = torch.cat(gathered_outputs, dim=1)  
                
                return full_output

            else:

                # Process padding parameters
                if isinstance(padding, int):
                    padding = (padding, padding)
                else:
                    padding = tuple(padding)
                    if len(padding) != 2:
                        raise ValueError("padding must be an int or a 2-element tuple")
                        
                # Validate parameters
                if padding[-1] not in {0, 1} or padding[-2] not in {0, 1}:
                    raise NotImplementedError("Only support padding values as 0 or 1")
                if not (all(s == 1 for s in (stride if isinstance(stride, tuple) else (stride,))) and
                        all(d == 1 for d in (dilation if isinstance(dilation, tuple) else (dilation,)))):
                    raise NotImplementedError("Only support stride=1 and dilation=1")

                # Validate kernel size and padding relationship [[8]]
                kernel_size = weight.shape[2:4]  # Get kernel dimensions (height, width)
                if padding[0] * 2 + 1 != kernel_size[0] or padding[1] * 2 + 1 != kernel_size[1]:
                    raise ValueError(
                        f"2D Convolution requires: "
                        f"padding[0]*2+1 == kernel_size[0] and padding[1]*2+1 == kernel_size[1]. "
                        f"Got padding={padding}, kernel_size={kernel_size}"
                    )
                    
                # Handle row and column exchanges for padding
                if padding[-2] == 1:
                    input = self.exchange_rows(input, pad=True)
                if padding[-1] == 1:
                    input = self.exchange_columns(input, pad=True)
                    
                # Call original convolution with adjusted padding
                return self.ori_conv2d(
                    input, weight, bias,
                    stride=1,
                    padding=0,
                    dilation=1,
                    groups=groups
                )
        return wrapped_conv2d

    def wraps_f_interpolate(self, f_interpolate=F.interpolate):
        """
        Decorator to handle distributed interpolation operations
        
        Args:
            f_interpolate: Original interpolation function
            
        Returns:
            Wrapped interpolation function with distributed handling
        """
        self.ori_interpolate = f_interpolate
        
        def wrapped_interpolate(input, size=None, scale_factor=None, mode='nearest', 
                                align_corners=None, recompute_scale_factor=None, antialias=False):
            # Validate inputs
            if not isinstance(input, torch.Tensor):
                raise TypeError("Input must be a PyTorch Tensor.")
            if scale_factor is None:
                raise ValueError("scale_factor must be provided")
                
            spatial_dims = input.dim() - 2
            if isinstance(scale_factor, int):
                scale_factor = (scale_factor,) * spatial_dims
            if not isinstance(scale_factor, tuple) or len(scale_factor) != spatial_dims:
                raise ValueError(f"scale_factor must be an int or a tuple of length {spatial_dims}")
            if any(sf > 2 for sf in scale_factor):
                raise ValueError("Scale factors must not exceed 2")
                
            # Handle supported modes without data exchange
            if mode in {"nearest", 'area', 'nearest-exact'}: #
                return self.ori_interpolate(
                    input=input,
                    size=None,
                    scale_factor=scale_factor,
                    mode=mode,
                    align_corners=align_corners,
                    recompute_scale_factor=None,
                    antialias=False
                )
            else:
                # Handle modes requiring data exchange
                use_exchange_rows = scale_factor[-2] == 2
                use_exchange_columns = scale_factor[-1] == 2
                
                # Perform data exchange
                if use_exchange_columns:
                    input = self.exchange_columns(input, pad=False)
                if use_exchange_rows:
                    input = self.exchange_rows(input, pad=False)
                    
                # Perform interpolation
                output = self.ori_interpolate(
                    input=input,
                    size=None,
                    scale_factor=scale_factor,
                    mode=mode,
                    align_corners=align_corners,
                    recompute_scale_factor=None,
                    antialias=False
                )
                
                # Slice excess data
                if use_exchange_columns and self.w_split > 1:
                    if self.col_rank == 0:
                        output = output[..., :-2]
                    elif self.col_rank < self.w_split - 1:
                        output = output[..., 2:-2]
                    else:
                        output = output[..., 2:]
                        
                if use_exchange_rows:
                    if self.row_rank == 0:
                        output = output[..., :-2, :]
                    elif self.row_rank < self.h_split - 1:
                        output = output[..., 2:-2, :]
                    else:
                        output = output[..., 2:, :]
                return output
        return wrapped_interpolate

    def wraps_fa(self, fa, layout="BNSD"):
        """
        Decorator for attention functions with distributed key/value handling
        
        Args:
            fa: Original attention function
            layout (str): Tensor layout ('BNSD' or 'BSND')
            
        Returns:
            Wrapped attention function with distributed key/value handling
        """
        self.ori_fa = fa
        self.layout = layout
        
        def wrapped_fa(q, k, v, *args, **kwargs):
            # Validate layout
            if self.layout not in {"BNSD", "BSND"}:
                raise ValueError("Unsupported layout. Only 'BNSD' and 'BSND' are supported.")
                
            # Gather key shapes across processes
            local_shape = torch.tensor(k.shape, device=k.device)
            all_shapes = [torch.empty_like(local_shape) for _ in range(self.world_size)]
            dist.all_gather(all_shapes, local_shape, group=self.current_pp_group)
            all_shapes = [tuple(shape.tolist()) for shape in all_shapes]
            
            # Prepare buffers for full keys/values
            gathered_k = [torch.empty(shape, dtype=k.dtype, device=k.device) for shape in all_shapes]
            gathered_v = [torch.empty_like(k_tensor) for k_tensor in gathered_k]
            
            # Gather full keys and values
            dist.all_gather(gathered_k, k.contiguous(), group=self.current_pp_group)
            dist.all_gather(gathered_v, v.contiguous(), group=self.current_pp_group)
            
            # Concatenate along sequence dimension
            if layout == "BNSD":
                full_k = torch.cat(gathered_k, dim=2)
                full_v = torch.cat(gathered_v, dim=2)
            else:
                full_k = torch.cat(gathered_k, dim=1)
                full_v = torch.cat(gathered_v, dim=1)
                
            # Call original attention function
            return self.ori_fa(q, full_k, full_v, *args, **kwargs)
        return wrapped_fa

    def wraps_decoder_fw(self, decoder_fw):
        def wrapped_decoder_fw(input, *args,**kwargs):
            input = self.patch(input)
            output = decoder_fw(input, *args,**kwargs)
            return self.dispatch(output)
        return wrapped_decoder_fw

    def wraps_f_pad(self, f_pad=F.pad):
        self.ori_pad = f_pad
        def wrapped_pad(input, pad, mode='constant', value=None):
            len_pad = len(pad)
            if len_pad % 2 != 0:
                raise ValueError("Padding length must be even-valued")
            adapted_pad = list(pad)
            if len_pad >1:
                # Handle horizontal direction (left/right)
                if self.w_split == 1:
                    # Apply full left/right padding when single slice
                    adapted_pad[0] = pad[0]
                    adapted_pad[1] = pad[1]
                else:
                    # Apply pad[0], pad[1] to the left and right boundary 
                    if self.col_rank == 0:
                        adapted_pad[0] = pad[0] 
                        adapted_pad[1] = 0
                    elif self.col_rank == self.w_split - 1:
                        adapted_pad[0] = 0
                        adapted_pad[1] = pad[1] 
                    else:
                        adapted_pad[0] = 0
                        adapted_pad[1] = 0
            if len_pad > 3:
                # Handle vertical direction (top/bottom)
                if self.h_split == 1:
                    # Apply full top/bottom padding when single slice 
                    adapted_pad[2] = pad[2]
                    adapted_pad[3] = pad[3]
                else:
                    # Apply pad[2], pad[3] to the top and bottom boundary 
                    if self.row_rank == 0:
                        adapted_pad[2] = pad[2] 
                        adapted_pad[3] = 0
                    elif self.row_rank == self.h_split - 1:
                        adapted_pad[2] = 0
                        adapted_pad[3] = pad[3] 
                    else:
                        adapted_pad[2] = 0
                        adapted_pad[3] = 0

            return self.ori_pad(input, tuple(adapted_pad), mode=mode, value=value)
        return wrapped_pad

VAE_PATCH_PARALLEL = None
FA_LAYOUT = None

def set_vae_patch_parallel(vae,h_split=1, w_split=1, fa_layout="BNSD",decoder_decode="decoder.forward", 
                            all_pp_group_ranks=None, **kwargs):
    global VAE_PATCH_PARALLEL
    global FA_LAYOUT
    if VAE_PATCH_PARALLEL is None:
        VAE_PATCH_PARALLEL = Parallel_VAE_SP(h_split, w_split, all_pp_group_ranks)
    FA_LAYOUT = fa_layout

    # wraps_decoder_fw
    decoder_decode_lst = decoder_decode.split(".")
    # the function
    ori_decoder_decode_func = reduce(getattr, decoder_decode_lst, vae)
    # the name of the function
    decoder_decode_func = decoder_decode_lst.pop()
    ori_vae_decoder = reduce(getattr, decoder_decode_lst, vae)

    new_decoder_decode = VAE_PATCH_PARALLEL.wraps_decoder_fw(ori_decoder_decode_func)
    setattr(ori_vae_decoder, decoder_decode_func, new_decoder_decode)
    return ori_decoder_decode_func

def get_vae_patch_parallel():
    return VAE_PATCH_PARALLEL

class VAE_patch_parallel:
    def __init__(self):
        global VAE_PATCH_PARALLEL
        self.vae_pp_cls = VAE_PATCH_PARALLEL
    def __enter__(self):
        if self.vae_pp_cls is not None:
            self._sub_F_func()
            self._sub_FA()

    def __exit__(self,t,v,trace):
        if self.vae_pp_cls is not None:
            self._revert_F_func()
            self._revert_FA()

    def _sub_F_func(self):
        F.conv3d = self.vae_pp_cls.wraps_f_conv3d(F.conv3d)
        F.conv2d = self.vae_pp_cls.wraps_f_conv2d(F.conv2d)
        F.interpolate = self.vae_pp_cls.wraps_f_interpolate(F.interpolate)
        F.pad = self.vae_pp_cls.wraps_f_pad(F.pad)

    def _sub_FA(self):
        global FA_LAYOUT
        F.scaled_dot_product_attention = self.vae_pp_cls.wraps_fa(
            F.scaled_dot_product_attention, layout=FA_LAYOUT)
    
    def _revert_F_func(self):
        """Restore original PyTorch functions after context exit"""
        if self.vae_pp_cls.ori_conv3d is not None:
            F.conv3d = self.vae_pp_cls.ori_conv3d
        if self.vae_pp_cls.ori_conv2d is not None:
            F.conv2d = self.vae_pp_cls.ori_conv2d
        if self.vae_pp_cls.ori_interpolate is not None:
            F.interpolate = self.vae_pp_cls.ori_interpolate
        if self.vae_pp_cls.ori_pad is not None:
            F.pad = self.vae_pp_cls.ori_pad

    def _revert_FA(self):
        """Restore original attention function after context exit"""
        if self.vae_pp_cls.ori_fa is not None:
            F.scaled_dot_product_attention = self.vae_pp_cls.ori_fa

def enable_data_parallel(func):
        @wraps(func)
        def data_parallel_fn(self, *args, **kwargs):
            prompt = kwargs.get("prompt", None)
            negative_prompt = kwargs.get("negative_prompt", "")
            # dp_degree <= batch_size
            batch_size = len(prompt) if isinstance(prompt, list) else 1
            if batch_size > 1:
                dp_degree = get_runtime_state().parallel_config.dp_degree
                dp_group_rank = get_world_group().rank // (
                    get_dit_world_size() // get_data_parallel_world_size()
                )
                dp_group_batch_size = (batch_size + dp_degree - 1) // dp_degree
                start_batch_idx = dp_group_rank * dp_group_batch_size
                end_batch_idx = min(
                    (dp_group_rank + 1) * dp_group_batch_size, batch_size
                )
                prompt = prompt[start_batch_idx:end_batch_idx]
                if isinstance(negative_prompt, List):
                    negative_prompt = negative_prompt[start_batch_idx:end_batch_idx]
                kwargs["prompt"] = prompt
                if "negative_prompt" in kwargs:
                    kwargs["negative_prompt"] = negative_prompt
            return func(self, *args, **kwargs)

        return data_parallel_fn

import torch
import torch.distributed as dist


def all_to_all_4D(
    input: torch.tensor, scatter_idx: int = 2, gather_idx: int = 1, group=None
) -> torch.tensor:
    """
    all-to-all for QKV

    Args:
        input (torch.tensor): a tensor sharded along dim scatter dim
        scatter_idx (int): default 2
        gather_idx (int): default 1
        group : torch process group

    Returns:
        torch.tensor: resharded tensor (bs, seqlen/P, hc, hs)
    """
    assert input.dim() == 4, (
        f"input must be 4D tensor, got {input.dim()} and shape {input.shape}"
    )

    seq_world_size = dist.get_world_size(group)

    if scatter_idx == 2 and gather_idx == 1:
        # input (torch.tensor): a tensor sharded along dim 1 (bs, seqlen/P, hc, hs) output: (bs, seqlen, hc/P, hs)
        bs, shard_seqlen, hc, hs = input.shape
        seqlen = shard_seqlen * seq_world_size
        shard_hc = hc // seq_world_size

        # transpose groups of heads with the seq-len parallel dimension, so that we can scatter them!
        # (bs, seqlen/P, hc, hs) -reshape-> (bs, seq_len/P, P, hc/P, hs) -transpose(0,2)-> (P, seq_len/P, bs, hc/P, hs)
        input_t = (
            input.reshape(bs, shard_seqlen, seq_world_size, shard_hc, hs)
            .transpose(0, 2)
            .contiguous()
        )

        output = torch.empty_like(input_t)
        # https://pytorch.org/docs/stable/distributed.html#torch.distributed.all_to_all_single
        # (P, seq_len/P, bs, hc/P, hs) scatter seqlen -all2all-> (P, seq_len/P, bs, hc/P, hs) scatter head
        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
            torch.npu.synchronize()
        else:
            output = input_t
        # if scattering the seq-dim, transpose the heads back to the original dimension
        output = output.reshape(seqlen, bs, shard_hc, hs)

        # (seq_len, bs, hc/P, hs) -reshape-> (bs, seq_len, hc/P, hs)
        output = output.transpose(0, 1).contiguous().reshape(bs, seqlen, shard_hc, hs)

        return output

    elif scatter_idx == 1 and gather_idx == 2:
        # input (torch.tensor): a tensor sharded along dim 1 (bs, seqlen, hc/P, hs) output: (bs, seqlen/P, hc, hs)
        bs, seqlen, shard_hc, hs = input.shape
        hc = shard_hc * seq_world_size
        shard_seqlen = seqlen // seq_world_size
        seq_world_size = dist.get_world_size(group)

        # transpose groups of heads with the seq-len parallel dimension, so that we can scatter them!
        # (bs, seqlen, hc/P, hs) -reshape-> (bs, P, seq_len/P, hc/P, hs) -transpose(0, 3)-> (hc/P, P, seqlen/P, bs, hs) -transpose(0, 1) -> (P, hc/P, seqlen/P, bs, hs)
        input_t = (
            input.reshape(bs, seq_world_size, shard_seqlen, shard_hc, hs)
            .transpose(0, 3)
            .transpose(0, 1)
            .contiguous()
            .reshape(seq_world_size, shard_hc, shard_seqlen, bs, hs)
        )

        output = torch.empty_like(input_t)
        # https://pytorch.org/docs/stable/distributed.html#torch.distributed.all_to_all_single
        # (P, bs x hc/P, seqlen/P, hs) scatter seqlen -all2all-> (P, bs x seq_len/P, hc/P, hs) scatter head
        if seq_world_size > 1:
            dist.all_to_all_single(output, input_t, group=group)
            torch.npu.synchronize()
        else:
            output = input_t

        # if scattering the seq-dim, transpose the heads back to the original dimension
        output = output.reshape(hc, shard_seqlen, bs, hs)

        # (hc, seqlen/N, bs, hs) -tranpose(0,2)-> (bs, seqlen/N, hc, hs)
        output = output.transpose(0, 2).contiguous().reshape(bs, shard_seqlen, hc, hs)

        return output
    else:
        raise RuntimeError("scatter_idx must be 1 or 2 and gather_idx must be 1 or 2")