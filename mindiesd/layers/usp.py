import logging
import torch
from torch import Tensor
import torch_npu
import torch.distributed as dist
import math
import os

from typing import Any

from mindiesd import attention_forward

from mindiesd.parallel.distributed.parallel_state import get_sequence_parallel_mesh
from .all_to_all import all_to_all_4D

logger = logging.getLogger(__name__)
MAX_TOKEN = 2147483647

class xFuserLongContextAttention(torch.nn.Module):

    def __init__(
        self,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        ring_impl_type: str = "basic",
        use_pack_qkv: bool = False,
    ) -> None:
        """
        Arguments:
            scatter_idx: int = 2, the scatter dimension index for Ulysses All2All
            gather_idx: int = 1, the gather dimension index for Ulysses All2All
            ring_impl_type: str = "basic", the ring implementation type, currently only support "basic"
            use_pack_qkv: bool = False, whether to use pack qkv in the input
            use_kv_cache: bool = False, whether to use kv cache in the attention layer, which is applied in PipeFusion.
        """
        super().__init__()
        self.use_pack_qkv = use_pack_qkv
        self.scatter_idx = scatter_idx
        self.gather_idx = gather_idx

        self.algo = 0
        self.video_size = ['480*832', '832*480', '480*720', '720*480']


        self.use_all_head = True

        
        self.ulysses_pg = get_sequence_parallel_mesh().ulysses_group
        self.ring_pg = get_sequence_parallel_mesh().ring_group

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """forward

        Arguments:
            attn (Attention): the attention module
            query (Tensor): query input to the layer
            key (Tensor): key input to the layer
            value (Tensor): value input to the layer
            args: other args,
            joint_tensor_query: Tensor = None, a replicated tensor among processes appended to the front or rear of query, depends the joint_strategy  
            joint_tensor_key: Tensor = None, a replicated tensor among processes appended to the front or rear of key, depends the joint_strategy
            joint_tensor_value: Tensor = None, a replicated tensor among processes appended to the front or rear of value, depends the joint_strategy,
            *args: the args same as flash_attn_interface
            joint_strategy: str = "none", the joint strategy for joint attention, currently only support "front" and "rear"

        Returns:
            * output (Tensor): context output
        """

        query_layer = all_to_all_4D(input=query, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)
        key_layer = all_to_all_4D(input=key, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)
        value_layer = all_to_all_4D(input=value, scatter_idx=2, gather_idx=1, group=self.ulysses_pg)

        if False:
            ring_size = get_sequence_parallel_mesh().ring_world_size
            b, s, n, d = key_layer.shape
            k_full = torch.empty([ring_size, b, s, n, d], dtype=query_layer.dtype, device=query_layer.device)
            dist.all_gather_into_tensor(k_full, key_layer, group=self.ring_pg)
            key_layer = k_full.permute(1, 0, 2, 3, 4).reshape(b, -1, n, d)

            v_full = torch.empty([ring_size, b, s, n, d], dtype=query_layer.dtype, device=query_layer.device)
            dist.all_gather_into_tensor(v_full, value_layer, group=self.ring_pg)
            value_layer = v_full.permute(1, 0, 2, 3, 4).reshape(b, -1, n, d)


        if self.use_all_head:
            if self.algo == 0:
                out = attention_forward(query_layer, key_layer, value_layer,
                                        opt_mode="manual", op_type="fused_attn_score", layout="BNSD")
            elif self.algo == 1:
                out = attention_forward(query_layer, key_layer, value_layer,
                                        opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD")
            else:
                raise ValueError(f"select flash attention algorithm only support 0, 1, but got {self.algo}")
        else:
            query_layer_list = query_layer.split(1, dim=2)
            key_layer_list = key_layer.split(1, dim=2)
            value_layer_list = value_layer.split(1, dim=2)
            output = []
            for_loop = query_layer.shape[2]
            for i in range(for_loop):
                if self.algo == 0:
                    out = attention_forward(query_layer_list[i], key_layer_list[i], value_layer_list[i],
                                        opt_mode="manual", op_type="fused_attn_score", layout="BNSD")
                elif self.algo == 1:
                    out = attention_forward(query_layer_list[i], key_layer_list[i], value_layer_list[i],
                                        opt_mode="manual", op_type="ascend_laser_attention", layout="BNSD")
                else:
                    raise ValueError(f"select flash attention algorithm only support 0, 1, but got f{self.algo}")

                output.append(out)
            out = torch.cat(output, dim=2)

        if type(out) == tuple:
            context_layer, _, _ = out
        else:
            context_layer = out

        # (bs, seq_len, head_cnt/N, head_size) -> (bs, seq_len/N, head_cnt, head_size)
        # scatter 1, gather 2
        output = all_to_all_4D(input=context_layer, scatter_idx=1, gather_idx=2, group=self.ulysses_pg)

        return output

