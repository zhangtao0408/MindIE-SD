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

import sys
import os
import argparse
import functools
import time
import torch
import torch.distributed as dist
import torch_npu

# 解决 diffuser 0.35.1 torch2.1 报错
def custom_op(
    name,
    fn=None,
    /,
    *,
    mutates_args,
    device_types=None,
    schema=None,
    tags=None,
):
    def decorator(func):
        return func
    
    if fn is not None:
        return decorator(fn)
    
    return decorator

def register_fake(
    op,
    fn=None,
    /,
    *,
    lib=None,
    _stacklevel: int = 1,
    allow_override: bool = False,
):
    def decorator(func):
        return func
    
    if fn is not None:
        return decorator(fn)
    
    return decorator
    
torch.library.custom_op = custom_op
torch.library.register_fake = register_fake

from typing import Optional, Tuple, Union, List, Dict, Any
import numpy as np
from PIL import Image
from mindiesd import CacheConfig, CacheAgent
from mindiesd import attention_forward
# 缓存配置开关（从环境变量读取）
COND_CACHE = bool(int(os.environ.get('COND_CACHE', 0)))
UNCOND_CACHE = bool(int(os.environ.get('UNCOND_CACHE', 0)))


from diffusers import DiffusionPipeline

# 1. 导入依赖（对齐adding_model_cfg_usp.py结构）
from qwenimage_edit.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline

from diffusers import QwenImagePipeline  # Qwen-Image专属Pipeline
from diffusers.models.modeling_outputs import Transformer2DModelOutput
import logging



class FlexibleArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that allows both underscore and dash in names."""

    def parse_args(self, args=None, namespace=None):
        if args is None:
            args = sys.argv[1:]

        # Convert underscores to dashes and vice versa in argument names
        processed_args = []
        for arg in args:
            if arg.startswith("--"):
                if "=" in arg:
                    key, value = arg.split("=", 1)
                    key = "--" + key[len("--") :].replace("-", "_")
                    processed_args.append(f"{key}={value}")
                else:
                    processed_args.append("--" + arg[len("--") :].replace("-", "_"))
            else:
                processed_args.append(arg)

        return super().parse_args(processed_args, namespace)


from qwenimage_edit.distributed.parallel_mgr import ParallelConfig, init_parallel_env, finalize_parallel_env

from qwenimage_edit.distributed.parallel_mgr import (
    get_sequence_parallel_world_size,
    get_classifier_free_guidance_world_size,
    get_classifier_free_guidance_rank,
    get_cfg_group,
    init_distributed_environment,
    initialize_model_parallel,
    get_sequence_parallel_rank,
    get_sp_group
)

from qwenimage_edit.distributed.all_to_all import all_to_all_4D, SeqAllToAll4D

# Qwen-Image专属依赖（从transformer_qwenimage.py导入）
from diffusers.models.attention import Attention
from diffusers.models.attention_processor import AttentionProcessor
from qwenimage_edit.transformer_qwenimage import (  # 假设Qwen-Image模型文件路径
    QwenDoubleStreamAttnProcessor2_0,
    QwenImageTransformer2DModel,
    QwenEmbedRope,
    apply_rotary_emb_qwen,
    AdaLayerNorm,
)


from qwenimage_edit.attn_layer import xFuserLongContextAttention_new4
# 1. 并行注意力处理器（继承自Qwen原生处理器）
class xFuserQwenDoubleStreamAttnProcessor(QwenDoubleStreamAttnProcessor2_0):
    """
    继承Qwen原生双流注意力处理器，添加USP并行支持
    保持所有原生逻辑，仅在注意力计算环节引入并行化
    """

    def __init__(self):
        super().__init__()  # 调用Qwen原生处理器初始化
        self.ulysses_pg = get_sp_group().ulysses_group
        self.scatter_idx = 2
        self.gather_idx = 1

    def __call__(
            self,
            attn: Attention,
            hidden_states: torch.FloatTensor,  # 图像流 (B, S_img/P, D)
            encoder_hidden_states: torch.FloatTensor,  # 文本流 (B, S_txt, D)
            encoder_hidden_states_mask: Optional[torch.FloatTensor] = None,
            attention_mask: Optional[torch.FloatTensor] = None,
            image_rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # (img_freqs, txt_freqs)
            txt_pad_len=None
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor]:

        txt_seq_len = encoder_hidden_states.shape[1]

        # 保留Qwen原生QKV计算逻辑
        # 图像流QKV
        # Compute QKV for image stream (sample projections)
        img_query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        query_sycn = SeqAllToAll4D.apply(
            self.ulysses_pg, img_query, self.scatter_idx, self.gather_idx
            # [B, S_image/ulysses_size, H, D] -->   [B, S_image, H/ulysses_size, D]
        )
        img_key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        key_sycn = SeqAllToAll4D.apply(
            self.ulysses_pg, img_key, self.scatter_idx, self.gather_idx
        )
        img_value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        value_sycn = SeqAllToAll4D.apply(
            self.ulysses_pg, img_value, self.scatter_idx, self.gather_idx
        )
        # 文本流QKV
        # Compute QKV for text stream (context projections)
        txt_query = attn.add_q_proj(encoder_hidden_states)
        txt_key = attn.add_k_proj(encoder_hidden_states)
        txt_value = attn.add_v_proj(encoder_hidden_states)

        txt_query = txt_query.unflatten(-1, (attn.heads, -1))  # (B, S_txt, H, D_head)
        txt_key = txt_key.unflatten(-1, (attn.heads, -1))
        txt_value = txt_value.unflatten(-1, (attn.heads, -1))

        img_query = query_sycn()
        img_key = key_sycn()
        # QK归一化
        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        # Apply RoPE
        if image_rotary_emb is not None:
            img_freqs, txt_freqs = image_rotary_emb
            img_query = apply_rotary_emb_qwen(img_query, img_freqs, use_real=False)
            img_key = apply_rotary_emb_qwen(img_key, img_freqs, use_real=False)
            txt_query = apply_rotary_emb_qwen(txt_query, txt_freqs, use_real=False)
            txt_key = apply_rotary_emb_qwen(txt_key, txt_freqs, use_real=False)

        img_value = value_sycn()

        sp_world_size = get_sequence_parallel_world_size()  # USP
        sp_rank = get_sequence_parallel_rank()

        txt_query = torch.chunk(txt_query, sp_world_size, dim=2)[
            sp_rank]  # [B, S_text, H, D] -->  [B, S_text, H/ulysses_size, D]
        txt_key = torch.chunk(txt_key, sp_world_size, dim=2)[sp_rank]
        txt_value = torch.chunk(txt_value, sp_world_size, dim=2)[sp_rank]

        joint_query = torch.cat([txt_query, img_query], dim=1)  # (B, S_txt  + S_img, H/ulysses_size, D_head)
        joint_key = torch.cat([txt_key, img_key], dim=1)
        joint_value = torch.cat([txt_value, img_value], dim=1)

        out = attention_forward(
            joint_query,
            joint_key,
            joint_value,
            opt_mode="manual",
            op_type="fused_attn_score",
            layout="BNSD"
        )

        if type(out) == tuple:
            context_layer, _, _ = out
        else:
            context_layer = out

        txt_seq_len = txt_query.shape[1]

        text_out = context_layer[:, :txt_seq_len, :, :].contiguous()  # 强制连续
        image_out = context_layer[:, txt_seq_len:, :, :].contiguous()

        img_attn_output = SeqAllToAll4D.apply(
            self.ulysses_pg, image_out, self.gather_idx, self.scatter_idx, True
            # [B,  S_image, H/ulysses_size, D] -->  [B, S_image/ulysses_size, H, D]
        ).flatten(2, 3).to(img_query.dtype)

        txt_attn_asyn = get_sp_group().all_gather(text_out, dim=2,
                                                  async_op=True)  # (B, S_txt  , H/ulysses_size, D_head) -->   (B, S_txt  , H, D_head)
        # 输出投影（严格保留Qwen的投影逻辑）
        img_attn_output = attn.to_out[0](img_attn_output)
        if len(attn.to_out) > 1:
            img_attn_output = attn.to_out[1](img_attn_output)  # 应用dropout
        txt_attn_output = txt_attn_asyn().flatten(2, 3).to(img_query.dtype)
        txt_attn_output = attn.to_add_out(txt_attn_output)
        return img_attn_output, txt_attn_output


# 2. Transformer并行化函数（适配Qwen-Image结构）
def parallelize_qwen_image_transformer(pipe: DiffusionPipeline):
    """
    并行化Qwen-Image的Transformer，添加CFG和USP支持
    严格保留Qwen的双流处理逻辑
    """
    transformer = pipe.transformer
    original_forward = transformer.forward

    @functools.wraps(transformer.__class__.forward)
    def parallel_forward(
            self,
            hidden_states: torch.Tensor,  # 图像流输入 (B, S_img, D_in)
            encoder_hidden_states: torch.Tensor,  # 文本流输入 (B, S_txt, D_joint)
            encoder_hidden_states_mask: Optional[torch.Tensor] = None,
            timestep: torch.LongTensor = None,
            img_shapes: Optional[List[Tuple[int, int, int]]] = None,  # Qwen专属：(frame, H, W)
            txt_seq_lens: Optional[List[int]] = None,  # Qwen专属：文本长度列表
            guidance: Optional[torch.Tensor] = None,
            attention_kwargs: Optional[Dict[str, Any]] = None,
            controlnet_block_samples=None,
            return_dict: bool = True,
            use_cache: bool = False,
            if_cond: bool = True,
    ) -> Union[Tuple[torch.Tensor], Transformer2DModelOutput]:
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        from diffusers.utils import USE_PEFT_BACKEND, logging, scale_lora_layers, unscale_lora_layers
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logging.warning(
                    "Passing `scale` via `joint_attention_kwargs` when not using the PEFT backend is ineffective."
                )

        # 初始化参数
        cfg_world_size = get_classifier_free_guidance_world_size()
        cfg_rank = get_classifier_free_guidance_rank()
        sp_world_size = get_sequence_parallel_world_size()
        sp_rank = get_sequence_parallel_rank()

        txt_pad_len = 0

        # 保留Qwen原生输入处理
        hidden_states = self.img_in(hidden_states)  # 图像嵌入
        encoder_hidden_states = self.txt_norm(encoder_hidden_states)  # 文本归一化
        encoder_hidden_states = self.txt_in(encoder_hidden_states)  # 文本嵌入

        # 时间步嵌入（temb）
        timestep = timestep.to(hidden_states.dtype)
        temb = self.time_text_embed(timestep, hidden_states) if guidance is None else self.time_text_embed(timestep,
                                                                                                           guidance,
                                                                                                           hidden_states)

        if sp_world_size > 1:
            hidden_states = torch.chunk(hidden_states, sp_world_size, dim=1)[sp_rank]

        #  RoPE参数生成与切分（同步Padding后长度）
        image_rotary_emb = self.pos_embed(img_shapes, txt_seq_lens, device=hidden_states.device)
        img_freqs, txt_freqs = image_rotary_emb
        # 切分RoPE参数（与序列切分同步）
        image_rotary_emb = (img_freqs, txt_freqs)

        # Transformer块前向计算
        for index_block, block in enumerate(self.transformer_blocks):
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                encoder_hidden_states, hidden_states = self._gradient_checkpointing_func(
                    block,
                    hidden_states,
                    encoder_hidden_states,
                    encoder_hidden_states_mask,
                    temb,
                    image_rotary_emb,
                )

            else:
                hidden_states, encoder_hidden_states = block(
                    hidden_states=hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    temb=temb,
                    image_rotary_emb=image_rotary_emb,
                    joint_attention_kwargs=attention_kwargs,
                    txt_pad_len=txt_pad_len,
                    if_cond=if_cond,
                )

            # controlnet residual
            if controlnet_block_samples is not None:
                interval_control = len(self.transformer_blocks) / len(controlnet_block_samples)
                interval_control = int(np.ceil(interval_control))
                hidden_states = hidden_states + controlnet_block_samples[index_block // interval_control]

        # Use only the image part (hidden_states) from the dual-stream blocks
        # 输出处理（对齐Qwen原生）
        hidden_states = self.norm_out(hidden_states, temb)  # AdaLayerNorm调制
        output = self.proj_out(hidden_states)  # 投影输出

        # 将图像序列在维度1拼接起来
        output = output if sp_world_size <= 1 else get_sp_group().all_gather(output, dim=1)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        # 返回结果
        if not return_dict:
            return (output,)
        return Transformer2DModelOutput(sample=output)

    parallel_forward = parallel_forward.__get__(transformer)
    # 替换forward方法
    transformer.forward = parallel_forward

    # 替换注意力处理器为并行版本
    for block in transformer.transformer_blocks:
        block.attn.processor = xFuserQwenDoubleStreamAttnProcessor()


def _init_logging(rank):
    # logging
    if rank == 0:
        # set format
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s] %(levelname)s: %(message)s",
            handlers=[logging.StreamHandler(stream=sys.stdout)])
    else:
        logging.basicConfig(level=logging.ERROR)


def read_prompts(file_path):
    """读取提示词文件（每行一个提示词）"""
    if not file_path or not os.path.exists(file_path):
        raise FileNotFoundError(f"提示词文件不存在: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    if not prompts:
        raise ValueError(f"提示词文件内容为空: {file_path}")
    return prompts


# 4. 核心3：分布式初始化与推理流程（对齐adding_model_cfg_usp.py）
def main():
    parser = argparse.ArgumentParser(description="Qwen-Image-Edit-2509 CFG+USP Parallel Inference")
    parser.add_argument("--batch-size", type=int, default=1, help="批次大小")
    parser.add_argument(
        "--cfg_size",
        type=int,
        default=1,
        help="The size of the cfg parallelism in DiT.")
    parser.add_argument(
        "--ulysses_size",
        type=int,
        default=1,
        help="The size of the ulysses parallelism in DiT.")
    parser.add_argument(
        "--ring_size",
        type=int,
        default=1,
        help="The size of the ring attention parallelism in DiT.")
    parser.add_argument(
        "--tp_size",
        type=int,
        default=1,
        help="The size of the tensor parallelism in DiT.")
    parser.add_argument(
        "--vae_parallel",
        action="store_true",
        default=False,
        help="Whether to use parallel for vae.")
    parser.add_argument(
        "--t5_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for T5.")
    parser.add_argument(
        "--t5_cpu",
        action="store_true",
        default=False,
        help="Whether to place T5 model on CPU.")
    parser.add_argument(
        "--dit_fsdp",
        action="store_true",
        default=False,
        help="Whether to use FSDP for DiT.")

    # 模型配置
    parser.add_argument("--model_path", type=str, default="/home/weight/Qwen-Image-Edit-2509/",
                        help="模型本地路径")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["float32", "bfloat16"],
                        help="模型数据类型")
    parser.add_argument("--device", type=str, default="npu", help="运行设备（npu/cuda/cpu）")
    parser.add_argument("--device_id", type=int, default=0, help="设备ID（如昇腾芯片索引）")
    
    # 输入配置（多图支持，用逗号分隔路径）
    parser.add_argument("--img_paths", type=str, required=True,
                        help="输入图像路径（多图用逗号分隔，如 'img1.png,img2.png'）")
    parser.add_argument("--prompt_file", type=str, default="edit_prompts.txt",
                        help="提示词文件路径（每行一个提示词）")
    parser.add_argument("--negative_prompt_file", type=str, default=None,
                        help="负面提示词文件路径（每行一个）")
    
    # 推理配置
    parser.add_argument("--num_inference_steps", type=int, default=40,
                        help="推理步数")
    parser.add_argument("--true_cfg_scale", type=float, default=4.0,
                        help="真实CFG缩放系数")
    parser.add_argument("--guidance_scale", type=float, default=1.0,
                        help="引导缩放系数（Qwen特有）")
    parser.add_argument("--seed", type=int, default=0,
                        help="随机种子（确保 reproducibility）")
    parser.add_argument("--num_images_per_prompt", type=int, default=1,
                        help="每个提示词生成的图像数量")
    
    # 输出配置
    parser.add_argument("--output_dir", type=str, default="output_images",
                        help="生成图像保存目录")
    # 量化文件
    parser.add_argument(
        "--quant_desc_path",
        type=str,
        default=None,
        help="Path to quantization description file (e.g., quant_model_description_*.json). "
             "Enables quantization if provided (applies to Text Encoder and Transformer)."
    )

    args = parser.parse_args()

    if args.quant_desc_path:
        # 校验文件是否存在
        if not os.path.exists(args.quant_desc_path):
            raise FileNotFoundError(f"Quantization description file not found: {args.quant_desc_path}")
        # 校验文件格式
        if not args.quant_desc_path.endswith(".json") or "quant_model_description" not in args.quant_desc_path:
            raise ValueError(f"Invalid quantization file: {args.quant_desc_path}. "
                                "Expected format: 'quant_model_description_*.json'")
        
    rank = int(os.getenv("RANK", 0))
    world_size = int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    _init_logging(rank)

    if world_size > 1:
        device = f"{args.device}:{local_rank}"
        torch.npu.set_device(local_rank)

        dist.init_process_group(
            backend="hccl",
            init_method="env://",
            rank=rank,
            world_size=world_size)
    else:
        assert not (
            args.t5_fsdp or args.dit_fsdp
        ), f"t5_fsdp and dit_fsdp are not supported in non-distributed environments."
        assert not (
            args.cfg_size > 1 or args.ulysses_size > 1 or args.ring_size > 1
        ), f"context parallel are not supported in non-distributed environments."
        assert not (
            args.vae_parallel
        ), f"vae parallel are not supported in non-distributed environments."

        device = f"{args.device}:{args.device_id}"
        torch.npu.set_device(args.device_id)

   # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设备配置
    print(f"local_ranks:{local_rank}, 使用设备: {device}")
    
    # 数据类型配置
    torch_dtype = torch.bfloat16 if args.torch_dtype == "bfloat16" else torch.float32
    
    # 加载模型
    print(f"从 {args.model_path} 加载模型...")

    transformer = QwenImageTransformer2DModel.from_pretrained(
        os.path.join(args.model_path, 'transformer'),
        torch_dtype=torch_dtype,
        device_map=None,  # 禁用自动设备映射，昇腾环境下默认加载到CPU
        low_cpu_mem_usage=True  # 启用CPU低内存模式，避免加载时CPU内存溢出)
    )

    if args.quant_desc_path:
        from mindiesd import quantize
        print("Quantizing Transformer (单独量化核心组件)...")
        quantize(
            model=transformer,
            quant_des_path=args.quant_desc_path,
            use_nz=True,
        )
        torch.npu.empty_cache()  # 清理NPU显存缓存
        
    pipeline = QwenImageEditPlusPipeline.from_pretrained(
        args.model_path,
        transformer = transformer,
        torch_dtype=torch_dtype,
        device_map=None,  # 禁用自动设备映射（昇腾环境推荐）
        low_cpu_mem_usage=True  # 低CPU内存模式
    )
    
    # VAE优化配置（避免显存溢出）
    pipeline.vae.use_slicing = True
    pipeline.vae.use_tiling = True
    
    # 移动模型到目标设备
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=None)  # 显示进度条
    
    # 加载并预处理输入图像（多图支持，转换为RGB）
    img_path_list = [p.strip() for p in args.img_paths.split(",")]
    images = []
    for img_path in img_path_list:
        if not os.path.exists(img_path):
            raise FileNotFoundError(f"图像文件不存在: {img_path}")
        img = Image.open(img_path).convert("RGB")  # 强制转为3通道
        images.append(img)
    print(f"加载完成 {len(images)} 张输入图像")

    # 缓存配置（如果启用）
    if COND_CACHE or UNCOND_CACHE:
        cache_config = CacheConfig(
            method="attention_cache",
            blocks_count=len(pipeline.transformer.transformer_blocks),
            steps_count=args.num_inference_steps,
            step_start=12,
            step_interval=5,
            step_end=37,
        )
        print("启用缓存配置")
    else:
        cache_config = CacheConfig(
            method="attention_cache",
            blocks_count=len(pipeline.transformer.transformer_blocks),
            steps_count=args.num_inference_steps
        )
    cache_cond = CacheAgent(cache_config)
    for block in pipeline.transformer.transformer_blocks:
        block.att_cache_cond = cache_cond
    cache_uncond = CacheAgent(cache_config)
    for block in pipeline.transformer.transformer_blocks:
        block.att_cache_uncond = cache_uncond

    if args.cfg_size > 1 or args.ulysses_size > 1 or args.ring_size > 1 or args.tp_size > 1:
        assert args.cfg_size * args.ulysses_size * args.ring_size * args.tp_size == world_size, f"The number of cfg_size, ulysses_size and ring_size should be equal to the world size."
        sp_degree = args.ulysses_size * args.ring_size
        parallel_config = ParallelConfig(
            sp_degree=sp_degree,
            ulysses_degree=args.ulysses_size,
            ring_degree=args.ring_size,
            tp_degree=args.tp_size,
            use_cfg_parallel=(args.cfg_size==2),
            world_size=world_size,
        )
        init_parallel_env(parallel_config)
        if args.ulysses_size > 1:
            # 并行化改造Transformer
            parallelize_qwen_image_transformer(pipeline)

    if dist.is_initialized():
        seed = [args.seed] if rank == 0 else [None]
        dist.broadcast_object_list(seed, src=0)
        args.seed = seed[0]

    # 读取提示词和负面提示词
    prompts = read_prompts(args.prompt_file)
    neg_prompts = read_prompts(args.negative_prompt_file) if args.negative_prompt_file else [" "] * len(prompts)
    print(f"加载完成 {len(prompts)} 个提示词")
    
    # 推理循环
    total_time = 0.0
    for prompt_idx, (prompt, neg_prompt) in enumerate(zip(prompts, neg_prompts)):
        # 准备输入参数
        inputs = {
            "image": images,
            "prompt": prompt,
            "negative_prompt": neg_prompt,
            "generator": torch.Generator(device=device).manual_seed(args.seed),
            "true_cfg_scale": args.true_cfg_scale,
            "guidance_scale": args.guidance_scale,
            "num_inference_steps": args.num_inference_steps,
            "num_images_per_prompt": args.num_images_per_prompt,
        }
        
        # 执行推理并计时
        torch.distributed.barrier()   # 昇腾设备同步
        start_time = time.time()
        
        with torch.inference_mode():
            output = pipeline(**inputs)
        
        torch.distributed.barrier()   # 昇腾设备同步
        end_time = time.time()
        infer_time = end_time - start_time
        print(f"提示词 {prompt_idx + 1}/{len(prompts)} 推理完成，耗时: {infer_time:.2f}秒")
        
        if rank == 0:
            # 保存生成结果
            for img_idx, img in enumerate(output.images):
                save_path = os.path.join(
                    args.output_dir,
                    f"edit_result_{prompt_idx}_{img_idx}_rank{rank}.png"
                )
                img.save(save_path)
                print(f"图像保存至: {save_path}")
        
        # 累计时间（跳过前3次预热）
        if prompt_idx >= 3:
            total_time += infer_time
    
    # 计算平均时间（排除前3次）
    if len(prompts) > 3:
        avg_time = total_time / (len(prompts) - 3)
        print(f"排除前3次预热后，平均推理时间: {avg_time:.2f}秒")

    # 销毁分布式进程组（仅分布式场景）
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()