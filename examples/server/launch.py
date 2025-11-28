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


import argparse

import wan
from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, SUPPORTED_SIZES, WAN_CONFIGS
from wan.distributed.parallel_mgr import ParallelConfig, init_parallel_env, finalize_parallel_env
from wan.distributed.tp_applicator import TensorParallelApplicator
from wan.utils.utils import save_video, str2bool

from pydantic import BaseModel
from typing import Optional
import logging
import os
import sys
import time
import torch
import torch.distributed as dist
import torch_npu
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format=False
from torch_npu.contrib import transfer_to_npu
from mindiesd import CacheConfig, CacheAgent

from fastapi import FastAPI, HTTPException
import ray
from datetime import datetime
from PIL import Image


app = FastAPI()


EXAMPLE_PROMPT = {
    "t2v-A14B": {
        "prompt":
            "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
    "i2v-A14B": {
        "prompt":
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        "image":
            "examples/i2v_input.JPG",
    },
    "ti2v-5B": {
        "prompt":
            "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
    },
}

# Define request model
class GenerateRequest(BaseModel):
    prompt: str
    sample_steps: int
    base_seed: Optional[int] = 0
    save_disk_path: Optional[str] = None
    size: Optional[str] = '1280*720'
    sample_guide_scale: Optional[float] = None
    frame_num: Optional[int] = 81
    sample_shift: Optional[float] = None
    sample_solver: Optional[str] = 'unipc'
    offload_model: Optional[bool] = False
    sample_fps: Optional[int] = 16
    task: Optional[str] = 't2v-A14B'
    ckpt_dir: Optional[str] = '/data'
    image: Optional[str] = None

    # Add input validation
    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "a beautiful landscape",
                "sample_steps": 40,
                "base_seed": 0,
                "save_disk_path": "/home/",
                "size": "1280*720"
            }
        }


@ray.remote(resources={"NPU": 1})
class Generator:
    def __init__(self, args, rank: int, world_size: int):
        # Set PyTorch distributed environment variables
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29500"
        os.environ["ALGO"] = "1"
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = 'expandable_segments:True'
        os.environ["TASK_QUEUE_ENABLE"] = "2"
        os.environ["CPU_AFFINITY_CONF"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
                
        self.rank = rank
        self.world_size = world_size
        self._init_logging(rank)
        self.initialize_model(args)

    def _init_logging(self, rank):
        # logging
        if rank == 0:
            # set format
            logging.basicConfig(
                level=logging.INFO,
                format="[%(asctime)s] %(levelname)s: %(message)s",
                handlers=[logging.StreamHandler(stream=sys.stdout)])
        else:
            logging.basicConfig(level=logging.ERROR)

    def initialize_model(self, args):
        if self.world_size > 1:
            # torch.npu.set_device(self.rank)
            dist.init_process_group(
                backend="hccl",
                init_method="env://",
                rank=self.rank,
                world_size=self.world_size)

        if args.cfg_size > 1 or args.ulysses_size > 1 or args.ring_size > 1 or args.tp_size > 1:
            assert args.cfg_size * args.ulysses_size * args.ring_size * args.tp_size == self.world_size, f"The number of cfg_size, ulysses_size, ring_size and tp_size should be equal to the world size."
            sp_degree = args.ulysses_size * args.ring_size
            parallel_config = ParallelConfig(
                sp_degree=sp_degree,
                ulysses_degree=args.ulysses_size,
                ring_degree=args.ring_size,
                tp_degree=args.tp_size,
                use_cfg_parallel=(args.cfg_size==2),
                world_size=self.world_size,
            )
            init_parallel_env(parallel_config)
        if args.tp_size > 1 and args.dit_fsdp:
            logging.info("DiT using Tensor Parallel, disabled dit_fsdp")
            args.dit_fsdp = False
        self.dit_fsdp = args.dit_fsdp
        cfg = WAN_CONFIGS[args.task]
        if args.ulysses_size > 1:
            assert cfg.num_heads % args.ulysses_size == 0, f"`{cfg.num_heads=}` cannot be divided evenly by `{args.ulysses_size=}`."
        logging.info(f"Generation job args: {args}")
        logging.info(f"Generation model config: {cfg}")

        rainfusion_config = {
            "sparsity": args.sparsity,
            "skip_timesteps": args.sparse_start_step,
            "grid_size": None,
            "atten_mask_all": None
        }

        if dist.is_initialized():
            base_seed = [args.base_seed] if self.rank == 0 else [None]
            dist.broadcast_object_list(base_seed, src=0)
            args.base_seed = base_seed[0]
        logging.info("Model initialization completed")

        if "t2v" in args.task:
            logging.info("Creating WanT2V pipeline.")
            self.pipe = wan.WanT2V(
                config=cfg,
                checkpoint_dir=args.ckpt_dir,
                quant_data_dir=args.quant_data_dir,
                device_id=0,
                rank=self.rank,
                t5_fsdp=args.t5_fsdp,
                dit_fsdp=args.dit_fsdp,
                use_sp=(args.ulysses_size > 1 or args.ring_size > 1),
                t5_cpu=args.t5_cpu,
                convert_model_dtype=args.convert_model_dtype,
                use_vae_parallel=args.vae_parallel,
                quant_mode=args.quant_mode
            )
            transformer_low = self.pipe.low_noise_model
            transformer_high = self.pipe.high_noise_model
            if args.use_rainfusion:
                if args.dit_fsdp:
                    transformer_low._fsdp_wrapped_module.rainfusion_config = rainfusion_config
                    transformer_high._fsdp_wrapped_module.rainfusion_config = rainfusion_config
                else:
                    transformer_low.rainfusion_config = rainfusion_config
                    transformer_high.rainfusion_config = rainfusion_config
            self.use_rainfusion = args.use_rainfusion
            self.sparsity = args.sparsity
            self.sparse_start_step = args.sparse_start_step
            if args.tp_size > 1:
                logging.info("Initializing Tensor Parallel ...")
                applicator = TensorParallelApplicator(args.tp_size, device_map="cpu")
                applicator.apply_to_model(transformer_low)
                applicator.apply_to_model(transformer_high)
            
            if args.quant_mode == 2:
                logging.info(f"quantize weights saved, will be return")
                return

            if args.use_attentioncache:
                config_high = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(transformer_high.blocks),
                    steps_count=args.sample_steps,
                    step_start=args.start_step,
                    step_interval=args.attentioncache_interval,
                    step_end=args.end_step
                )
            else:
                config_high = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(transformer_high.blocks),
                    steps_count=args.sample_steps
                )
            config_low = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(transformer_low.blocks),
                    steps_count=args.sample_steps
                )
            cache_high = CacheAgent(config_high)
            cache_low = CacheAgent(config_low)

            if args.dit_fsdp:
                for block in transformer_high._fsdp_wrapped_module.blocks:
                    block._fsdp_wrapped_module.cache = cache_high
                    block._fsdp_wrapped_module.args = args
                for block in transformer_low._fsdp_wrapped_module.blocks:
                    block._fsdp_wrapped_module.cache = cache_low
                    block._fsdp_wrapped_module.args = args
            else:
                for block in transformer_high.blocks:
                    block.cache = cache_high
                    block.args = args
                for block in transformer_low.blocks:
                    block.cache = cache_low
                    block.args = args

            logging.info("Warm up 2 steps ...")
            self.pipe.generate(
                EXAMPLE_PROMPT["t2v-A14B"]["prompt"],
                size=SIZE_CONFIGS["1280*720"],
                frame_num=81,
                shift=None,
                sample_solver='unipc',
                sampling_steps=2,
                guide_scale=args.sample_guide_scale,
                seed=0,
                offload_model=args.offload_model)
            logging.info("T2V warmup finished.")

        else:
            logging.info("Creating WanI2V pipeline.")
            self.pipe = wan.WanI2V(
                config=cfg,
                checkpoint_dir=args.ckpt_dir,
                quant_data_dir=args.quant_data_dir,
                device_id=0,
                rank=self.rank,
                t5_fsdp=args.t5_fsdp,
                dit_fsdp=args.dit_fsdp,
                use_sp=(args.ulysses_size > 1 or args.ring_size > 1),
                t5_cpu=args.t5_cpu,
                convert_model_dtype=args.convert_model_dtype,
                use_vae_parallel=args.vae_parallel,
                quant_mode=args.quant_mode
            )
            
            transformer_low = self.pipe.low_noise_model
            transformer_high = self.pipe.high_noise_model

            if args.use_rainfusion:
                if args.dit_fsdp:
                    transformer_low._fsdp_wrapped_module.rainfusion_config = rainfusion_config
                    transformer_high._fsdp_wrapped_module.rainfusion_config = rainfusion_config
                else:
                    transformer_low.rainfusion_config = rainfusion_config
                    transformer_high.rainfusion_config = rainfusion_config
            self.use_rainfusion = args.use_rainfusion
            self.sparsity = args.sparsity
            self.sparse_start_step = args.sparse_start_step
            if args.tp_size > 1:
                logging.info("Initializing Tensor Parallel ...")
                applicator = TensorParallelApplicator(args.tp_size, device_map="cpu")
                applicator.apply_to_model(transformer_low)
                applicator.apply_to_model(transformer_high)
            # wan_i2v.low_noise_model.to("npu")
            # wan_i2v.high_noise_model.to("npu")

            if args.quant_mode == 2:
                logging.info(f"quantize weights saved, will be return")
                return

            if args.use_attentioncache:
                config_low = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(transformer_low.blocks),
                    steps_count=args.sample_steps,
                    step_start=args.start_step,
                    step_interval=args.attentioncache_interval,
                    step_end=args.end_step
                )
            else:
                config_low = CacheConfig(
                    method="attention_cache",
                    blocks_count=len(transformer_low.blocks),
                    steps_count=args.sample_steps
                )
            config_high = CacheConfig(
                method="attention_cache",
                blocks_count=len(transformer_high.blocks),
                steps_count=args.sample_steps
            )
            cache_low = CacheAgent(config_low)
            cache_high = CacheAgent(config_high)

            if args.dit_fsdp:
                for block in transformer_high._fsdp_wrapped_module.blocks:
                    block._fsdp_wrapped_module.cache = cache_high
                    block._fsdp_wrapped_module.args = args
                for block in transformer_low._fsdp_wrapped_module.blocks:
                    block._fsdp_wrapped_module.cache = cache_low
                    block._fsdp_wrapped_module.args = args  
            else:
                for block in transformer_high.blocks:
                    block.cache = cache_high
                    block.args = args
                for block in transformer_low.blocks:
                    block.cache = cache_low
                    block.args = args

            logging.info("Warm up 2 steps ...")
            img = Image.open(EXAMPLE_PROMPT["i2v-A14B"]["image"]).convert("RGB")
            self.pipe.generate(
                EXAMPLE_PROMPT["i2v-A14B"]["prompt"],
                img,
                max_area=MAX_AREA_CONFIGS[args.size],
                frame_num=args.frame_num,
                shift=args.sample_shift,
                sample_solver=args.sample_solver,
                sampling_steps=2,
                guide_scale=args.sample_guide_scale,
                seed=args.base_seed,
                offload_model=args.offload_model)

            logging.info("I2V warmup finished.")


    def generate(self, request: GenerateRequest):
        # try:
        stream = torch.npu.Stream()
        stream.synchronize()
        start_time = time.time()
        request_info = {"task":request.task, "prompt":request.prompt, "size":request.size, "steps":request.sample_steps, \
                    "frame_num":request.frame_num, "shift":request.sample_shift, "sample_solver":request.sample_solver, \
                    "sampling_steps":request.sample_steps, "guide_scale":request.sample_guide_scale, "seed":request.base_seed, "offload_model":request.offload_model}
        logging.info(f"request: {request_info}")
        if request.image is not None:
            img = Image.open(request.image).convert("RGB")
            logging.info(f"Input image: {request.image}")
        
        rainfusion_config = {
            "sparsity": self.sparsity,
            "skip_timesteps": self.sparse_start_step,
            "grid_size": None,
            "atten_mask_all": None
        }
        if self.use_rainfusion:
            if self.dit_fsdp:
                self.pipe.low_noise_model._fsdp_wrapped_module.rainfusion_config = rainfusion_config
                self.pipe.high_noise_model._fsdp_wrapped_module.rainfusion_config = rainfusion_config
            else:
                self.pipe.low_noise_model.rainfusion_config = rainfusion_config
                self.pipe.high_noise_model.rainfusion_config = rainfusion_config
        self.pipe.low_noise_model.freqs_list = None
        self.pipe.high_noise_model.freqs_list = None
        logging.info(f"freqs_list: {self.pipe.low_noise_model.freqs_list}")
        if "t2v" in args.task:
            video = self.pipe.generate(
                request.prompt,
                size=SIZE_CONFIGS[request.size],
                frame_num=request.frame_num,
                shift=request.sample_shift,
                sample_solver=request.sample_solver,
                sampling_steps=request.sample_steps,
                guide_scale=request.sample_guide_scale,
                seed=request.base_seed,
                offload_model=request.offload_model
            )
        else:
            video = self.pipe.generate(
                request.prompt,
                img,
                max_area=MAX_AREA_CONFIGS[request.size],
                frame_num=request.frame_num,
                shift=request.sample_shift,
                sample_solver=request.sample_solver,
                sampling_steps=request.sample_steps,
                guide_scale=request.sample_guide_scale,
                seed=request.base_seed,
                offload_model=request.offload_model)
        stream.synchronize()
        elapsed_time = time.time() - start_time
        if self.rank == 0:
            if request.save_disk_path is None:
                formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
                formatted_prompt = request.prompt.replace(" ", "_").replace("/", "_")[:50]
                suffix = '.mp4'
                request.save_disk_path = f"{request.size.replace('*','x') if sys.platform=='win32' else request.size}_{formatted_prompt}_{formatted_time}" + suffix

                logging.info(f"Saving generated video to {request.save_disk_path}")
            save_video(
                tensor=video[None],
                save_file=request.save_disk_path,
                fps=request.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1))
        del video
        return {
            "message": "Video generated successfully",
            "elapsed_time": f"{elapsed_time:.2f} sec",
            "output": request.save_disk_path
        }

        # except Exception as e:
        #     logging.error(f"Error generating video: {str(e)}")
        #     raise HTTPException(status_code=500, detail=str(e))


class Engine:
    def __init__(self, world_size: int, args):
        # Ensure Ray is initialized
        if not ray.is_initialized():
            ray.init(resources={"NPU": 8})
        
        num_workers = world_size
        self.workers = [
            Generator.remote(args, rank=rank, world_size=world_size)
            for rank in range(num_workers)
        ]
        
    async def generate(self, request: GenerateRequest):
        results = ray.get([
            worker.generate.remote(request)
            for worker in self.workers
        ])

        return next(path for path in results if path is not None) 

@app.post("/generate")
async def generate_image(request: GenerateRequest):
    try:
        # Add input validation
        from generate import _validate_args
        _validate_args(request)
        
        result = await engine.generate(request)
        return result
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(description='Wan2.2 HTTP Service')
    from generate import _parse_args

    args = _parse_args()
    args.world_size = 8
    
    engine = Engine(
        world_size=args.world_size,
        args=args
    )
    
    # Start the server
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=6000)