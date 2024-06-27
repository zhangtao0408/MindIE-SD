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

import os
import logging
import math
import torch
import mindietorch
from mindietorch import _enums
from mindiesd.pipeline.mindie_stablediffusion_xl_pipeline import MindIEStableDiffusionXLPipeline
from mindiesd.runtime.common.utils import path_check, mkdir_path
from .xl_model_exporter import XLModelExporter

# 动态shape支持的分辨率
MIN_BATCH, MAX_BATCH = 1, 32
MIN_HEIGHT, MAX_HEIGHT = 512 // 8, 1024 // 8
MIN_WIDTH, MAX_WIDTH = 512 // 8, 1664 // 8
# 动态分档支持的分辨率
HEIGHTS = [1024, 512]
WIDTHS = [1024, 512]


class XLModelCompiler:
    def __init__(self, exporter: XLModelExporter):
        self.exporter = exporter
        self.unet_compiled_path = None
        self.unet_cache_compiled_path = None
        self.unet_skip_compiled_path = None

    @staticmethod
    def compile_clip_impl(pipe, model, inputs, clip_compiled_path, soc_version):
        if os.path.exists(clip_compiled_path):
            pipe.compiled_clip_model = torch.jit.load(clip_compiled_path).eval()
        else:
            pipe.compiled_clip_model = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=False,
                                    truncate_long_and_double=False,
                                    min_block_size=1,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_clip_model, clip_compiled_path)

    def compile_clip(self, pipe: MindIEStableDiffusionXLPipeline):
        global MIN_BATCH, MAX_BATCH
        flag, batch_size = pipe.args.flag, pipe.args.batch_size
        height, width = pipe.args.height, pipe.args.width
        normalizing_path = path_check(pipe.args.output_dir)
        # trace clip模型
        clip_trace_dir = os.path.join(normalizing_path, "clip/trace")
        mkdir_path(clip_trace_dir)

        clip_pt_path = os.path.join(clip_trace_dir, f"clip_bs{batch_size}.pt")
        clip2_pt_path = os.path.join(clip_trace_dir, f"clip2_bs{batch_size}.pt")
        self.exporter.export_clip(pipe, batch_size, clip_pt_path, clip2_pt_path)
        # compile clip模型
        clip_compiled_dir = os.path.join(normalizing_path, "clip/compile")
        mkdir_path(clip_compiled_dir)

        clip1_compiled_static_path = os.path.join(clip_compiled_dir,
                                                  f"clip_bs{batch_size}_compile_static_{height}x{width}.ts")
        clip2_compiled_static_path = os.path.join(clip_compiled_dir,
                                                  f"clip2_bs{batch_size}_compile_static_{height}x{width}.ts")
        clip1_compiled_path = os.path.join(clip_compiled_dir, f"clip_bs{batch_size}_compile.ts")
        clip2_compiled_path = os.path.join(clip_compiled_dir, f"clip2_bs{batch_size}_compile.ts")
        clip1_compiled_dynamic_path = os.path.join(clip_compiled_dir, f"clip_compile_dynamic.ts")
        clip2_compiled_dynamic_path = os.path.join(clip_compiled_dir, f"clip2_compile_dynamic.ts")

        encoder_model = pipe.text_encoder
        max_position_embeddings = encoder_model.config.max_position_embeddings
        # compile
        if flag == 0:
            if not os.path.exists(clip1_compiled_static_path):
                model = torch.jit.load(clip_pt_path).eval()
                inputs = [mindietorch.Input((batch_size, max_position_embeddings), dtype=mindietorch.dtype.INT64)]
                self.compile_clip_impl(model, inputs, clip1_compiled_static_path, pipe.soc_version)
            if not os.path.exists(clip2_compiled_static_path):
                model = torch.jit.load(clip2_pt_path).eval()
                inputs = [mindietorch.Input((batch_size, max_position_embeddings), dtype=mindietorch.dtype.INT64)]
                self.compile_clip_impl(model, inputs, clip2_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            if not os.path.exists(clip1_compiled_path):
                model = torch.jit.load(clip_pt_path).eval()
                inputs = [mindietorch.Input((batch_size, max_position_embeddings), dtype=mindietorch.dtype.INT64)]
                self.compile_clip_impl(model, inputs, clip1_compiled_path, pipe.soc_version)
            if not os.path.exists(clip2_compiled_path):
                model = torch.jit.load(clip2_pt_path).eval()
                inputs = [mindietorch.Input((batch_size, max_position_embeddings), dtype=mindietorch.dtype.INT64)]
                self.compile_clip_impl(model, inputs, clip2_compiled_path, pipe.soc_version)
        elif flag == 2:
            min_shape = (MIN_BATCH, max_position_embeddings)
            max_shape = (MAX_BATCH, max_position_embeddings)
            if not os.path.exists(clip1_compiled_dynamic_path):
                inputs = []
                inputs.append(
                    mindietorch.Input(min_shape=min_shape, max_shape=max_shape, dtype=mindietorch.dtype.INT64))
                model = torch.jit.load(clip_pt_path).eval()
                self.compile_clip_impl(model, inputs, clip1_compiled_dynamic_path, pipe.soc_version)
            if not os.path.exists(clip2_compiled_dynamic_path):
                inputs = []
                inputs.append(
                    mindietorch.Input(min_shape=min_shape, max_shape=max_shape, dtype=mindietorch.dtype.INT64))
                model = torch.jit.load(clip2_pt_path).eval()
                self.compile_clip_impl(model, inputs, clip2_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_vae_impl(pipe, model, inputs, vae_compiled_path, soc_version):
        if os.path.exists(vae_compiled_path):
            pipe.compiled_vae_model = torch.jit.load(vae_compiled_path).eval()
        else:
            pipe.compiled_vae_model = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_vae_model, vae_compiled_path)

    def compile_vae(self, pipe: MindIEStableDiffusionXLPipeline):
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        flag, batch_size = pipe.args.flag, pipe.args.batch_size
        height_size, width_size = pipe.args.height // 8, pipe.args.width // 8
        normalizing_path = path_check(pipe.args.output_dir)
        height, width = pipe.args.height, pipe.args.width
        # trace vae模型
        vae_trace_dir = os.path.join(normalizing_path, "vae/trace")
        mkdir_path(vae_trace_dir)
        vae_pt_path = os.path.join(vae_trace_dir, f"vae_bs{batch_size}.pt")
        self.exporter.export_vae(pipe, batch_size, vae_pt_path)

        # compile vae模型
        logging.info("Exporting the image decoder...")
        vae_compiled_dir = os.path.join(normalizing_path, "vae/compile")
        mkdir_path(vae_compiled_dir)

        vae_compiled_static_path = os.path.join(vae_compiled_dir,
                                                f"vae_bs{batch_size}_compile_static_{height}x{width}.ts")
        vae_compiled_path = os.path.join(vae_compiled_dir, f"vae_bs{batch_size}_compile.ts")
        vae_compiled_dynamic_path = os.path.join(vae_compiled_dir, f"vae_compile_dynamic.ts")
        unet_model = pipe.unet
        in_channels = unet_model.config.out_channels

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(vae_compiled_static_path):
                model = torch.jit.load(vae_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT)
                ]
                self.compile_vae_impl(model, inputs, vae_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            # 动态dims
            if not os.path.exists(vae_compiled_path):
                model = torch.jit.load(vae_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT)
                    ]
                    inputs.append(inputs_gear)
                self.compile_vae_impl(model, inputs, vae_compiled_path, pipe.soc_version)
        elif flag == 2:
            # 动态shape
            if not os.path.exists(vae_compiled_dynamic_path):
                model = torch.jit.load(vae_pt_path).eval()
                min_shape = (MIN_BATCH, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape = (MAX_BATCH, in_channels, MAX_HEIGHT, MAX_WIDTH)
                inputs = [
                    mindietorch.Input(min_shape=min_shape,
                                      max_shape=max_shape,
                                      dtype=mindietorch.dtype.FLOAT)
                ]
                self.compile_vae_impl(model, inputs, vae_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_unet_init_impl(pipe, model, inputs, unet_init_compiled_path, soc_version):
        if os.path.exists(unet_init_compiled_path):
            pipe.compiled_unet = torch.jit.load(unet_init_compiled_path).eval()
        else:
            pipe.compiled_unet = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_unet_model, unet_init_compiled_path)

    def compile_unet_init(self, pipe):
        logging.info("Exporting the image information creater...")
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        normalizing_path = path_check(pipe.args.output_dir)
        flag, batch_size = pipe.args.flag, pipe.args.batch_size * 2
        height_size, width_size = pipe.args.height // 8, pipe.args.width // 8
        height, width = pipe.args.height, pipe.args.width
        # trace unet_init模型
        unet_init_trace_dir = os.path.join(normalizing_path, "unet/trace")
        mkdir_path(unet_init_trace_dir)
        unet_pt_path = os.path.join(unet_init_trace_dir, f"unet_bs{batch_size}.pt")
        self.exporter.export_unet_init(pipe, batch_size, unet_pt_path)

        # compile unet_init模型
        unet_init_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        mkdir_path(unet_init_compiled_dir)
        unet_compiled_static_path = os.path.join(unet_init_compiled_dir,
                                                 f"unet_bs{batch_size}_compile_static_{height}x{width}.ts")
        unet_compiled_path = os.path.join(unet_init_compiled_dir, f"unet_bs{batch_size}_compile.ts")
        unet_compiled_dynamic_path = os.path.join(unet_init_compiled_dir, f"unet_compile_dynamic.ts")

        unet_model = pipe.unet
        encoder_model = pipe.text_encoder
        encoder_model_2 = pipe.text_encoder_2

        in_channels = unet_model.config.in_channels
        encoder_hidden_size_2 = encoder_model_2.config.hidden_size
        encoder_hidden_size = encoder_model.config.hidden_size + encoder_hidden_size_2
        max_position_embeddings = encoder_model.config.max_position_embeddings

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(unet_compiled_static_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, encoder_hidden_size_2),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT)
                ]
                self.compile_unet_init_impl(pipe, model, inputs, unet_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            if not os.path.exists(unet_compiled_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, encoder_hidden_size_2),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT)]
                    inputs.append(inputs_gear)
                self.compile_unet_init_impl(pipe, model, inputs, unet_compiled_path, pipe.soc_version)
        elif flag == 2:
            if not os.path.exists(unet_compiled_dynamic_path):
                model = torch.jit.load(unet_pt_path).eval()
                min_shape_1 = (MIN_BATCH * 2, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_1 = (MAX_BATCH * 2, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_2, max_shape_2 = (1,), (1,)
                min_shape_3 = (MIN_BATCH * 2, max_position_embeddings, encoder_hidden_size)
                max_shape_3 = (MAX_BATCH * 2, max_position_embeddings, encoder_hidden_size)
                min_shape_4 = (MIN_BATCH * 2, encoder_hidden_size_2)
                max_shape_4 = (MAX_BATCH * 2, encoder_hidden_size_2)
                min_shape_5 = (MIN_BATCH * 2, 6)
                max_shape_5 = (MAX_BATCH * 2, 6)
                inputs = [
                    mindietorch.Input(min_shape=min_shape_1, max_shape=max_shape_1, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_2, max_shape=max_shape_2, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_3, max_shape=max_shape_3, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_4, max_shape=max_shape_4, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_5, max_shape=max_shape_5, dtype=mindietorch.dtype.FLOAT),
                ]
                self.compile_unet_init_impl(pipe, model, inputs, unet_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_unet_cache_impl(pipe, model, inputs, unet_compiled_path, soc_version):
        if os.path.exists(unet_compiled_path):
            pipe.compiled_unet_cache = torch.jit.load(unet_compiled_path).eval()
        else:
            pipe.compiled_unet_cache = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=False,
                                    truncate_long_and_double=False,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_unet_cache, unet_compiled_path)

    def compile_unet_cache(self, pipe):
        logging.info("Exporting the image information creater...")
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        normalizing_path = path_check(pipe.args.output_dir)
        if pipe.args.parallel:
            parallel = "parallel_"
            batch_size = pipe.args.batch_size
        else:
            parallel = ""
            batch_size = pipe.args.batch_size * 2
        flag = pipe.args.flag
        height_size, width_size = pipe.args.height // 8, pipe.args.width // 8
        height, width = pipe.args.height, pipe.args.width
        # trace unet_cache模型
        unet_cache_trace_dir = os.path.join(normalizing_path, "unet/trace")
        mkdir_path(unet_cache_trace_dir)
        unet_pt_path = os.path.join(unet_cache_trace_dir, f"unet_bs{batch_size}_0.pt")
        self.exporter.export_unet_cache(pipe, unet_pt_path, batch_size)

        # compile unet_cache模型
        unet_cache_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        mkdir_path(unet_cache_compiled_dir)
        unet_compiled_static_path = os.path.join(
            unet_cache_compiled_dir,
            f"unet_bs{batch_size}_{parallel}compile_0_static_{height}x{width}.ts"
        )
        unet_compiled_path = os.path.join(unet_cache_compiled_dir, f"unet_bs{batch_size}_{parallel}compile_0.ts")
        unet_compiled_dynamic_path = os.path.join(unet_cache_compiled_dir, f"unet_{parallel}compile_0_dynamic.ts")

        unet_model = pipe.unet
        encoder_model = pipe.text_encoder
        encoder_model_2 = pipe.text_encoder_2

        in_channels = unet_model.config.in_channels
        encoder_hidden_size_2 = encoder_model_2.config.hidden_size
        encoder_hidden_size = encoder_model.config.hidden_size + encoder_hidden_size_2
        max_position_embeddings = encoder_model.config.max_position_embeddings

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(unet_compiled_static_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, encoder_hidden_size_2),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                ]
                self.compile_unet_cache_impl(pipe, model, inputs, unet_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            # 动态dims
            if not os.path.exists(unet_compiled_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, encoder_hidden_size_2),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                    ]
                    inputs.append(inputs_gear)
                self.compile_unet_cache_impl(pipe, model, inputs, unet_compiled_path, pipe.soc_version)
        elif flag == 2:
            if not os.path.exists(unet_compiled_dynamic_path):
                model = torch.jit.load(unet_pt_path).eval()
                if pipe.args.parallel:
                    min_batch_temp, max_batch_temp = MIN_BATCH, MAX_BATCH
                else:
                    min_batch_temp, max_batch_temp = MIN_BATCH * 2, MAX_BATCH * 2
                min_shape_1 = (min_batch_temp, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_1 = (max_batch_temp, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_2, max_shape_2 = (1,), (1,)
                min_shape_3 = (min_batch_temp, max_position_embeddings, encoder_hidden_size)
                max_shape_3 = (max_batch_temp, max_position_embeddings, encoder_hidden_size)
                min_shape_4 = (min_batch_temp, encoder_hidden_size_2)
                max_shape_4 = (max_batch_temp, encoder_hidden_size_2)
                min_shape_5 = (min_batch_temp, 6)
                max_shape_5 = (max_batch_temp, 6)
                min_shape_6, max_shape_6 = (1,), (1,)
                inputs = [
                    mindietorch.Input(min_shape=min_shape_1, max_shape=max_shape_1, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_2, max_shape=max_shape_2, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_3, max_shape=max_shape_3, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_4, max_shape=max_shape_4, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_5, max_shape=max_shape_5, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_6, max_shape=max_shape_6, dtype=mindietorch.dtype.INT64)
                ]
                self.compile_unet_cache_impl(pipe, model, inputs, unet_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_unet_skip_impl(pipe, model, inputs, unet_compiled_path, soc_version):
        if os.path.exists(unet_compiled_path):
            pipe.compiled_unet_skip = torch.jit.load(unet_compiled_path).eval()
        else:
            pipe.compiled_unet_skip = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_unet_skip, unet_compiled_path)

    def compile_unet_skip(self, pipe):
        logging.info("Exporting the image information creater...")
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        normalizing_path = path_check(pipe.args.output_dir)
        if pipe.args.parallel:
            parallel = "parallel_"
            batch_size = pipe.args.batch_size
        else:
            parallel = ""
            batch_size = pipe.args.batch_size * 2
        flag = pipe.args.flag
        height_size, width_size = pipe.args.height // 8, pipe.args.width // 8
        height, width = pipe.args.height, pipe.args.width

        # trace unet_skip模型
        unet_skip_trace_dir = os.path.join(normalizing_path, "unet/trace")
        mkdir_path(unet_skip_trace_dir)
        unet_pt_path = os.path.join(unet_skip_trace_dir, f"unet_bs{batch_size}_1.pt")

        # compile unet_skip模型
        unet_skip_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        mkdir_path(unet_skip_compiled_dir)
        unet_compiled_static_path = os.path.join(
            unet_skip_compiled_dir,
            f"unet_bs{batch_size}_{parallel}compile_1_static_{height}x{width}.ts"
        )
        unet_compiled_path = os.path.join(unet_skip_compiled_dir, f"unet_bs{batch_size}_{parallel}compile_1.ts")
        unet_compiled_dynamic_path = os.path.join(unet_skip_compiled_dir, f"unet_{parallel}compile_1_dynamic.ts")

        unet_model = pipe.unet
        encoder_model = pipe.text_encoder
        encoder_model_2 = pipe.text_encoder_2
        in_channels = unet_model.config.in_channels
        encoder_hidden_size_2 = encoder_model_2.config.hidden_size
        encoder_hidden_size = encoder_model.config.hidden_size + encoder_hidden_size_2
        max_position_embeddings = encoder_model.config.max_position_embeddings

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(unet_compiled_static_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, encoder_hidden_size_2),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size, 1280, math.ceil(height_size / 2), math.ceil(width_size / 2)),
                                      dtype=mindietorch.dtype.FLOAT)]
                self.compile_unet_skip_impl(pipe, model, inputs, unet_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            # 动态dims
            if not os.path.exists(unet_compiled_path):
                model = torch.jit.load(unet_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input((batch_size, max_position_embeddings, encoder_hidden_size),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, encoder_hidden_size_2),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, 6), dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input(
                            (batch_size, 1280, math.ceil(height // 8 / 2), math.ceil(width // 8 / 2)),
                            dtype=mindietorch.dtype.FLOAT)]
                    inputs.append(inputs_gear)
                self.compile_unet_skip_impl(pipe, model, inputs, unet_compiled_path, pipe.soc_version)
        elif flag == 2:
            if not os.path.exists(unet_compiled_dynamic_path):
                model = torch.jit.load(unet_pt_path).eval()
                if pipe.args.parallel:
                    min_batch_temp, max_batch_temp = MIN_BATCH, MAX_BATCH
                else:
                    min_batch_temp, max_batch_temp = MIN_BATCH * 2, MAX_BATCH * 2
                min_shape_1 = (min_batch_temp, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_1 = (max_batch_temp, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_2, max_shape_2 = (1,), (1,)
                min_shape_3 = (min_batch_temp, max_position_embeddings, encoder_hidden_size)
                max_shape_3 = (max_batch_temp, max_position_embeddings, encoder_hidden_size)
                min_shape_4 = (min_batch_temp, encoder_hidden_size_2)
                max_shape_4 = (max_batch_temp, encoder_hidden_size_2)
                min_shape_5 = (min_batch_temp, 6)
                max_shape_5 = (max_batch_temp, 6)
                min_shape_6, max_shape_6 = (1,), (1,)
                min_shape_7 = (min_batch_temp, 1280, math.ceil(MIN_HEIGHT / 2), math.ceil(MIN_WIDTH / 2))
                max_shape_7 = (max_batch_temp, 1280, math.ceil(MAX_HEIGHT / 2), math.ceil(MAX_WIDTH / 2))
                inputs = [
                    mindietorch.Input(min_shape=min_shape_1, max_shape=max_shape_1, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_2, max_shape=max_shape_2, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_3, max_shape=max_shape_3, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_4, max_shape=max_shape_4, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_5, max_shape=max_shape_5, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_6, max_shape=max_shape_6, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_7, max_shape=max_shape_7, dtype=mindietorch.dtype.FLOAT)
                ]
                self.compile_unet_skip_impl(pipe, model, inputs, unet_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_ddim_parallel_impl(pipe, model, inputs, scheduler_compiled_path, soc_version):
        if os.path.exists(scheduler_compiled_path):
            pipe.compiled_unet_skip = torch.jit.load(scheduler_compiled_path).eval()
        else:
            pipe.compiled_scheduler = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=False,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_scheduler, scheduler_compiled_path)

    def compile_ddim_parallel(self, pipe):
        logging.info("Exporting the ddim...")
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        normalizing_path = path_check(pipe.args.output_dir)

        flag, batch_size = pipe.args.flag, pipe.args.batch_size
        height_size, width_size = pipe.args.height // 8, pipe.args.width // 8
        height, width = pipe.args.height, pipe.args.width

        # trace ddim模型
        ddim_trace_dir = os.path.join(normalizing_path, "ddim/trace")
        mkdir_path(ddim_trace_dir)
        ddim_pt_path = os.path.join(ddim_trace_dir, f"ddim_bs{batch_size}.pt")
        self.exporter.export_ddim_parallel(pipe, ddim_pt_path, batch_size)

        # compile ddim模型
        ddim_compiled_dir = os.path.join(normalizing_path, "ddim/compile")
        mkdir_path(ddim_compiled_dir)

        scheduler_compiled_static_path = os.path.join(
            ddim_compiled_dir,
            f"ddim_bs{batch_size}_parallel_compile_static_{height}x{width}.ts"
        )
        scheduler_compiled_path = os.path.join(ddim_compiled_dir, f"ddim_bs{batch_size}_parallel_compile.ts")
        scheduler_compiled_dynamic_path = os.path.join(ddim_compiled_dir, f"ddim_parallel_compile_dynamic.ts")
        in_channels = 4

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(scheduler_compiled_static_path):
                model = torch.jit.load(ddim_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                ]
                self.compile_ddim_parallel_impl(pipe, model, inputs, scheduler_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            # 动态dims
            if not os.path.exists(scheduler_compiled_path):
                model = torch.jit.load(ddim_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                    ]
                    inputs.append(inputs_gear)
                self.compile_ddim_parallel_impl(pipe, model, inputs, scheduler_compiled_path, pipe.soc_version)
        elif flag == 2:
            if not os.path.exists(scheduler_compiled_dynamic_path):
                model = torch.jit.load(ddim_pt_path).eval()
                min_shape_1 = (MIN_BATCH, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_1 = (MAX_BATCH, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_2 = (MIN_BATCH, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_2 = (MAX_BATCH, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_3, max_shape_3 = (1,), (1,)
                min_shape_4 = (MIN_BATCH, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_4 = (MAX_BATCH, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_5, max_shape_5 = (1,), (1,)
                inputs = [
                    mindietorch.Input(min_shape=min_shape_1, max_shape=max_shape_1, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_2, max_shape=max_shape_2, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_3, max_shape=max_shape_3, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_4, max_shape=max_shape_4, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_5, max_shape=max_shape_5, dtype=mindietorch.dtype.INT64)]
                self.compile_ddim_parallel_impl(pipe, model, inputs, scheduler_compiled_dynamic_path, pipe.soc_version)

    @staticmethod
    def compile_ddim_impl(pipe, model, inputs, scheduler_compiled_path, soc_version):
        if os.path.exists(scheduler_compiled_path):
            pipe.compiled_unet_skip = torch.jit.load(scheduler_compiled_path).eval()
        else:
            pipe.compiled_scheduler = (
                mindietorch.compile(model,
                                    inputs=inputs,
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=False,
                                    soc_version=soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_scheduler, scheduler_compiled_path)

    def compile_ddim(self, pipe, args):
        logging.info("Exporting the ddim...")
        global MIN_BATCH, MAX_BATCH, MIN_HEIGHT, MAX_HEIGHT, MIN_WIDTH, MAX_WIDTH
        normalizing_path = path_check(pipe.args.output_dir)
        flag, batch_size = args.flag, args.batch_size * 2
        height_size, width_size = args.height // 8, args.width // 8

        # trace ddim模型
        ddim_trace_dir = os.path.join(normalizing_path, "ddim/trace")
        mkdir_path(ddim_trace_dir)
        ddim_pt_path = os.path.join(ddim_trace_dir, f"ddim_bs{batch_size}.pt")
        self.exporter.export_ddim(pipe, ddim_pt_path, batch_size)

        # compile ddim模型
        ddim_compiled_dir = os.path.join(normalizing_path, "ddim/compile")
        mkdir_path(ddim_compiled_dir)
        scheduler_compiled_static_path = \
            os.path.join(ddim_compiled_dir, f"ddim_bs{batch_size}_compile_static_{args.height}x{args.width}.ts")
        scheduler_compiled_path = os.path.join(ddim_compiled_dir, f"ddim_bs{batch_size}_compile.ts")
        scheduler_compiled_dynamic_path = os.path.join(ddim_compiled_dir, f"ddim_compile_dynamic.ts")
        in_channels = 4

        # compile
        if flag == 0:
            # 静态
            if not os.path.exists(scheduler_compiled_static_path):
                model = torch.jit.load(ddim_pt_path).eval()
                inputs = [
                    mindietorch.Input((batch_size, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                    mindietorch.Input((batch_size // 2, in_channels, height_size, width_size),
                                      dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                ]
                self.compile_ddim_impl(pipe, model, inputs, scheduler_compiled_static_path, pipe.soc_version)
        elif flag == 1:
            # 动态dims
            if not os.path.exists(scheduler_compiled_path):
                model = torch.jit.load(ddim_pt_path).eval()
                inputs = []
                for height, width in zip(HEIGHTS, WIDTHS):
                    inputs_gear = [
                        mindietorch.Input((batch_size, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64),
                        mindietorch.Input((batch_size // 2, in_channels, height // 8, width // 8),
                                          dtype=mindietorch.dtype.FLOAT),
                        mindietorch.Input((1,), dtype=mindietorch.dtype.INT64)
                    ]
                    inputs.append(inputs_gear)
                self.compile_ddim_impl(pipe, model, inputs, scheduler_compiled_path, pipe.soc_version)
        elif flag == 2:
            if not os.path.exists(scheduler_compiled_dynamic_path):
                model = torch.jit.load(ddim_pt_path).eval()
                min_shape_1 = (MIN_BATCH * 2, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_1 = (MAX_BATCH * 2, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_2, max_shape_2 = (1,), (1,)
                min_shape_3 = (MIN_BATCH, in_channels, MIN_HEIGHT, MIN_WIDTH)
                max_shape_3 = (MAX_BATCH, in_channels, MAX_HEIGHT, MAX_WIDTH)
                min_shape_4, max_shape_4 = (1,), (1,)
                inputs = [
                    mindietorch.Input(min_shape=min_shape_1, max_shape=max_shape_1, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_2, max_shape=max_shape_2, dtype=mindietorch.dtype.INT64),
                    mindietorch.Input(min_shape=min_shape_3, max_shape=max_shape_3, dtype=mindietorch.dtype.FLOAT),
                    mindietorch.Input(min_shape=min_shape_4, max_shape=max_shape_4, dtype=mindietorch.dtype.INT64)
                ]
                self.compile_ddim_impl(pipe, model, inputs, scheduler_compiled_dynamic_path, pipe.soc_version)
