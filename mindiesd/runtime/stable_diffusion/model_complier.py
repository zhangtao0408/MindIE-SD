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
import torch
import numpy as np
import mindietorch
from mindietorch import _enums
from mindiesd.pipeline.mindie_stablediffusion_pipeline import MindIEStableDiffusionPipeline
from mindiesd.runtime.common.utils import check_owner, path_check
from .background_runtime import BackgroundRuntime, BackgroundRuntimeCache, RuntimeIOInfo
from .model_exporter import ModelExporter


class ModelCompiler:
    def __init__(self, exporter: ModelExporter):
        self.exporter = exporter

    @staticmethod
    def compile_scheduler_impl(pipe: MindIEStableDiffusionPipeline, batch_size: int):
        normalizing_path = path_check(pipe.args.output_dir)
        model = torch.jit.load(os.path.join(normalizing_path, f"ddim/trace/ddim{batch_size}.pt")).eval()
        # 单卡执行采样器compile
        if not pipe.args.parallel:
            pipe.compiled_scheduler = (
                mindietorch.compile(model,
                                    inputs=[mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size // 2,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=False,
                                    truncate_long_and_double=False,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    soc_version=pipe.soc_version,
                                    optimization_level=0))
        # 双卡并行执行采样器compile
        else:
            pipe.compiled_scheduler = (
                mindietorch.compile(model,
                                    inputs=[mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=False,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    soc_version=pipe.soc_version,
                                    optimization_level=0))

    @staticmethod
    def unet_cache_parallel_background(pipe: MindIEStableDiffusionPipeline):
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        unet_cache_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        unet_cache_compiled_path = os.path.join(unet_cache_compiled_dir, f"unet_bs{batch_size}_aie_compile_0.ts")
        unet_skip_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        unet_skip_compiled_path = os.path.join(unet_skip_compiled_dir, f"unet_bs{batch_size}_aie_compile_1.ts")

        runtime_info_cache = RuntimeIOInfo(
            input_shapes=[
                (batch_size,
                 pipe.unet.config.out_channels,
                 pipe.unet.config.sample_size,
                 pipe.unet.config.sample_size),
                (1,),
                (batch_size,
                 pipe.text_encoder.config.max_position_embeddings,
                 pipe.text_encoder.config.hidden_size),
                (1,)
            ],
            input_dtypes=[np.float32, np.int64, np.float32, np.int64],
            output_shapes=[(batch_size,
                            pipe.unet.config.out_channels,
                            pipe.unet.config.sample_size,
                            pipe.unet.config.sample_size),
                           (batch_size, 640, pipe.unet.config.sample_size, pipe.unet.config.sample_size)],
            output_dtypes=[np.float32, np.float32]
        )

        if pipe.args.parallel and hasattr(pipe, 'device_1'):
            pipe.unet_bg_cache = BackgroundRuntimeCache.clone(
                pipe.device_1,
                [unet_cache_compiled_path, unet_skip_compiled_path],
                runtime_info_cache)
            pipe.use_parallel_inferencing = True

    @staticmethod
    def unet_init_parallel_background(self, pipe: MindIEStableDiffusionPipeline):
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        unet_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        unet_compiled_path = os.path.join(unet_compiled_dir, f"unet_bs{batch_size}_aie_compile.ts")
        runtime_info = RuntimeIOInfo(
            input_shapes=[
                (batch_size,
                 pipe.unet.config.out_channels,
                 pipe.unet.config.sample_size,
                 pipe.unet.config.sample_size),
                (1,),
                (batch_size,
                 pipe.text_encoder.config.max_position_embeddings,
                 pipe.text_encoder.config.hidden_size)
            ],
            input_dtypes=[np.float32, np.int64, np.float32],
            output_shapes=[(batch_size,
                            pipe.unet.config.out_channels,
                            pipe.unet.config.sample_size,
                            pipe.unet.config.sample_size)],
            output_dtypes=[np.float32]
        )
        if pipe.args.parallel and hasattr(pipe, 'device_1'):
            pipe.unet_bg = BackgroundRuntime.clone(pipe.device_1, unet_compiled_path, runtime_info)
            pipe.use_parallel_inferencing = True

    def compile_cat(self, pipe: MindIEStableDiffusionPipeline):
        # trace cat模型
        self.exporter.export_cat(pipe)
        # compile cat模型
        batch_size = pipe.args.batch_size * 2
        normalizing_path = path_check(pipe.args.output_dir)
        cat_compiled_dir = os.path.join(normalizing_path, "cat/compile")
        if not os.path.exists(cat_compiled_dir):
            os.makedirs(cat_compiled_dir, mode=0o640)
        if not check_owner(cat_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        cat_compiled_path = os.path.join(cat_compiled_dir, "cat_aie_compile.ts")
        if os.path.exists(cat_compiled_path):
            pipe.compiled_cat = torch.jit.load(cat_compiled_path).eval()
        else:
            model = torch.jit.load(os.path.join(normalizing_path, "cat/trace/cat.pt")).eval()
            pipe.compiled_cat = (
                mindietorch.compile(model,
                                    inputs=[mindietorch.Input((batch_size // 2,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.FLOAT)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    soc_version=pipe.soc_version,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_cat, cat_compiled_path)

    def compile_clip(self, pipe: MindIEStableDiffusionPipeline):
        # trace clip模型
        self.exporter.export_clip(pipe)
        # compile clip模型
        normalizing_path = path_check(pipe.args.output_dir)
        clip_compiled_dir = os.path.join(normalizing_path, "clip/compile")
        if not os.path.exists(clip_compiled_dir):
            os.makedirs(clip_compiled_dir, mode=0o640)
        if not check_owner(clip_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        clip_compiled_path = os.path.join(clip_compiled_dir, f"clip_bs{pipe.args.batch_size}_aie_compile.ts")
        if os.path.exists(clip_compiled_path):
            pipe.compiled_clip_model = torch.jit.load(clip_compiled_path).eval()
        else:
            model = torch.jit.load(
                os.path.join(normalizing_path, f"clip/trace/clip_bs{pipe.args.batch_size}.pt")).eval()
            pipe.compiled_clip_model = (
                mindietorch.compile(model,
                                    inputs=[mindietorch.Input((pipe.args.batch_size,
                                                               pipe.text_encoder.config.max_position_embeddings),
                                                              dtype=mindietorch.dtype.INT64)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    soc_version=pipe.soc_version,
                                    optimization_level=0))
            torch.jit.save(pipe.compiled_clip_model, clip_compiled_path)

    def compile_scheduler(self, pipe: MindIEStableDiffusionPipeline):
        # trace 采样器模型
        if not pipe.args.parallel:
            self.exporter.export_ddim(pipe)
        else:
            self.exporter.export_ddim_parallel(pipe)

        # compile采样器模型
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        scheduler_compiled_dir = os.path.join(normalizing_path, "ddim/compile")
        if not os.path.exists(scheduler_compiled_dir):
            os.makedirs(scheduler_compiled_dir, mode=0o640)
        if not check_owner(scheduler_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        scheduler_compiled_path = os.path.join(scheduler_compiled_dir, f"ddim{batch_size}_aie_compile.ts")
        if os.path.exists(scheduler_compiled_path):
            pipe.compiled_scheduler = torch.jit.load(scheduler_compiled_path).eval()
        else:
            self.compile_scheduler_impl(pipe, batch_size)
            torch.jit.save(pipe.compiled_scheduler, scheduler_compiled_path)

    def compile_vae(self, pipe: MindIEStableDiffusionPipeline):
        # trace vae模型
        self.exporter.export_vae(pipe)
        # compile vae模型
        normalizing_path = path_check(pipe.args.output_dir)
        vae_compiled_dir = os.path.join(normalizing_path, "vae/compile")
        if not os.path.exists(vae_compiled_dir):
            os.makedirs(vae_compiled_dir, mode=0o640)
        if not check_owner(vae_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        vae_compiled_path = os.path.join(vae_compiled_dir, f"vae_bs{pipe.args.batch_size}_aie_compile.ts")
        if os.path.exists(vae_compiled_path):
            pipe.compiled_vae_model = torch.jit.load(vae_compiled_path).eval()
        else:
            model = torch.jit.load(os.path.join(normalizing_path, f"vae/trace/vae_bs{pipe.args.batch_size}.pt")).eval()
            pipe.compiled_vae_model = (
                mindietorch.compile(model,
                                    inputs=[
                                        mindietorch.Input((pipe.args.batch_size,
                                                           pipe.unet.config.out_channels,
                                                           pipe.unet.config.sample_size,
                                                           pipe.unet.config.sample_size),
                                                          dtype=mindietorch.dtype.FLOAT)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=pipe.soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0
                                    ))
            torch.jit.save(pipe.compiled_vae_model, vae_compiled_path)

    def compile_unet_init(self, pipe: MindIEStableDiffusionPipeline):
        # trace unet模型
        self.exporter.export_unet_init(pipe)
        # compile unet模型
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        unet_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        if not os.path.exists(unet_compiled_dir):
            os.makedirs(unet_compiled_dir, mode=0o640)
        if not check_owner(unet_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        unet_compiled_path = os.path.join(unet_compiled_dir, f"unet_bs{batch_size}_aie_compile.ts")
        if os.path.exists(unet_compiled_path):
            pipe.compiled_unet = torch.jit.load(unet_compiled_path).eval()
        else:
            model = torch.jit.load(os.path.join(normalizing_path, f"unet/trace/unet_bs{batch_size}.pt")).eval()
            pipe.compiled_unet = (
                mindietorch.compile(model,
                                    inputs=[mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size,
                                                               pipe.text_encoder.config.max_position_embeddings,
                                                               pipe.text_encoder.config.hidden_size),
                                                              dtype=mindietorch.dtype.FLOAT)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=pipe.soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0
                                    ))
            torch.jit.save(pipe.compiled_unet, unet_compiled_path)

    def compile_unet_cache(self, pipe: MindIEStableDiffusionPipeline):
        # trace unet_cache模型
        self.exporter.export_unet_cache(pipe, 0)
        # compile unet_cache模型
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        unet_cache_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        if not os.path.exists(unet_cache_compiled_dir):
            os.makedirs(unet_cache_compiled_dir, mode=0o640)
        if not check_owner(unet_cache_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        unet_cache_compiled_path = os.path.join(unet_cache_compiled_dir, f"unet_bs{batch_size}_aie_compile_0.ts")
        if os.path.exists(unet_cache_compiled_path):
            pipe.compiled_unet_cache = torch.jit.load(unet_cache_compiled_path).eval()
        else:
            unet_cache = torch.jit.load(os.path.join(normalizing_path, f"unet/trace/unet_bs{batch_size}_0.pt")).eval()

            pipe.compiled_unet_cache = (
                mindietorch.compile(unet_cache,
                                    inputs=[mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size,
                                                               pipe.text_encoder.config.max_position_embeddings,
                                                               pipe.text_encoder.config.hidden_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=False,
                                    truncate_long_and_double=True,
                                    soc_version=pipe.soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0
                                    ))
            torch.jit.save(pipe.compiled_unet_cache, unet_cache_compiled_path)

    def compile_unet_skip(self, pipe: MindIEStableDiffusionPipeline):
        # trace unet_skip模型
        self.exporter.export_unet_cache(pipe, 1)
        # compile unet_skip模型
        if pipe.args.parallel:
            batch_size = pipe.args.batch_size
        else:
            batch_size = pipe.args.batch_size * 2

        normalizing_path = path_check(pipe.args.output_dir)
        unet_skip_compiled_dir = os.path.join(normalizing_path, "unet/compile")
        if not os.path.exists(unet_skip_compiled_dir):
            os.makedirs(unet_skip_compiled_dir, mode=0o640)
        if not check_owner(unet_skip_compiled_dir):
            raise RuntimeError("The path is not owned by current user or root.")

        unet_skip_compiled_path = os.path.join(unet_skip_compiled_dir, f"unet_bs{batch_size}_aie_compile_1.ts")
        if os.path.exists(unet_skip_compiled_path):
            pipe.compiled_unet_skip = torch.jit.load(unet_skip_compiled_path).eval()
        else:
            unet_skip = torch.jit.load(
                os.path.join(pipe.args.output_dir,
                             f"unet/trace/unet_bs{batch_size}_1.pt")
            ).eval()

            pipe.compiled_unet_skip = (
                mindietorch.compile(unet_skip,
                                    inputs=[mindietorch.Input((batch_size,
                                                               pipe.unet.config.out_channels,
                                                               pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size,
                                                               pipe.text_encoder.config.max_position_embeddings,
                                                               pipe.text_encoder.config.hidden_size),
                                                              dtype=mindietorch.dtype.FLOAT),
                                            mindietorch.Input((1,),
                                                              dtype=mindietorch.dtype.INT64),
                                            mindietorch.Input((batch_size,
                                                               640, pipe.unet.config.sample_size,
                                                               pipe.unet.config.sample_size),
                                                              dtype=mindietorch.dtype.FLOAT)],
                                    allow_tensor_replace_int=True,
                                    require_full_compilation=True,
                                    truncate_long_and_double=True,
                                    soc_version=pipe.soc_version,
                                    precision_policy=_enums.PrecisionPolicy.FP16,
                                    optimization_level=0
                                    ))
            torch.jit.save(pipe.compiled_unet_skip, unet_skip_compiled_path)

    def compile_model(self, pipe: MindIEStableDiffusionPipeline):
        self.compile_clip(pipe)
        self.compile_vae(pipe)

        if not pipe.args.parallel:
            self.compile_cat(pipe)
        self.compile_scheduler(pipe)

        if not pipe.args.use_cache:
            self.compile_unet_init(pipe)
            if pipe.args.parallel:
                self.unet_init_parallel_background(pipe)
        else:
            self.compile_unet_cache(pipe)
            self.compile_unet_skip(pipe)
            if pipe.args.parallel:
                self.unet_cache_parallel_background(pipe)
