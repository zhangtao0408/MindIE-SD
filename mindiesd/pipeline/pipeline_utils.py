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


import os
import inspect
import logging
import importlib
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from tqdm import tqdm

from ..config_utils import ConfigMixin
from ..utils import file_utils, logger, ParametersInvalid


PIPELINE_CONFIG_NAME = "model_index.json"
OPEN_SORA_DEFAULT_VIDEO_FRAME = 32
OPEN_SORA_DEFAULT_IMAGE_SIZE = (720, 1280)
OPEN_SORA_DEFAULT_FPS = 8
ENABLE_SEQUENCE_PARALLELISM_DEFAULT_VALUE = False

VAE = 'vae'
TEXT_ENCODER = 'text_encoder'
TOKENIZER = 'tokenizer'
TRANSFORMER = 'transformer'
SCHEDULER = 'scheduler'
NUM_FRAMES = 'num_frames'
IMAGE_SIZE = 'image_size'
ENABLE_SEQUENCE_PARALLELISM = 'enable_sequence_parallelism'
FPS = 'fps'
DTYPE = 'dtype'
SET_PATCH_PARALLEL = 'set_patch_parallel'
FROM_PRETRAINED = 'from_pretrained'
logger = logging.getLogger(__name__)  # init python log

key_default_values = {NUM_FRAMES: OPEN_SORA_DEFAULT_VIDEO_FRAME, IMAGE_SIZE: OPEN_SORA_DEFAULT_IMAGE_SIZE,
                      FPS: OPEN_SORA_DEFAULT_FPS,
                      ENABLE_SEQUENCE_PARALLELISM: ENABLE_SEQUENCE_PARALLELISM_DEFAULT_VALUE,
                      SET_PATCH_PARALLEL: False, "dtype": torch.bfloat16}


class OpenSoraPipeline(ConfigMixin):
    r"""
    Base class for all OpenSora pipelines.
    The OpenSoraPipeline class is mainly provides `from_pretrained` method to
    initialize the OpenSora pipeline components from `config_name` file,
    and loads the weights of the components from `model_path` directory.
    """

    config_name = PIPELINE_CONFIG_NAME

    def __init__(self):
        super().__init__()

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        r"""
        The from_pretrained class method is used to initialize the OpenSora pipeline components
        and loads the weights of the components from the model directory.

        Args:
            model_path (str): The path to the model directory.
            **kwargs: Additional keyword arguments for the pipeline components.

        Returns:
            OpenSoraPipeline: The initialized OpenSora pipeline.
        """
        [num_frames, image_size, fps, enable_sequence_parallelism, use_quant, set_patch_parallel, dtype] =\
            _get_values_from_kwargs(kwargs, key_default_values)
        file_utils.check_path_is_none(model_path)
        init_dict, _ = cls.load_config(model_path, **kwargs)

        init_list = [VAE, TEXT_ENCODER, TOKENIZER, TRANSFORMER, SCHEDULER]
        pipe_init_dict = {}

        all_parameters = inspect.signature(cls.__init__).parameters

        required_param = {k: v for k, v in all_parameters.items() if v.default == inspect.Parameter.empty}
        expected_modules = set(required_param.keys()) - {"self"}
        # init the module from kwargs
        passed_module = {k: kwargs.pop(k) for k in expected_modules if k in kwargs}

        for key in tqdm(init_list, desc="Loading open-sora-pipeline compenents"):
            if key not in init_dict:
                raise ValueError(f"Failed to obtain the key:{key} from the initial configuration!")
            if key in passed_module:
                pipe_init_dict[key] = passed_module.pop(key)
            else:
                modules, cls_name = init_dict[key]
                if modules == "mindiesd":
                    library = importlib.import_module("opensora")
                else:
                    library = importlib.import_module(modules)
                class_obj = getattr(library, cls_name)

                sub_folder = os.path.join(model_path, key)

                from_pretrained = kwargs.pop(FROM_PRETRAINED, sub_folder)

                if key == TRANSFORMER:
                    _check(pipe_init_dict)
                    latent_size = pipe_init_dict.get(VAE).get_latent_size((num_frames, *image_size))
                    in_channels = pipe_init_dict.get(VAE).out_channels
                    caption_channels = pipe_init_dict.get(TEXT_ENCODER).config.d_model
                    pipe_init_dict[key] = class_obj.from_pretrained(sub_folder, input_size=latent_size,
                        in_channels=in_channels, caption_channels=caption_channels,
                        enable_sequence_parallelism=enable_sequence_parallelism, dtype=dtype, **kwargs)
                else:
                    initializer = _get_initializers().get(key, init_default)
                    pipe_init_dict[key] = initializer(class_obj, sub_folder, from_pretrained,
                                                      set_patch_parallel, dtype=dtype, **kwargs)

        pipe_init_dict[NUM_FRAMES] = num_frames
        pipe_init_dict[IMAGE_SIZE] = image_size
        pipe_init_dict[FPS] = fps
        pipe_init_dict[DTYPE] = dtype

        return cls(**pipe_init_dict)


def _get_values_from_kwargs(kwargs, key_values:dict):
    ret_key_values = []
    for key, value in key_values.items():
        ret_key_values.append(kwargs.pop(key, value))
    return ret_key_values


def _get_initializers():
    initializers = {
        TEXT_ENCODER: init_text_encoder, SCHEDULER: init_scheduler,
        VAE: init_vae, TOKENIZER: init_default
    }
    return initializers


def _check(pipe_init_dict):
    if pipe_init_dict.get(VAE) is None:
        raise ValueError("Failed to get the module 'vae' from the initialization list!")
    if not hasattr(pipe_init_dict.get(VAE), 'get_latent_size'):
        raise ValueError("Vae has no attribute 'get_latent_size'!")
    if pipe_init_dict.get(TEXT_ENCODER) is None:
        raise ValueError("Failed to get the module 'text_encoder' from the initialization list!")


def init_text_encoder(class_obj, sub_folder, from_pretrained, set_patch_parallel, **kwargs):
    file_utils.check_file_under_dir(sub_folder)
    return class_obj.from_pretrained(sub_folder, local_files_only=True).to(kwargs.get(DTYPE))


def init_scheduler(class_obj, sub_folder, from_pretrained, set_patch_parallel, **kwargs):
    return class_obj.from_config(sub_folder)


def init_vae(class_obj, sub_folder, from_pretrained, set_patch_parallel, **kwargs):
    vae = class_obj.from_pretrained(sub_folder,
                                    from_pretrained=from_pretrained,
                                    set_patch_parallel=set_patch_parallel,
                                    **kwargs)
    vae.to(kwargs.get(DTYPE))
    return vae


def init_default(class_obj, sub_folder, from_pretrained, set_patch_parallel, **kwargs):
    file_utils.check_file_under_dir(sub_folder)
    return class_obj.from_pretrained(sub_folder, local_files_only=True, **kwargs)


class DiffusionPipeline(ConfigMixin):
    config_name = PIPELINE_CONFIG_NAME

    def __init__(self):
        super().__init__()

    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        real_path = os.path.abspath(model_path)
        if not (os.path.exists(real_path) and os.path.isdir(real_path)):
            raise ValueError("model path is invalid!")

        init_dict, config_dict = cls.load_config(real_path, **kwargs)

        all_parameters = inspect.signature(cls.__init__).parameters
        required_param = {k: v for k, v in all_parameters.items() if v.default is inspect.Parameter.empty}

        # init the module from kwargs
        passed_module = {k: kwargs.pop(k) for k in required_param if k in kwargs}
        from_diffusers = None if '_diffusers_version' not in config_dict else config_dict['_diffusers_version']
        for key, item in tqdm(init_dict.items(), desc="Loading pipeline components..."):
            modules, cls_name = item
            if key in passed_module:
                init_dict[key] = passed_module.pop(key)
            else:
                if from_diffusers is not None:
                    try:
                        library = importlib.import_module("mindiesd")
                    except ImportError:
                        logger.warning(f"Unable to import {cls_name} from mindiesd. Please use diffuser.")
                        library = importlib.import_module(modules)
                else:
                    library = importlib.import_module(modules)
                class_obj = getattr(library, cls_name)
                sub_folder = os.path.join(real_path, key)
                init_dict[key] = class_obj.from_pretrained(sub_folder, **kwargs)
        return cls(**init_dict)


def rescale_noise_cfg(noise_cfg, noise_pred_text, guidance_rescale=0.0):

    std_text = noise_pred_text.std(dim=list(range(1, noise_pred_text.ndim)), keepdim=True)
    std_cfg = noise_cfg.std(dim=list(range(1, noise_cfg.ndim)), keepdim=True)
    # rescale the results from guidance (fixes overexposure)
    noise_pred_rescaled = noise_cfg * (std_text / std_cfg)
    # mix with the original results from guidance by factor guidance_rescale to avoid "plain looking" images
    noise_cfg = guidance_rescale * noise_pred_rescaled + (1 - guidance_rescale) * noise_cfg
    return noise_cfg


def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):


    if timesteps is not None and sigmas is not None:
        raise ParametersInvalid("Only one of `timesteps` and `sigmas` can be passed."
                                " Please choose one to set a custom value.")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ParametersInvalid(
                f"The `set_timesteps` of the current scheduler class {scheduler.__class__} does not support"
                f" custom scheduling. Please check that you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ParametersInvalid(
                f"The `set_timesteps` of the current scheduler class {scheduler.__class__} does not support"
                f" custom scheduling. Please check that you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps