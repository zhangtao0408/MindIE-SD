import os
import importlib
import logging

import torch
import torch.nn as nn
import safetensors.torch
from .model_load_utils import load_state_dict
from ..config_utils import ConfigMixin
from .compile import registry

logger = logging.getLogger(__name__) # init python log

DIFFUSER_SAFETENSORS_WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
WEIGHTS_NAME = "diffusion_pytorch_model.bin"

class DiffusionModel(nn.Module):
    config_class = ConfigMixin
    weigths_name = DIFFUSER_SAFETENSORS_WEIGHTS_NAME

    def __init__(self):
        super().__init__()
        self.config = config
    
    @classmethod
    def from_pretrained(cls, model_path, **kwargs):
        device = kwargs.pop('device', None) # get device id from inputs
        dtype = kwargs.pop('dtype', None) # get dtype from inputs
        real_path = os.path.abspath(model_path)
        if not (os.path.exists(real_path) and os.path.isdir(real_path)):
            raise ValueError(f"{real_path} is invalid!")

        if not issubclass(cls.config_class, ConfigMixin):
            raise ValueError("config_class is not subclass of ConfigMixin.")
        
        init_dict, _ = cls.config_class.load_config(real_path, **kwargs)
        config = cls.config_class(**init_dict) # loading ModelConfig

        model = cls(config) # laoding model with config

        if dtype is not None:
            model.to(dtype)
        if cls.weigths_name is None:
            raise ValueError("weigths_name is not defined.")
        weights_path = os.path.join(real_path, cls.weigths_name)
        if not (os.path.exists(weights_path) and os.path.isfile(weights_path)):
            raise ValueError(f"'{cls.weigths_name}' is not found in '{model_path}'!")
        state_dict = load_state_dict(weights_path)
        model._load_weights(state_dict)
        if device is not None:
            model.to(device)
        return model
    
    def _load_weights(self, state_dict):
        with torch.no_grad():
           self.load_state_dict(state_dict)
    
    def compile(self, cfg=None):
        for key, compile_func in registry.get_all():
            logger.debug("do " + key)
            compile_func(self, cfg)