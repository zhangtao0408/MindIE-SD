import os
import torch
import safetensors.torch

SAFETENSORS_EXTENSION = "safetensors"

def load_state_dict(model_path):
    name = os.path.basename(model_path).split('.')[-1] # get weights name
    if name == SAFETENSORS_EXTENSION: # diffuser model use same name
        return safetensors.torch.load_file(model_path, device="cpu") # first load in cpu
    else:
        # to support hf shard model weights
        return torch.load(model_path, map_location="cpu") # first load in cpu
