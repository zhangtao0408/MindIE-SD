#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License

import copy
import dataclasses
import inspect
import json
import os
from functools import cached_property
from typing import Dict, Optional, Tuple, List

from mindiesd.quantization import QuantAlgo, QuantMode, W8A8_SQ_PLUGIN_LIST
from mindiesd.utils import QuantModeWrapper

from .utils import file_utils
from .utils import logger, ParametersInvalid


class ConfigMixin:
    r"""
    The `ConfigMixin` class is used to load the configuration from the file named `config_name`.

    Args:
        config_name (str): The name of the configuration file.
        model_path (str): The path to the configuration directory.
        **kwargs: Additional keyword arguments for the configuration.
    """
    config_name = None

    @classmethod
    def load_config(cls, model_path, **kwargs) -> Tuple[Dict, Dict]:
        r"""
        The class method is used to load the configuration from the file named `config_name`.

        Args:
            model_path (str): The path to the configuration directory.
            **kwargs: Additional keyword arguments for the configuration.

        Returns:
            Tuple[Dict, Dict]: A tuple containing the initialized dictionary and
                the extra configuration dictionary.
        """
        if cls.config_name is None:
            raise ParametersInvalid("Attr config_name is none.")

        model_path = file_utils.standardize_path(model_path)
        file_utils.check_dir_safety(model_path, permission_mode=file_utils.MODELDATA_DIR_PERMISSION)
        if kwargs.pop("use_quant", False):
            cls.config_name = f'quant_{cls.config_name}'
        config_path = os.path.join(model_path, cls.config_name)
        config_dict = _load_json_dict(config_path)

        # get all required parameters
        all_parameters = inspect.signature(cls.__init__).parameters

        init_keys = set(dict(all_parameters))
        init_keys.remove("self")
        if 'kwargs' in init_keys:
            init_keys.remove('kwargs')

        init_dict = {}
        quant_config = config_dict.get('quantization', None)
        if quant_config is not None and quant_config.get('quant_algo', None) is not None:
            quant_des_name = f'quant_model_description_{quant_config["quant_algo"]}.json'
            quant_des_path = os.path.join(model_path, quant_des_name.lower())
            quant_des_dict = _load_json_dict(quant_des_path)  # 这里有safe open的检查
            exclude_layers = [k for k, v in quant_des_dict.items() if v == "FLOAT"]
            quantized_layers = {k: {"quant_algo": QuantAlgo(v)} for k, v in quant_des_dict.items() if v != "FLOAT"}
            if isinstance(quant_config, dict):
                quant_config.update({'exclude_layers': tuple(exclude_layers)})
                quant_config.update({'quantized_layers': quantized_layers})
        for key in init_keys:
            # if key in config, use config
            if key in config_dict:
                init_dict[key] = config_dict.pop(key)
            # if key in kwargs, use kwargs, this may rewrite config_dict
            if key in kwargs:
                init_dict[key] = kwargs.pop(key)
        in_keys = set(init_dict.keys())
        if len(init_keys - in_keys) > 0:
            logger.warning("%s was not found in config and kwargs! Use default values.", init_keys - in_keys)
        return init_dict, config_dict

    def _init(self, value):
        init_signature = inspect.signature(self.__init__)
        parameters = init_signature.parameters
        for param_name, _ in parameters.items():
            if param_name != 'self':
                setattr(self, param_name, value[param_name])  


@dataclasses.dataclass
class QuantConfig:
    quant_algo: Optional[QuantAlgo] = None

    exclude_layers: Optional[Tuple[str]] = None

    @property
    def use_plugin_sq(self):
        return self.quant_algo in W8A8_SQ_PLUGIN_LIST

    @classmethod
    def from_dict(cls, config: dict):
        obj = cls(**config)
        return obj

    @cached_property
    def quant_mode(self) -> QuantModeWrapper:
        quant_mode_list = [
            QuantMode.from_quant_algo(self.quant_algo)
        ]
        return QuantModeWrapper(quant_mode_list)

    @cached_property
    def layer_quant_mode(self) -> QuantMode:
        return QuantMode.from_quant_algo(self.quant_algo)

    def get_quant_cfg(self, layer_name):
        return self

    def to_dict(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass
class LayerQuantConfig(QuantConfig):
    quant_algo: Optional[QuantMode] = None
    quantized_layers: Optional[Dict[str, QuantConfig]] = None
    exclude_layers: Optional[List[str]] = None

    def __init__(self,
                 *,
                 quant_algo: Optional[QuantAlgo] = None,
                 quantized_layers: Optional[Dict[str, QuantConfig]] = None,
                 exclude_layers: Optional[List[str]] = None,
                 **kwargs):
        super().__init__(quant_algo=quant_algo, exclude_layers=exclude_layers, **kwargs)
        self.quant_algo = quant_algo
        self.quantized_layers = quantized_layers
        self.exclude_layers = exclude_layers
        self.auto_quant_mode = {}
        if self.quantized_layers:
            for name, layer_config in self.quantized_layers.items():
                self.auto_quant_mode.update({
                    name:
                        QuantMode.from_quant_algo(layer_config.quant_algo)
                })
        for key in kwargs:
            logger.warning(f"Warnning: {key} is not used in LayerQuantConfig")

    @property
    def layer_quant_mode(self) -> Dict[str, QuantMode]:
        return self.auto_quant_mode

    @classmethod
    def from_dict(cls, config: dict):
        quantized_layers = config.pop('quantized_layers', {})

        quantized_layers_dict = {
            name: QuantConfig.from_dict(layer_config)
            for name, layer_config in quantized_layers.items()
        }

        obj = cls(quantized_layers=quantized_layers_dict, **config)
        return obj

    @cached_property
    def quant_mode(self) -> QuantModeWrapper:
        quant_mode_list = list(set(self.auto_quant_mode.values()))
        return QuantModeWrapper(quant_mode_list)

    @cached_property
    def auto_quant_list(self):
        quant_list = []
        for _, layer_config in self.quantized_layers.items():
            quant_list.append(layer_config.quant_algo)
        return list(set(quant_list))

    def get_quant_cfg(self, layer_name):
        key = [f'{layer_name}.linear.weight', f'{layer_name}.weight', f'{layer_name}']
        for k in key:
            if self.quantized_layers.get(k, None):
                return self.quantized_layers.get(k, None)
        return None

    def to_dict(self):
        output = copy.deepcopy(self.__dict__)
        output.pop('auto_quant_mode', None)
        output.pop('quant_mode', None)
        output.pop('exclude_layers', None)
        for name, layer_config in output['quantized_layers'].items():
            layer_config = layer_config.to_dict()
            layer_config.pop('exclude_layers', None)
            output['quantized_layers'][name] = layer_config
        return output


def _load_json_dict(config_path):
    with file_utils.safe_open(config_path, "r", encoding="utf-8",
                              permission_mode=file_utils.CONFIG_FILE_PERMISSION) as reader:
        data = reader.read()
    return json.loads(data, strict=False)
