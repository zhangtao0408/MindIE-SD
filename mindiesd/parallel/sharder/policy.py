#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Union, Type

import torch.nn as nn
from torch.nn import Module
from ..config import ParallelConfig

__all__ = ["SubModuleSwapSpec", "ModuleShardSpec", "BaseShardPolicy"]


class SubModuleSwapSpec:
    """
    Specification for submodule replacement during model sharding.
    
    Args:
        module_path: Path to the submodule within the parent module
        target_class: Target module class to replace with
        config_params: Additional parameters for the target module's from_native_module method
        optional: Whether to skip replacement if the submodule doesn't exist
    """
    
    def __init__(
        self,
        module_path: str,
        target_class: Type[Module],
        config_params: Optional[Dict[str, Any]] = None,
        optional: bool = False
    ):
        self.module_path = module_path
        self.target_class = target_class
        self.config_params = config_params or {}
        self.optional = optional


class ModuleShardSpec:
    """
    Specification for how a module should be sharded.
    
    Args:
        attr_updates: Dictionary of attribute name to new value
        param_transforms: List of functions to transform parameters in-place
        submodule_swaps: List of submodule replacement specifications
        method_overrides: Dictionary of method name to new implementation
    """
    
    def __init__(
        self,
        attr_updates: Optional[Dict[str, Any]] = None,
        param_transforms: Optional[List[Callable[[Module], None]]] = None,
        submodule_swaps: Optional[List[SubModuleSwapSpec]] = None,
        method_overrides: Optional[Dict[str, Callable]] = None
    ):
        self.attr_updates = attr_updates or {}
        self.param_transforms = param_transforms or []
        self.submodule_swaps = submodule_swaps or []
        self.method_overrides = method_overrides or {}
    
    def add_attr_update(self, name: str, value: Any) -> None:
        """Add an attribute update to this spec."""
        self.attr_updates[name] = value
    
    def add_param_transform(self, transform_func: Callable[[Module], None]) -> None:
        """Add a parameter transform function to this spec."""
        self.param_transforms.append(transform_func)
    
    def add_submodule_swap(self, swap_spec: SubModuleSwapSpec) -> None:
        """Add a submodule swap specification to this spec."""
        self.submodule_swaps.append(swap_spec)
    
    def add_method_override(self, method_name: str, method_impl: Callable) -> None:
        """Add a method override to this spec."""
        self.method_overrides[method_name] = method_impl


class BaseShardPolicy(ABC):
    """
    Base class for all model sharding policies.
    
    This class defines the interface for implementing sharding policies for different models.
    Each model type should have its own subclass implementing the required methods.
    """
    
    def __init__(self) -> None:
        self.parallel_config: Optional[ParallelConfig] = None
        self.model: Optional[Module] = None
        self.is_causal_model: Optional[bool] = None  # Whether the model is a causal language model
    
    @abstractmethod
    def get_shard_specs(self) -> Dict[Union[str, Type[Module]], ModuleShardSpec]:
        """Get the shard specifications for the model.
        
        Returns:
            A dictionary mapping module types or names to their shard specifications
        """
        pass
    
    @classmethod
    def set_model(cls, model: nn.Module) -> None:
        """Set the model to be sharded.
        
        Args:
            model: The model to be sharded
        """
        cls.model = model
    
    @classmethod
    def set_parallel_config(cls, parallel_config: ParallelConfig) -> None:
        """Set the parallel configuration for sharding.
        
        Args:
            parallel_config: The parallel configuration to use
        """
        cls.parallel_config = parallel_config
    
    @classmethod
    def preprocess_model(cls) -> nn.Module:
        """Preprocess the model before sharding.
        
        This method can be overridden to perform model-specific preprocessing,
        such as reshaping embedding layers or modifying model attributes.
        
        Returns:
            The preprocessed model
        """
        return cls.model
    
    @classmethod
    def postprocess_model(cls) -> nn.Module:
        """Postprocess the model after sharding.
        
        This method can be overridden to perform model-specific postprocessing,
        such as binding embedding weights with classifier layers.
        
        Returns:
            The postprocessed model
        """
        return cls.model
    
    @classmethod
    def update_shard_spec_for_module(
        cls,
        shard_specs: Dict[Union[str, Type[Module]], ModuleShardSpec],
        module_key: Union[str, Type[Module]],
        swap_specs: Union[SubModuleSwapSpec, List[SubModuleSwapSpec]] = None,
        method_overrides: Optional[Dict[str, Callable]] = None
    ) -> Dict[Union[str, Type[Module]], ModuleShardSpec]:
        """Update shard specifications for a specific module.
        
        Args:
            shard_specs: Dictionary of existing shard specifications
            module_key: Key identifying the module (name or type)
            swap_specs: Submodule swap specifications to add
            method_overrides: Method overrides to add
        
        Returns:
            Updated shard specifications dictionary
        """
        # Get or create shard spec for the module
        if module_key not in shard_specs:
            shard_specs[module_key] = ModuleShardSpec()
        
        shard_spec = shard_specs[module_key]
        
        # Add submodule swap specs if provided
        if swap_specs:
            swap_spec_list = swap_specs if isinstance(swap_specs, list) else [swap_specs]
            for swap in swap_spec_list:
                shard_spec.add_submodule_swap(swap)
        
        # Add method overrides if provided
        if method_overrides:
            for method_name, method_impl in method_overrides.items():
                shard_spec.add_method_override(method_name, method_impl)
        
        return shard_specs


# Backward compatibility setup
SubModuleReplacementDescription = SubModuleSwapSpec
ModulePolicyDescription = ModuleShardSpec
Policy = BaseShardPolicy

# Add backward compatibility methods to BaseShardPolicy
BaseShardPolicy.set_shard_config = lambda self, parallel_config: self.set_parallel_config(parallel_config)
BaseShardPolicy.preprocess = lambda self: self.preprocess_model()
BaseShardPolicy.module_policy = lambda self: self.get_shard_specs()
BaseShardPolicy.postprocess = lambda self: self.postprocess_model()


def _append_or_create_submodule_replacement(
    self,
    description: Union[SubModuleSwapSpec, List[SubModuleSwapSpec]],
    policy: Dict[Union[str, Module], ModuleShardSpec],
    target_key: Union[str, Module],
) -> Dict[Union[str, Module], ModuleShardSpec]:
    return self.update_shard_spec_for_module(policy, target_key, description)


def _append_or_create_method_replacement(
    self,
    description: Dict[str, Callable],
    policy: Dict[Union[str, Module], ModuleShardSpec],
    target_key: Union[str, Module],
) -> Dict[Union[str, Module], ModuleShardSpec]:
    return self.update_shard_spec_for_module(policy, target_key, method_overrides=description)

BaseShardPolicy.append_or_create_submodule_replacement = _append_or_create_submodule_replacement
BaseShardPolicy.append_or_create_method_replacement = _append_or_create_method_replacement