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

from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Set, Union, Type

import torch.nn as nn
from torch import Tensor
from ..config import ParallelConfig
from ..utils import get_nested_attr, set_nested_attr
from .policy import BaseShardPolicy, ModuleShardSpec, SubModuleSwapSpec


__all__ = ["DistributedModelSharder", "distributed_shard_model"]


class DistributedModelSharder:
    """
    Model sharder for distributed training.
    
    This class handles sharding a model according to a given policy, converting
    it for distributed execution across multiple devices or nodes.
    
    Args:
        model: The model to shard
        shard_policy: The policy defining how to shard the model
        parallel_config: Configuration for parallel execution
    """
    
    def __init__(self, model: nn.Module, shard_policy: BaseShardPolicy,
                 parallel_config: ParallelConfig = None) -> None:
        self.model = model
        self.parallel_config = parallel_config
        self.shard_policy = shard_policy
    
    def shard(self) -> nn.Module:
        """
        Shard the model according to the policy.
        
        Returns:
            The sharded model
        """
        # Configure the policy with model and parallel config
        self.shard_policy.set_model(self.model)
        self.shard_policy.set_parallel_config(self.parallel_config)
        
        # Preprocess the model
        self._preprocess_model()
        
        # Replace modules according to the policy
        self._apply_shard_specs()
        
        # Postprocess the model
        self._postprocess_model()
        
        return self.model
    
    def _preprocess_model(self) -> None:
        """Preprocess the model according to the policy."""
        self.model = self.shard_policy.preprocess_model()
    
    def _postprocess_model(self) -> None:
        """Postprocess the model according to the policy."""
        self.model = self.shard_policy.postprocess_model()
    
    def _apply_shard_specs(self, include_modules: Optional[Set[nn.Module]] = None) -> None:
        """Apply shard specifications to the model.
        
        Args:
            include_modules: Set of modules to include when pipeline parallelism is enabled
        """
        # Get shard specifications from the policy
        shard_specs = self.shard_policy.get_shard_specs()
        
        # Iterate through all modules in the model
        for module_key, shard_spec in shard_specs.items():
            self._process_module_specs(
                module_key=module_key,
                shard_spec=shard_spec,
                include_modules=include_modules
            )
    
    def _process_module_specs(self, module_key: Union[str, Type[nn.Module]],
                              shard_spec: ModuleShardSpec,
                              include_modules: Optional[Set[nn.Module]] = None) -> None:
        """Process shard specifications for a specific module type.
        
        Args:
            module_key: Key identifying the module (name or type)
            shard_spec: Shard specifications for this module
            include_modules: Set of modules to include for pipeline parallelism
        """
        # Iterate through all modules in the model using iterative approach
        module_queue = [self.model]
        
        while module_queue:
            current_module = module_queue.pop(0)
            
            # Check if current module matches the key
            is_match = False
            if isinstance(module_key, str):
                is_match = current_module.__class__.__name__ == module_key
            else:
                is_match = isinstance(current_module, module_key)
            
            if is_match:
                # Apply shard specifications to this module
                self._apply_module_transformations(
                    module=current_module,
                    shard_spec=shard_spec,
                    include_modules=include_modules
                )
            
            # Add children to queue
            for _, child_module in current_module.named_children():
                module_queue.append(child_module)
    
    def _apply_module_transformations(self, module: nn.Module,
                                      shard_spec: ModuleShardSpec,
                                      include_modules: Optional[Set[nn.Module]] = None) -> None:
        """Apply all transformations from shard spec to a module.
        
        Args:
            module: Module to apply transformations to
            shard_spec: Shard specifications
            include_modules: Set of modules to include for pipeline parallelism
        """
        # Apply attribute updates
        self._update_module_attributes(module, shard_spec.attr_updates)
        
        # Apply parameter transformations
        if include_modules is None or module in include_modules:
            self._transform_module_parameters(module, shard_spec.param_transforms)
        
        # Apply method overrides
        self._override_module_methods(module, shard_spec.method_overrides)
        
        # Apply submodule swaps
        self._swap_submodules(module, shard_spec.submodule_swaps, include_modules)
    
    def _update_module_attributes(self, module: nn.Module,
                                  attr_updates: Dict[str, Any]) -> None:
        """Update module attributes according to specifications.
        
        Args:
            module: Module to update attributes for
            attr_updates: Dictionary of attribute name to new value
        """
        for attr_name, new_value in attr_updates.items():
            set_nested_attr(module, attr_name, new_value, ignore=True)
    
    def _transform_module_parameters(self, module: nn.Module,
                                     param_transforms: List[Callable[[nn.Module], None]]) -> None:
        """Transform module parameters using provided functions.
        
        Args:
            module: Module to transform parameters for
            param_transforms: List of parameter transformation functions
        """
        for transform_func in param_transforms:
            transform_func(module)
    
    def _override_module_methods(self, module: nn.Module,
                                 method_overrides: Dict[str, Callable]) -> None:
        """Override module methods with new implementations.
        
        Args:
            module: Module to override methods for
            method_overrides: Dictionary of method name to new implementation
        """
        for method_name, new_method in method_overrides.items():
            # Bind the new method to the module instance
            bound_method = MethodType(new_method, module)
            setattr(module, method_name, bound_method)
    
    def _swap_submodules(self, parent_module: nn.Module,
                         submodule_swaps: List[SubModuleSwapSpec],
                         include_modules: Optional[Set[nn.Module]] = None) -> None:
        """Swap submodules according to specifications.
        
        Args:
            parent_module: Parent module containing submodules to swap
            submodule_swaps: List of submodule swap specifications
            include_modules: Set of modules to include for pipeline parallelism
        """
        for swap_spec in submodule_swaps:
            submodule_path = swap_spec.module_path
            target_class = swap_spec.target_class
            config_params = swap_spec.config_params
            optional = swap_spec.optional
            
            # Get the current submodule
            current_submodule = get_nested_attr(parent_module, submodule_path, ignore=True)
            
            # Skip if submodule should be included but isn't in the include set
            if (include_modules is not None and
                current_submodule is not None and
                current_submodule not in include_modules):
                continue
            
            # Skip if submodule is optional and doesn't exist
            if optional and current_submodule is None:
                continue
            
            # Validate target class
            assert target_class is not None, f"Target class for {submodule_path} should not be None"
            
            # Check if already swapped
            if current_submodule is not None and isinstance(current_submodule, target_class):
                continue
            
            # Create replacement module
            try:
                replacement_module = target_class.from_native_module(current_submodule, **config_params)
            except Exception as e:
                raise RuntimeError(
                f"Failed to replace {submodule_path} of type {current_submodule.__class__.__qualname__} "
                f"with {target_class.__qualname__}: {e}. "
                "Please check your model configuration or sharding policy."
            )
            
            # Set the new submodule
            set_nested_attr(parent_module, submodule_path, replacement_module)


def distributed_shard_model(model: nn.Module, policy: BaseShardPolicy,
                           parallel_config: ParallelConfig = None) -> nn.Module:
    """
    Shard a model for distributed training according to the given policy.
    
    Args:
        model: The model to shard
        policy: The sharding policy to apply
        parallel_config: Configuration for parallel execution
    
    Returns:
        The sharded model
    """
    sharder = DistributedModelSharder(model, policy, parallel_config)
    return sharder.shard()


# Backward compatibility aliases
ModelSharder = DistributedModelSharder
shard_model = distributed_shard_model