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

from contextlib import contextmanager
from typing import Dict, List, Optional, Union

import torch
import torch.distributed as dist
from torch.nn import Module

from ..sharder.policy import Policy, ModulePolicyDescription, SubModuleReplacementDescription
from ..config import ParallelConfig


class ContextParallel:
    r"""
    Context parallel utility class for handling parallel execution in different contexts.
    This class provides mechanisms to manage parallel contexts and integrate with the policy system.
    """
    def __init__(self, parallel_config: ParallelConfig):
        self.parallel_config = parallel_config
        self.original_methods: Dict[str, Dict[str, callable]] = {}
    
    @contextmanager
    def parallel_context(self, model: Module, policy: Policy):
        r"""
        Create a context for parallel execution.
        
        Args:
            model (Module): The model to apply parallel context to.
            policy (Policy): The policy to use for parallel execution.
        """
        try:
            # Setup parallel context
            self._setup_parallel_context(model, policy)
            yield
        finally:
            # Cleanup parallel context
            self._cleanup_parallel_context(model)
    
    def _setup_parallel_context(self, model: Module, policy: Policy):
        r"""
        Setup the parallel context.
        """
        # Get module policies
        module_policies = policy.module_policy()
        
        # Apply parallel context transformations
        for module_cls, policy_desc in module_policies.items():
            if isinstance(module_cls, str):
                # Handle by module name
                self._apply_context_to_module_by_name(model, module_cls, policy_desc)
            else:
                # Handle by module class
                self._apply_context_to_module_by_class(model, module_cls, policy_desc)
    
    def _cleanup_parallel_context(self, model: Module):
        r"""
        Cleanup the parallel context.
        """
        # Restore original methods
        for module_name, methods in self.original_methods.items():
            module = self._get_module_by_name(model, module_name)
            if module is not None:
                for method_name, original_method in methods.items():
                    setattr(module, method_name, original_method)
        
        # Clear the original methods dictionary
        self.original_methods.clear()
    
    def _apply_context_to_module_by_name(self, model: Module, module_name: str, policy_desc: ModulePolicyDescription):
        r"""
        Apply context transformations to modules by name.
        """
        module = self._get_module_by_name(model, module_name)
        if module is not None:
            self._apply_context_to_module(module, policy_desc)
    
    def _apply_context_to_module_by_class(self, model: Module, module_cls: type, policy_desc: ModulePolicyDescription):
        r"""
        Apply context transformations to modules by class.
        """
        # Find all instances of the module class in the model
        for name, module in model.named_modules():
            if isinstance(module, module_cls):
                self._apply_context_to_module(module, policy_desc)
    
    def _apply_context_to_module(self, module: Module, policy_desc: ModulePolicyDescription):
        r"""
        Apply context transformations to a specific module.
        """
        # Handle attribute replacement
        if policy_desc.attribute_replacement is not None:
            for attr_name, attr_value in policy_desc.attribute_replacement.items():
                setattr(module, attr_name, attr_value)
        
        # Handle method replacement
        if policy_desc.method_replacement is not None:
            module_name = self._get_module_name(module)
            if module_name not in self.original_methods:
                self.original_methods[module_name] = {}
            
            for method_name, new_method in policy_desc.method_replacement.items():
                if hasattr(module, method_name):
                    # Store original method for restoration
                    self.original_methods[module_name][method_name] = getattr(module, method_name)
                    # Replace with new method
                    setattr(module, method_name, new_method.__get__(module, module.__class__))
        
        # Handle submodule replacement
        if policy_desc.sub_module_replacement is not None:
            for submodule_desc in policy_desc.sub_module_replacement:
                self._replace_submodule(module, submodule_desc)
    
    def _replace_submodule(self, module: Module, submodule_desc: SubModuleReplacementDescription):
        r"""
        Replace a submodule according to the description.
        """
        try:
            # Get the submodule
            submodule = getattr(module, submodule_desc.suffix, None)
            if submodule is not None:
                # Replace the submodule
                new_submodule = submodule_desc.target_module.from_native_module(
                    submodule, **(submodule_desc.kwargs or {})
                )
                setattr(module, submodule_desc.suffix, new_submodule)
        except AttributeError:
            if not submodule_desc.ignore_if_not_exist:
                raise
    
    def _get_module_by_name(self, model: Module, module_name: str) -> Optional[Module]:
        r"""
        Get a module by its name from the model.
        """
        for name, module in model.named_modules():
            if name == module_name:
                return module
        return None
    
    def _get_module_name(self, module: Module) -> str:
        r"""
        Get the name of a module.
        """
        for name, m in module.named_modules():
            if m is module:
                return name
        return f"module_{id(module)}"
    
    def integrate_with_policy(self, policy: Policy) -> Policy:
        r"""
        Integrate the context parallel with a policy.
        
        Args:
            policy (Policy): The policy to integrate with.
        
        Returns:
            Policy: The integrated policy.
        """
        # This method can be used to enhance the policy with context parallel capabilities
        # For now, we'll just return the policy as-is
        return policy
    
    def create_context_policy_description(self, 
                                         attribute_replacement: Optional[Dict[str, any]] = None,
                                         method_replacement: Optional[Dict[str, callable]] = None,
                                         submodule_replacement: Optional[List[SubModuleReplacementDescription]] = None) -> ModulePolicyDescription:
        r"""
        Create a context-aware policy description.
        
        Args:
            attribute_replacement (Optional[Dict[str, any]]): Attribute replacements.
            method_replacement (Optional[Dict[str, callable]]): Method replacements.
            submodule_replacement (Optional[List[SubModuleReplacementDescription]]): Submodule replacements.
        
        Returns:
            ModulePolicyDescription: The policy description.
        """
        return ModulePolicyDescription(
            attribute_replacement=attribute_replacement,
            method_replacement=method_replacement,
            sub_module_replacement=submodule_replacement
        )


def create_context_parallel(parallel_config: ParallelConfig) -> ContextParallel:
    r"""
    Create a ContextParallel instance.
    
    Args:
        parallel_config (ParallelConfig): The parallel configuration.
    
    Returns:
        ContextParallel: The ContextParallel instance.
    """
    return ContextParallel(parallel_config)
