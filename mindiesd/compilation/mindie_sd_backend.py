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

import functools
import logging
import traceback
from typing import Any, Callable, Optional, Sequence

import torch
import torch.fx as fx
from torch._dynamo.backends.common import aot_autograd
from torch._inductor.freezing import freeze
from ..utils.logs.logging import logger
from .compiliation_config import CompilationConfig
from .passes import activate_pattern_once
from .passes.register_pattern_to_pass import patterns
from .passes.redundant_node_elimination_pass import ReduandantNodeEliminationPass

def get_compatible_decomp_table():
    try:
        from torch._inductor.decomposition import decomp_table
        return decomp_table
    except ImportError:
        from torch._inductor import decomposition
        decomp_table = {}
        for attr in dir(decomposition):
            if attr.startswith("decomp_") and callable(getattr(decomposition, attr)):
                func = getattr(decomposition, attr)
                target = getattr(func, "target", None)
                if target is not None:
                    decomp_table[target] = func
        return decomp_table

def decompose_auto_functionalized(graph: fx.Graph):
    if isinstance(graph, list):
        graph = [g for g in graph if isinstance(g, fx.Graph)][0]
    elif not isinstance(graph, fx.Graph):
        raise TypeError(f"graph必须是fx.Graph，实际是{type(graph)}")
    
    for node in list(graph.nodes):
        if node.op == 'call_function' and 'auto_functionalized' in str(node.target):
            orig_name = node.target.__name__.replace('_auto_functionalized', '')
            if hasattr(torch, orig_name):
                node.target = getattr(torch, orig_name)
    graph.eliminate_dead_code()
    graph.lint()
    return graph


class MindieSDBackend:
    """PyTorch 2.1 适配版（解决aot_autograd返回tuple的问题）"""

    def __call__(self, graph: fx.GraphModule, example_inputs) -> Callable:
        if isinstance(graph, list):
            graph = [g for g in graph if isinstance(g, fx.GraphModule)][0]
        
        try:
            compiled_func = self.compile(graph, example_inputs)
        except Exception as e:
            logger.critical(f"编译失败：{traceback.format_exc()}")
            raise e
        return compiled_func

    def compile(self, gm: fx.GraphModule, example_inputs, **kwargs) -> Callable:
        if isinstance(gm, list):
            gm = [g for g in gm if isinstance(g, fx.GraphModule)][0]

        # ====================== 1. 修正compile_inner：确保返回可调用对象 ======================
        def compile_inner(fx_graph: fx.GraphModule, inputs) -> Callable:
            if isinstance(fx_graph, list):
                fx_graph = [g for g in fx_graph if isinstance(g, fx.GraphModule)][0]

            # 执行Pass改写
            self.apply_redundant_node_elimination_pass(fx_graph, inputs)
            self.apply_pattern_match_passes(fx_graph, inputs)

            # 冻结逻辑（2.1 极简版）
            if CompilationConfig.enable_freezing:
                try:
                    frozen_gm = freeze(fx_graph, example_inputs=inputs, aot_autograd_gm=fx_graph)
                    if isinstance(frozen_gm, tuple):  # 处理freeze返回tuple的情况
                        frozen_gm = frozen_gm[0]
                    if isinstance(frozen_gm, list):
                        frozen_gm = [g for g in frozen_gm if isinstance(g, fx.GraphModule)][0]
                    fx_graph = frozen_gm
                except Exception as e:
                    logger.error(f"冻结失败，禁用冻结：{e}")
                    CompilationConfig.enable_freezing = False

            # 冻结后改写
            self.apply_redundant_node_elimination_pass(fx_graph, inputs)
            self.apply_decompose_auto_functionalized_pass(fx_graph)

            # 强制包装为可调用对象（核心：避免返回GraphModule/tuple）
            def wrapped_func(*args, **kwargs):
                # 过滤无效参数，只保留tensor
                args = [a for a in args if isinstance(a, (torch.Tensor, int, float))]
                return fx_graph(*args, **kwargs)

            return wrapped_func

        # ====================== 2. 修正aot_autograd调用：解析返回的tuple ======================
        decompositions = get_compatible_decomp_table()
        try:
            # 调用aot_autograd（2.1 会返回 (forward_func, backward_func)）
            aot_result = aot_autograd(
                fw_compiler=compile_inner,
                decompositions=decompositions,
                keep_inference_input_mutations=False,
            )(gm, example_inputs)
            
            # 核心修复：提取tuple中的前向函数（第一个元素）
            if isinstance(aot_result, tuple):
                # 2.1 中aot_autograd返回 (前向函数, 反向函数)，取第一个
                compiled_fn = aot_result[0]
            elif callable(aot_result):
                compiled_fn = aot_result
            else:
                # 终极兜底：包装为可调用对象
                def fallback_func(*args):
                    return gm(*args)
                compiled_fn = fallback_func

        except Exception as e:
            logger.error(f"aot_autograd调用失败：{e}")
            # 终极兜底：直接返回原始图的可调用版本
            def fallback_func(*args):
                return gm(*args)
            compiled_fn = fallback_func

        # 最终校验：必须返回可调用对象
        if not callable(compiled_fn):
            raise TypeError(f"最终编译结果不是可调用对象，类型：{type(compiled_fn)}")
        return compiled_fn

    # ====================== Pass调用逻辑（无修改，确保传入GraphModule）======================
    def apply_redundant_node_elimination_pass(self, graph: fx.GraphModule, inputs):
        if isinstance(graph, list):
            graph = [g for g in graph if isinstance(g, fx.GraphModule)][0]
        
        redundant_pass = ReduandantNodeEliminationPass()
        if hasattr(redundant_pass, 'apply'):
            redundant_pass.apply(graph)
        elif callable(redundant_pass):
            redundant_pass(graph)
        
        logger.debug("冗余节点消除后图结构：")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(graph.print_readable(print_output=False))

    def apply_pattern_match_passes(self, graph: fx.GraphModule, inputs):
        if isinstance(graph, list):
            graph = [g for g in graph if isinstance(g, fx.GraphModule)][0]
        
        active_pattern()
        patterns_list = patterns if isinstance(patterns, list) else [patterns]
        for idx, p in enumerate(patterns_list):
            if not callable(p):
                logger.warning(f"Pattern {idx} 不可调用，跳过")
                continue
            if hasattr(p, 'apply'):
                p.apply(graph)
            else:
                p(graph)
        
        logger.debug("模式匹配后图结构：")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(graph.print_readable(print_output=False))

    def apply_decompose_auto_functionalized_pass(self, graph: fx.GraphModule):
        if isinstance(graph, list):
            graph = [g for g in graph if isinstance(g, fx.GraphModule)][0]
        
        # 强制校验：避免tuple/list被传入
        if isinstance(graph, tuple):
            raise TypeError(f"graph是tuple，无法访问.graph属性！值：{graph}")
        
        if not hasattr(graph, 'graph'):
            raise AttributeError(f"graph({type(graph)}) 无graph属性！值：{graph}")
        
        decompose_auto_functionalized(graph.graph)
        graph.recompile()
        
        logger.debug("拆解自动函数化节点后图结构：")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(graph.print_readable(print_output=False))
