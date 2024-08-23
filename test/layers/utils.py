"""
Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
Description: python test test.
Author: MindIE SD
Create: 2024
History: NA
"""

import torch
import mindietorch

def torch_compile(torch_module: torch.nn.Module, inputs, options):
    ts_module = torch.jit.trace(torch_module, inputs)
    return mindietorch.compile(
        ts_module,
        inputs=options["inputs"],
        precision_policy=options["precision_policy"],
        soc_version=options["soc_version"])