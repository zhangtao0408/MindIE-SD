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

import torch
from typing import Tuple, Optional

# Global variables for double stream management
DOUBLE_STREAM: bool = False
NEW_STREAM: Optional[torch.npu.Stream] = None
CURRENT_EVENT: Optional[torch.npu.Event] = None
NEW_EVENT: Optional[torch.npu.Event] = None


def init_double_stream(double_stream: bool) -> None:
    """
    Initialize double stream functionality.
    
    Args:
        double_stream: Whether to enable double stream
    """
    if double_stream:
        global DOUBLE_STREAM, NEW_STREAM, CURRENT_EVENT, NEW_EVENT
        DOUBLE_STREAM = True
        NEW_STREAM = torch.npu.Stream()
        CURRENT_EVENT = torch.npu.Event()
        NEW_EVENT = torch.npu.Event()


def get_double_stream() -> Tuple[bool, Optional[torch.npu.Stream], Optional[torch.npu.Event], Optional[torch.npu.Event]]:
    """
    Get double stream components, initializing if necessary.
    
    Returns:
        Tuple containing:
        - bool: Whether double stream is enabled
        - Optional[torch.npu.Stream]: New stream instance
        - Optional[torch.npu.Event]: Current event instance
        - Optional[torch.npu.Event]: New event instance
    """
    if DOUBLE_STREAM is not True:
        init_double_stream(True)
    return DOUBLE_STREAM, NEW_STREAM, CURRENT_EVENT, NEW_EVENT