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

from .logs.logging import logger


class ParametersInvalid(Exception):
    def __init__(self, message):
        self.message = f"[MIE07E000001] Parameters invalid. {message}"
        logger.error(self.message)
        super().__init__(self.message)


class ConfigError(Exception):
    def __init__(self, message):
        self.message = f"[MIE07E000002] Config parameter err. {message}"
        logger.error(self.message)
        super().__init__(self.message)


class TorchError(Exception):
    def __init__(self, message):
        self.message = f"[MIE07E000003] Torch exec err. {message}"
        logger.error(self.message)
        super().__init__(self.message)


class ModelInitError(Exception):
    def __init__(self, message):
        self.message = f"[MIE07E000004] Model init err. {message}"
        logger.error(self.message)
        super().__init__(self.message)


class ModelExecError(Exception):
    def __init__(self, message):
        self.message = f"[MIE07E000005] Model exec err. {message}"
        logger.error(self.message)
        super().__init__(self.message)