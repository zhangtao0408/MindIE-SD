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
import os
from setuptools import setup, Extension
from Cython.Build import cythonize

CACHE_AGENT_PATH = os.path.abspath("../mindiesd/runtime/cache_agent")
extension1 = [
    Extension(
        "cache_agent",
        [os.path.join(CACHE_AGENT_PATH, "cache_agent.pyx")]
    )
]
extension2 = [
    Extension(
        "cache",
        [os.path.join(CACHE_AGENT_PATH, "cache.pyx")]
    )
]
extension3 = [
    Extension(
        "attention_cache",
        [os.path.join(CACHE_AGENT_PATH, "attention_cache.pyx")]
    )
]

setup(ext_modules=cythonize(extension1))
setup(ext_modules=cythonize(extension2))
setup(ext_modules=cythonize(extension3))