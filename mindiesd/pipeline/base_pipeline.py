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


class BasePipeline:
    def __init__(self):
        self.compiled_clip_model = None
        self.compiled_vae_model = None
        self.compiled_scheduler = None
        self.compiled_cat = None
        self.compiled_unet = None
        self.compiled_unet_cache = None
        self.compiled_unet_skip = None
        self.args = None
        self.runtime = None
        self.engines = {}
        self.contexts = {}
        self.buffer_bindings = {}
        self.use_parallel_inferencing = False
        self.unet_bg = None
        self.unet_bg_cache = None
        self.soc_version = None

        self.scheduler = None
        self.is_init = False
        self.device_0 = None
        self.device_1 = None
        self.data = None
