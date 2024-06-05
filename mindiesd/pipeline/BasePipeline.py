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

from mindiesd.runtime.common.utils import check_soc_version


class BasePipeline:
    def __init__(self):
        self.compiled_clip_model = None
        self.compiled_vae_model = None
        self.compiled_scheduler = None

        self.scheduler = None
        self.is_init = False
        self.device_0 = None
        self.device_1 = None

    def parse_args(self, args):
        self.args = args
        self.soc_version = check_soc_version(args.soc)
