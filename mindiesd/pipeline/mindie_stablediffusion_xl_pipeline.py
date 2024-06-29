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

import logging
from diffusers import StableDiffusionXLPipeline
from mindiesd.runtime.common.utils import check_soc_version
from .base_pipeline import BasePipeline


class MindIEStableDiffusionXLPipeline(StableDiffusionXLPipeline, BasePipeline):
    def parse_args(self, args):
        super(BasePipeline, self).__init__()
        self.args = args
        self.soc_version = check_soc_version(args.soc)
        if isinstance(args.device, list) and len(args.device) == 2:
            self.device_0, self.device_1 = args.device
            logging.info('Using parallel inferencing on device %d and %d', self.device_0, self.device_1)
        else:
            self.device_0 = args.device