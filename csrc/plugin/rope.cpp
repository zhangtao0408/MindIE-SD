/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include <torch/library.h>

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "rope.h"

using namespace at;

at::Tensor rope_mindie_sd_impl_npu(const at::Tensor &x, const at::Tensor &cos, const at::Tensor &sin, int64_t mode = 1)
{
    at::Tensor result = at_npu::native::empty_with_format(x.sizes(), x.options(), at_npu::native::get_npu_format(x));

    at_npu::native::OpCommand cmd;

    cmd.Name("RotaryPositionEmbedding")
            .Input(x)
            .Input(cos)
            .Input(sin)
            .Output(result)
            .Attr("mode", mode)
            .Run();

    return result;
}