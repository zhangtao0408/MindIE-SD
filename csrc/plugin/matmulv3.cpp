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
#include "matmulv3.h"

at::Tensor matmulv3_mindie_sd_impl_npu(
    const at::Tensor &x1, const at::Tensor &x2,
    const c10::optional<at::Tensor> &bias_opt,
    const c10::optional<bool> &transpose_x1_opt,
    const c10::optional<bool> &transpose_x2_opt,
    const c10::optional<int64_t> &offset_x_opt,
    const c10::optional<bool> &enable_hf32_opt)
{
    bool transpose_x1 = transpose_x1_opt.value_or(false);
    bool transpose_x2 = transpose_x2_opt.value_or(false);
    int64_t offset_x = offset_x_opt.value_or(0);
    bool enable_hf32 = enable_hf32_opt.value_or(false);
    const at::Tensor& bias = c10::value_or_else(bias_opt, [] {return at::Tensor();});

    at::Tensor y = at::Tensor();
    if (transpose_x2) {
        y =
            at_npu::native::empty_with_format({x1.sizes()[0], x2.sizes()[0]},
            x1.options(), at_npu::native::get_npu_format(x1));
    } else {
        y =
            at_npu::native::empty_with_format({x1.sizes()[0], x2.sizes()[1]},
            x1.options(), at_npu::native::get_npu_format(x1));
    }

    at_npu::native::OpCommand cmd;

    cmd.Name("MatMulV3")
            .Input(x1, "x1")
            .Input(x2, "x2");

    if (bias.defined()) {
        cmd.Input(bias, "bias");
    }

    cmd.Output(y, "y");

    if (transpose_x1) {
        cmd.Attr("transpose_x1", transpose_x1);
    }

    if (transpose_x2) {
        cmd.Attr("transpose_x2", transpose_x2);
    }

    if (offset_x) {
        cmd.Attr("offset_x", offset_x);
    }

    if (enable_hf32) {
        cmd.Attr("enable_hf32", enable_hf32);
    }

    cmd.Run();

    return y;
}