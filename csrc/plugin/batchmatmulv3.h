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

#ifndef BATCHMATMULV3_MINDIE_SD_IMPL_H
#define BATCHMATMULV3_MINDIE_SD_IMPL_H

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

at::Tensor batchmatmulv3_mindie_sd_impl_npu(
    const at::Tensor &x1, const at::Tensor &x2,
    const c10::optional<at::Tensor> &bias_opt,
    const c10::optional<at::Tensor> &offset_w_opt,
    const c10::optional<bool> &adj_x1_opt,
    const c10::optional<bool> &adj_x2_opt,
    const c10::optional<int64_t> &offset_x_opt,
    const c10::optional<bool> &enable_hf32_opt);
#endif // BATCHMATMULV3_MINDIE_SD_IMPL_H