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

#include "rope.h"
#include "la.h"
#include "matmulv3.h"
#include "matmulv3duo.h"
#include "matmulv2.h"
#include "batchmatmulv3.h"
#include "batchmatmulv3duo.h"
#include "batchmatmulv2.h"


TORCH_LIBRARY(mindie, m)
{
    m.def("rope_mindie_sd(Tensor query, Tensor key, Tensor value, int mode) -> Tensor");
    m.def(
        "la_mindie_sd(Tensor query, Tensor key, Tensor value, \
        Tensor? atten_mask=None, Tensor? alibi_mask=None, Tensor? \
        drop_mask=None, float scale_value=1.0, int head_num=2, str input_layout='BNSD', \
        float keep_prob=1.0, int pre_tokens=2147483647, int next_tokens=1, \
        bool is_highPrecision=True)  -> (Tensor, Tensor)");
    m.def("matmulv3_mindie_sd(Tensor x1, Tensor x2, Tensor? bias=None, \
           bool? transpose_x1=False, bool? transpose_x2=False, int? offset_x=0, bool? enable_hf32=False) \
           -> Tensor");
    m.def("matmulv3duo_mindie_sd(Tensor x1, Tensor x2, Tensor? bias=None) \
           -> Tensor");
    m.def("matmulv2_mindie_sd(Tensor input_x1, Tensor input_x2, Tensor? bias=None, Tensor? offset_w=None, \
           bool? transpose_x1=False, bool? transpose_x2=False, int? offset_x=0) \
           -> Tensor");
    m.def("batchmatmulv3_mindie_sd(Tensor x1, Tensor x2, Tensor? bias=None, Tensor? offset_w=None, \
        bool? adj_x1=False, bool? adj_x2=False, int? offset_x=0, bool? enable_hf32=False) \
        -> Tensor");
    m.def("batchmatmulv3duo_mindie_sd(Tensor x1, Tensor x2, Tensor? bias=None, Tensor? offset_w=None) \
        -> Tensor");
    m.def("batchmatmulv2_mindie_sd(Tensor input_x1, Tensor input_x2, Tensor? bias=None, Tensor? offset_w=None, \
        bool? adj_x1=False, bool? adj_x2=False, int? offset_x=0) \
        -> Tensor");
}


TORCH_LIBRARY_IMPL(mindie, PrivateUse1, m)
{
    m.impl("rope_mindie_sd", &rope_mindie_sd_impl_npu);
    m.impl("la_mindie_sd", &la_mindie_sd_impl_npu);
    m.impl("matmulv3_mindie_sd", &matmulv3_mindie_sd_impl_npu);
    m.impl("matmulv3duo_mindie_sd", &matmulv3duo_mindie_sd_impl_npu);
    m.impl("matmulv2_mindie_sd", &matmulv2_mindie_sd_impl_npu);
    m.impl("batchmatmulv3_mindie_sd", &batchmatmulv3_mindie_sd_impl_npu);
    m.impl("batchmatmulv3duo_mindie_sd", &batchmatmulv3duo_mindie_sd_impl_npu);
    m.impl("batchmatmulv2_mindie_sd", &batchmatmulv2_mindie_sd_impl_npu);
}