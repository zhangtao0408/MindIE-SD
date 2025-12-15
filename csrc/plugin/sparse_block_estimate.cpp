/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#include <torch/library.h>
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "sparse_block_estimate.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

using namespace at;

std::tuple<at::Tensor, at::Tensor> sparse_block_estimate_mindie_sd_impl_npu(
    const at::Tensor &query, const at::Tensor &key, 
    c10::OptionalIntArrayRef actual_seq_lengths,
    c10::OptionalIntArrayRef actual_seq_lengths_kv,
    std::string input_layout, int64_t stride, int64_t sparse_size,
    int64_t num_heads, int64_t num_key_value_heads, double scale_value,
    double threshold, bool causal, bool keep_sink, bool keep_recent, double row_sparse)
{
    int64_t B;
    int64_t Nq;
    int64_t S;
    int64_t D;

    if (input_layout == "BNSD") {
        B = query.size(0);
        Nq = query.size(1);
        S = query.size(2);
        D = query.size(3);
    } else if (input_layout == "BSND") {
        B = query.size(0);
        Nq = query.size(2);
        S = query.size(1);
        D = query.size(3);
    } else if (input_layout == "BSH") {
        B = query.size(0);
        S = query.size(1);
        D = query.size(2) / num_heads;
        Nq = num_heads;
    } else {
        std::cerr << "Error: input_layout only support BNSD, BSND, BSH!!!" << std::endl;
    }
    int64_t S_sparse = (S + sparse_size - 1) / sparse_size;
    int64_t S_sparse_align32 = (S_sparse + 31) / 32 * 32;

    at::Tensor sparse_mask =
        at_npu::native::empty_with_format({B, Nq, S_sparse, S_sparse_align32},
        query.options().dtype(c10::ScalarType::Char), at_npu::native::get_npu_format(query));

    at::Tensor sparse_count_table =
        at_npu::native::empty_with_format({B, Nq, S_sparse}, query.options().dtype(c10::ScalarType::Int),
        at_npu::native::get_npu_format(query));

    at_npu::native::OpCommand cmd;

    cmd.Name("SparseBlockEstimate")
            .Input(query, "query")
            .Input(key, "key")
            .Input().Input()
            .Output(sparse_mask, "sparse_mask")
            .Output(sparse_count_table, "sparse_count_table")
            .Attr("input_layout", input_layout)
            .Attr("stride", stride)
            .Attr("sparse_size", sparse_size)
            .Attr("num_heads", num_heads)
            .Attr("num_key_value_heads", num_key_value_heads)
            .Attr("scale_value", static_cast<float>(scale_value))
            .Attr("threshold", static_cast<float>(threshold))
            .Attr("causal", causal)
            .Attr("keep_sink", keep_sink)
            .Attr("keep_recent", keep_recent)
            .Attr("row_sparse", static_cast<float>(row_sparse))
            .Run();

    return std::tuple<at::Tensor, at::Tensor>(sparse_mask, sparse_count_table);
}