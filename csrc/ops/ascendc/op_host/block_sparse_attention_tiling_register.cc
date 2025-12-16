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

#include "block_sparse_attention_tiling.h"
#include "register/op_def_registry.h"
#include "ops_error.h"
using namespace ge;
using namespace AscendC;
namespace optiling {
constexpr uint32_t ACTUAL_SEQ_Q_INDEX_BSA = 5;
constexpr uint32_t ACTUAL_SEQ_KV_INDEX_BSA = 6;
constexpr uint32_t SPARSE_CNT_TABLE_INDEX_BSA = 13;
IMPL_OP_OPTILING(BlockSparseAttention)
    .TilingInputsDataDependency({ACTUAL_SEQ_Q_INDEX_BSA, ACTUAL_SEQ_KV_INDEX_BSA})
    .Tiling(TilingBlockSparseAttention);
}  // namespace optiling
