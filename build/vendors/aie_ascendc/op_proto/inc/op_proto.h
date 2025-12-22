#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(LaPreprocess)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .OUTPUT(out_query, ge::TensorType::ALL())
    .OUTPUT(out_key, ge::TensorType::ALL())
    .OUTPUT(out_value, ge::TensorType::ALL())
    .ATTR(align_len, Int, 256)
    .OP_END_FACTORY_REG(LaPreprocess);

REG_OP(AscendLaserAttention)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .OPTIONAL_INPUT(atten_mask, ge::TensorType::ALL())
    .OPTIONAL_INPUT(alibi_mask, ge::TensorType::ALL())
    .OPTIONAL_INPUT(drop_mask, ge::TensorType::ALL())
    .OUTPUT(softmax_log_max_sum, ge::TensorType::ALL())
    .OUTPUT(attention_out, ge::TensorType::ALL())
    .REQUIRED_ATTR(scale_value, Float)
    .REQUIRED_ATTR(head_num, Int)
    .REQUIRED_ATTR(input_layout, String)
    .ATTR(keep_prob, Float, 1)
    .ATTR(pre_tokens, Int, 2147483647)
    .ATTR(next_tokens, Int, 1)
    .ATTR(is_highPrecision, Bool, true)
    .OP_END_FACTORY_REG(AscendLaserAttention);

REG_OP(BlockSparseAttention)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .OPTIONAL_INPUT(pse_shift, ge::TensorType::ALL())
    .OPTIONAL_INPUT(atten_mask, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths_kv, ge::TensorType::ALL())
    .OPTIONAL_INPUT(deq_scale1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(deq_scale2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_offset2, ge::TensorType::ALL())
    .INPUT(sparse_mask, ge::TensorType::ALL())
    .INPUT(sparse_count_table, ge::TensorType::ALL())
    .OUTPUT(attention_out, ge::TensorType::ALL())
    .REQUIRED_ATTR(num_heads, Int)
    .ATTR(scale_value, Float, 1)
    .ATTR(pre_tokens, Int, 214748647)
    .ATTR(next_tokens, Int, 0)
    .ATTR(input_layout, String, "BSH")
    .ATTR(num_key_value_heads, Int, 0)
    .ATTR(sparse_mode, Int, 0)
    .ATTR(inner_precise, Int, 1)
    .ATTR(sparse_size, Int, 1)
    .ATTR(causal, Bool, false)
    .OP_END_FACTORY_REG(BlockSparseAttention);

REG_OP(SparseBlockEstimate)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths_kv, ge::TensorType::ALL())
    .OUTPUT(sparse_mask, ge::TensorType::ALL())
    .OUTPUT(sparse_count_table, ge::TensorType::ALL())
    .ATTR(input_layout, String, "BNSD")
    .ATTR(stride, Int, 8)
    .ATTR(sparse_size, Int, 128)
    .ATTR(num_heads, Int, 1)
    .ATTR(num_key_value_heads, Int, 1)
    .ATTR(scale_value, Float, 1)
    .ATTR(threshold, Float, 1)
    .ATTR(causal, Bool, false)
    .ATTR(keep_sink, Bool, true)
    .ATTR(keep_recent, Bool, true)
    .ATTR(row_sparse, Float, 1)
    .OP_END_FACTORY_REG(SparseBlockEstimate);

}

#endif
