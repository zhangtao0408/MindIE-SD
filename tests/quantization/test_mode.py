#!/usr/bin/env python
# coding=utf-8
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

import unittest
from enum import IntFlag

from mindiesd.quantization.mode import QuantAlgo, QuantMode
from mindiesd.quantization.mode import QuantModeDescriptor


class TestQuantization(unittest.TestCase):

    def test_quant_algo(self):
        self.assertEqual(QuantAlgo.W8A8, 'W8A8')
        self.assertEqual(QuantAlgo.W8A16, 'W8A16')
        self.assertEqual(QuantAlgo.W4A16, 'W4A16')
        self.assertEqual(QuantAlgo.W4A16_AWQ, 'W4A16_AWQ')
        self.assertEqual(QuantAlgo.W4A8_AWQ, 'W4A8_AWQ')
        self.assertEqual(QuantAlgo.W4A16_GPTQ, 'W4A16_GPTQ')
        self.assertEqual(QuantAlgo.W8A16_GPTQ, 'W8A16_GPTQ')
        self.assertEqual(QuantAlgo.W8A8_SQ_PER_CHANNEL, 'W8A8_SQ_PER_CHANNEL')
        self.assertEqual(QuantAlgo.W8A8_SQ_PER_TENSOR, 'W8A8_SQ_PER_TENSOR')
        self.assertEqual(QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TENSOR, 'W8A8_SQ_PER_CHANNEL_PER_TENSOR')
        self.assertEqual(QuantAlgo.W8A8, 'W8A8')
        self.assertEqual(QuantAlgo.W8A8_SQ_PER_CHANNEL_PER_TOKEN, 'W8A8_SQ_PER_CHANNEL_PER_TOKEN')
        self.assertEqual(QuantAlgo.W8A8_SQ_PER_TENSOR_PER_TOKEN, 'W8A8_SQ_PER_TENSOR_PER_TOKEN')
        self.assertEqual(QuantAlgo.FP8, 'FP8')
        self.assertEqual(QuantAlgo.FP8_PER_CHANNEL_PER_TOKEN, 'FP8_PER_CHANNEL_PER_TOKEN')
        self.assertEqual(QuantAlgo.INT8, 'INT8')
        self.assertEqual(QuantAlgo.MINXED_PERCISION, 'MINXED_PERCISION')
        self.assertEqual(QuantAlgo.NO_QUANT, 'NO_QUANT')

    def test_quant_mode_descriptor(self):
        desc = QuantModeDescriptor()
        self.assertFalse(desc.quantize_weights)
        self.assertFalse(desc.quantize_activations)
        self.assertFalse(desc.per_token)
        self.assertFalse(desc.per_channel)
        self.assertFalse(desc.per_group)
        self.assertFalse(desc.use_int4_weights)
        self.assertFalse(desc.use_int8_kv_cache)
        self.assertFalse(desc.use_fp8_kv_cache)
        self.assertFalse(desc.use_fp8_qdq)
        self.assertFalse(desc.use_fp8_rowwise)

    def test_quant_mode(self):
        self.assertIsInstance(QuantMode.INT4_WEIGHTS, IntFlag)
        self.assertIsInstance(QuantMode.INT8_WEIGHTS, IntFlag)
        self.assertIsInstance(QuantMode.ACTIVATION, IntFlag)
        self.assertIsInstance(QuantMode.PER_CHANNEL, IntFlag)
        self.assertIsInstance(QuantMode.PER_TENSOR, IntFlag)
        self.assertIsInstance(QuantMode.PER_TOKEN, IntFlag)
        self.assertIsInstance(QuantMode.PER_GROUP, IntFlag)
        self.assertIsInstance(QuantMode.INT8_KV_CACHE, IntFlag)
        self.assertIsInstance(QuantMode.FP8_KV_CACHE, IntFlag)
        self.assertIsInstance(QuantMode.FP8_QDQ, IntFlag)
        self.assertIsInstance(QuantMode.FP8_ROWWISE, IntFlag)
        self.assertIsInstance(QuantMode.COUNT, IntFlag)
        self.assertIsInstance(QuantMode.WEIGHTS_AND_ACTIVATION, IntFlag)
        self.assertIsInstance(QuantMode.VALID_FLAG, IntFlag)

    def test_quant_mode_from_descriptor(self):
        desc = QuantModeDescriptor(quantize_weights=True, quantize_activations=True, per_token=True, per_channel=True)
        mode = QuantMode.from_descriptor(desc)
        self.assertTrue(mode.has_act_and_weight_quant())
        self.assertTrue(mode.has_per_channel_scaling())
        self.assertTrue(mode.has_per_token_dynamic_scaling())
        self.assertTrue(mode.has_weight_quant())

    def test_quant_mode_use_smooth_quant(self):
        mode = QuantMode.use_smooth_quant(per_token=True, per_channel=True)
        self.assertTrue(mode.has_act_and_weight_quant())
        self.assertTrue(mode.has_per_channel_scaling())
        self.assertTrue(mode.has_per_token_dynamic_scaling())

    def test_quant_mode_use_weight_only(self):
        mode = QuantMode.use_weight_only(use_int4_weights=True, per_group=True)
        self.assertTrue(mode.is_int4_weight_only_per_group())
        self.assertFalse(mode.has_act_and_weight_quant())

    def test_quant_mode_from_quant_algo(self):
        mode = QuantMode.from_quant_algo(QuantAlgo.W8A16)
        self.assertTrue(mode.is_int8_weight_only())
        self.assertFalse(mode.has_act_and_weight_quant())

    def test_quant_mode_is_int8_weight_only(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS)
        self.assertTrue(mode.is_int8_weight_only())

    def test_quant_mode_is_int4_weight_only(self):
        mode = QuantMode(QuantMode.INT4_WEIGHTS)
        self.assertTrue(mode.is_int4_weight_only())

    def test_quant_mode_is_weights_only(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS)
        self.assertTrue(mode.is_weights_only())

    def test_quant_mode_is_int8_weight_only_per_group(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS | QuantMode.PER_GROUP)
        self.assertTrue(mode.is_int8_weight_only_per_group())

    def test_quant_mode_is_int4_weight_only_per_group(self):
        mode = QuantMode(QuantMode.INT4_WEIGHTS | QuantMode.PER_GROUP)
        self.assertTrue(mode.is_int4_weight_only_per_group())

    def test_quant_mode_has_act_or_weight_quant(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS)
        self.assertTrue(mode.has_act_or_weight_quant())

    def test_quant_mode_has_act_and_weight_quant(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS | QuantMode.ACTIVATION)
        self.assertTrue(mode.has_act_and_weight_quant())

    def test_quant_mode_has_per_token_dynamic_scaling(self):
        mode = QuantMode(QuantMode.PER_TOKEN)
        self.assertTrue(mode.has_per_token_dynamic_scaling())

    def test_quant_mode_has_fp8_rowwise(self):
        mode = QuantMode(QuantMode.FP8_ROWWISE)
        self.assertTrue(mode.has_fp8_rowwise())

    def test_quant_mode_has_act_static_scaling(self):
        mode = QuantMode(0)
        self.assertTrue(mode.has_act_static_scaling())

    def test_quant_mode_has_per_channel_scaling(self):
        mode = QuantMode(QuantMode.PER_CHANNEL)
        self.assertTrue(mode.has_per_channel_scaling())

    def test_quant_mode_has_per_group_scaling(self):
        mode = QuantMode(QuantMode.PER_GROUP)
        self.assertTrue(mode.has_per_group_scaling())

    def test_quant_mode_has_int8_kv_cache(self):
        mode = QuantMode(QuantMode.INT8_KV_CACHE)
        self.assertTrue(mode.has_int8_kv_cache())

    def test_quant_mode_has_fp8_kv_cache(self):
        mode = QuantMode(QuantMode.FP8_KV_CACHE)
        self.assertTrue(mode.has_fp8_kv_cache())

    def test_quant_mode_has_kv_cache_quant(self):
        mode = QuantMode(QuantMode.INT8_KV_CACHE | QuantMode.FP8_KV_CACHE)
        self.assertTrue(mode.has_kv_cache_quant())

    def test_quant_mode_has_fp8_qdq(self):
        mode = QuantMode(QuantMode.FP8_QDQ)
        self.assertTrue(mode.has_fp8_qdq())

    def test_quant_mode_has_fp8_rowwise(self):
        mode = QuantMode(QuantMode.FP8_ROWWISE)
        self.assertTrue(mode.has_fp8_rowwise())

    def test_quant_mode_has_weight_quant(self):
        mode = QuantMode(QuantMode.INT4_WEIGHTS | QuantMode.INT8_WEIGHTS)
        self.assertTrue(mode.has_weight_quant())

    def test_quant_mode_set_int_kv_cache(self):
        mode = QuantMode(0)
        mode = mode.set_int_kv_cache()
        self.assertTrue(mode.has_int8_kv_cache())

    def test_quant_mode_set_fp8_kv_cache(self):
        mode = QuantMode(0)
        mode = mode.set_fp8_kv_cache()
        self.assertTrue(mode.has_fp8_kv_cache())

    def test_quant_mode_set_fp8_qdq(self):
        mode = QuantMode(0)
        mode = mode.set_fp8_qdq()
        self.assertTrue(mode.has_fp8_qdq())

    def test_quant_mode_set_fp8_rowwise(self):
        mode = QuantMode(0)
        mode = mode.set_fp8_rowwise()
        self.assertTrue(mode.has_fp8_rowwise())
        self.assertTrue(mode.has_per_token_dynamic_scaling())
        self.assertTrue(mode.has_per_channel_scaling())

    def test_quant_mode_to_dict(self):
        mode = QuantMode(QuantMode.INT8_WEIGHTS | QuantMode.ACTIVATION | QuantMode.PER_CHANNEL | QuantMode.PER_TOKEN)
        mode_dict = mode.to_dict()
        self.assertTrue(mode_dict["use_smooth_quant"])
        self.assertTrue(mode_dict["per_channel"])
        self.assertTrue(mode_dict["per_token"])
        self.assertFalse(mode_dict["per_group"])
        self.assertFalse(mode_dict["use_fp8_qdq"])
        self.assertFalse(mode_dict["use_fp8_rowwise"])
        self.assertFalse(mode_dict["use_int8_kv_cache"])
        self.assertFalse(mode_dict["use_fp8_kv_cache"])
        self.assertFalse(mode_dict["use_weight_only"])
        self.assertEqual(mode_dict["weight_only_precision"], 'int4')


class TestFromDescriptor(unittest.TestCase):
    def test_quantize_weights_only(self):
        desc = QuantModeDescriptor(quantize_weights=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.INT8_WEIGHTS)

    def test_quantize_activations_only(self):
        desc = QuantModeDescriptor(quantize_activations=True)
        with self.assertRaises(ValueError):
            QuantMode.from_descriptor(desc)

    def test_quantize_both(self):
        desc = QuantModeDescriptor(quantize_weights=True, quantize_activations=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.INT8_WEIGHTS | QuantMode.ACTIVATION)

    def test_per_channel_without_activation(self):
        desc = QuantModeDescriptor(per_channel=True)
        with self.assertRaises(ValueError):
            QuantMode.from_descriptor(desc)

    def test_per_token_without_activation(self):
        desc = QuantModeDescriptor(per_token=True)
        with self.assertRaises(ValueError):
            QuantMode.from_descriptor(desc)

    def test_per_channel_and_per_token(self):
        desc = QuantModeDescriptor(quantize_weights=True, quantize_activations=True, per_channel=True, per_token=True)
        self.assertEqual(QuantMode.from_descriptor(desc),
                         QuantMode.INT8_WEIGHTS | QuantMode.ACTIVATION | QuantMode.PER_CHANNEL | QuantMode.PER_TOKEN)

    def test_int4_weights(self):
        desc = QuantModeDescriptor(quantize_weights=True, use_int4_weights=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.INT4_WEIGHTS)

    def test_int8_kv_cache(self):
        desc = QuantModeDescriptor(use_int8_kv_cache=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.INT8_KV_CACHE)

    def test_fp8_kv_cache(self):
        desc = QuantModeDescriptor(use_fp8_kv_cache=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.FP8_KV_CACHE)

    def test_fp8_qdq(self):
        desc = QuantModeDescriptor(use_fp8_qdq=True)
        self.assertEqual(QuantMode.from_descriptor(desc), QuantMode.FP8_QDQ)

    def test_fp8_rowwise(self):
        desc = QuantModeDescriptor(use_fp8_rowwise=True)
        self.assertEqual(QuantMode.from_descriptor(desc),
                         QuantMode.FP8_ROWWISE | QuantMode.PER_TOKEN | QuantMode.PER_CHANNEL)

    def test_all_options(self):
        desc = QuantModeDescriptor(quantize_weights=True, quantize_activations=True, use_int4_weights=True,
                                   per_token=True, per_channel=True, per_group=True, use_int8_kv_cache=True,
                                   use_fp8_kv_cache=True, use_fp8_qdq=True, use_fp8_rowwise=True)
        expected_mode = QuantMode.INT4_WEIGHTS | QuantMode.ACTIVATION | QuantMode.PER_CHANNEL | QuantMode.PER_TOKEN | \
                        QuantMode.PER_GROUP | QuantMode.INT8_KV_CACHE | QuantMode.FP8_KV_CACHE | \
                        QuantMode.FP8_QDQ | QuantMode.FP8_ROWWISE
        self.assertEqual(QuantMode.from_descriptor(desc), expected_mode)


if __name__ == '__main__':
    unittest.main()
