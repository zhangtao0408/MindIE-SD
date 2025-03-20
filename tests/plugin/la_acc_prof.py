#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2025. Huawei Technologies Co.,Ltd. All rights reserved.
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
# limitations under the License

import csv
import torch
import torch.nn as nn
import torch_npu
import torch.nn.functional as F

torch.ops.load_library("../mindiesd/plugin/libPTAExtensionOPS.so")


def pad(input_tensor, base=256, dim=-2):
    shape_value = input_tensor.size(dim)
    if shape_value % base != 0:
        pad_size = ((shape_value // base) + 1) * base - shape_value
        padding_shape = list(input_tensor.shape)
        padding_shape[dim] = pad_size
        padding = torch.zeros(padding_shape, dtype=input_tensor.dtype, device=input_tensor.device)
        return torch.cat([input_tensor, padding], dim=dim)
    return input_tensor


def la_preprocess_input(query, key, value):
    if query.dtype != torch.float16:
        query = query.to(torch.float16)
        key = key.to(torch.float16)
        value = value.to(torch.float16)

    query = pad(query, 256, -2)
    query = pad(query, 128, -1)

    key = pad(key, 256, -2)
    key = pad(key, 128, -1)

    value = pad(value, 256, -2)
    value = pad(value, 128, -1)
    return query, key, value


def la_postprocess_output(attention_out, dtype, qseqlen, head_dim):
    if dtype != attention_out.dtype:
        attention_out = attention_out.to(dtype)
    attention_out = attention_out[:, :, :qseqlen, :head_dim]
    return attention_out


def read_configurations(file_path):
    configurations = []
    with open(file_path, mode='r') as file:
        reader = csv.DictReader(file)
        for row in reader:
            dtype = getattr(torch, row['dtype'], None)

            if dtype is None:
                raise ValueError(f"Unsupported dtype: {row['dtype']}")
            configurations.append({
                'batch_size': int(row['batch_size']),
                'head_num': int(row['head_num']),
                'q_seqlen': int(row['q_seqlen']),
                'kv_seqlen': int(row['kv_seqlen']),
                'head_dim': int(row['head_dim']),
                'dtype': dtype,
            })
    return configurations


def test(test_acc, configurations):
    for index, config in enumerate(configurations):
        device = torch.device("npu:10")
        torch.npu.set_device(device)

        batch_size = config['batch_size']
        head_num = config['head_num']
        q_seqlen = config['q_seqlen']
        kv_seqlen = config['kv_seqlen']
        head_dim = config['head_dim']
        dtype = config['dtype']

        scale_value = head_dim ** -0.5

        query_raw = torch.randn((batch_size, head_num, q_seqlen, head_dim), device=device, dtype=dtype)
        key_raw = torch.randn((batch_size, head_num, kv_seqlen, head_dim), device=device, dtype=dtype)
        value_raw = torch.randn(batch_size, head_num, kv_seqlen, head_dim, device=device, dtype=dtype)

        if not test_acc:
            count = 5
            experimental_config = torch_npu.profiler._ExperimentalConfig(
                export_type=torch_npu.profiler.ExportType.Text,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
                data_simplification=False
            )
            with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    with_stack=True,
                    record_shapes=True,
                    profile_memory=True,
                    schedule=torch_npu.profiler.schedule(wait=2, warmup=2, active=1, repeat=1),
                    experimental_config=experimental_config,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./prof_la/{index}")
            ) as prof:
                for _ in range(count):
                    query = query_raw.clone()
                    key = key_raw.clone()
                    value = value_raw.clone()

                    query, key, value = la_preprocess_input(query, key, value)
                    _, attention_out = torch.ops.mindie.la_mindie_sd(query, key, value,
                                                                     None, None, None, scale_value, head_num, "BNSD",
                                                                     1.0, 2147483647, 1, True)
                    attention_out = la_postprocess_output(attention_out, dtype, q_seqlen, head_dim)

                    fascore = torch_npu.npu_fusion_attention(
                        query_raw, key_raw, value_raw,
                        head_num=head_num,
                        input_layout="BNSD",
                        scale=scale_value,
                        pre_tockens=2147483647,
                        next_tockens=2147483647
                    )[0]
                    prof.step()
        else:
            query = query_raw.clone()
            key = key_raw.clone()
            value = value_raw.clone()

            query, key, value = la_preprocess_input(query, key, value)

            _, attention_out = torch.ops.mindie.la_mindie_sd(query, key, value,
                                                             None, None, None, scale_value, head_num, "BNSD", 1.0,
                                                             2147483647, 1, True)
            attention_out = la_postprocess_output(attention_out, dtype, q_seqlen, head_dim)

            fascore = torch_npu.npu_fusion_attention(
                query_raw, key_raw, value_raw,
                head_num=head_num,
                input_layout="BNSD",
                scale=scale_value,
                pre_tockens=2147483647,
                next_tockens=2147483647
            )[0]

            pfa = torch_npu.npu_prompt_flash_attention(
                query_raw, key_raw, value_raw,
                input_layout="BNSD",
                scale_value=scale_value,
                pre_tokens=2147483647,
                next_tokens=2147483647,
                num_heads=head_num)

            cosine_sim_vs_fascore = torch.cosine_similarity(
                attention_out.to("cpu").to(dtype=torch.float32).reshape(1, -1),
                fascore.to("cpu").reshape(1, -1)
            )[0]

            cosine_sim_vs_pfa = torch.cosine_similarity(
                pfa.to("cpu").to(dtype=torch.float32).reshape(1, -1),
                attention_out.to("cpu").reshape(1, -1)
            )[0]


if __name__ == "__main__":
    test_acc = True
    config_file = "./plugin/test_la.csv"
    configurations = read_configurations(config_file)
    test(test_acc, configurations)


