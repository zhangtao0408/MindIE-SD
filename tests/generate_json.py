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


import argparse
import os
import json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_path",
                        default="./t2v_sora.txt", type=str,
                        help='path of prompts')
    parser.add_argument("--input_path",
                        default="./t2v_sora/",
                        type=str, help='input file dirtory path')
    parser.add_argument("--output_path",
                        default="./test.json",
                        type=str, help='output json  path')
    args = parser.parse_args()

    with open(args.prompt_path, "r") as f:
        prompts = [line.strip() for line in f.readlines()]
    vidio_name = sorted(os.listdir(args.input_path))
    res = {}
    for i, _ in enumerate(prompts):
        res[os.path.join(args.input_path, vidio_name[i])] = prompts[i]
    fd = os.open(args.output_path, os.O_WRONLY | os.O_CREAT, 0o644)
    with open(fd, 'w',) as f:
        json.dump(res, f)


