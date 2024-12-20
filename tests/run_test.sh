#!/bin/bash
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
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
set -e

# 修改test_models以及configs文件夹及子文件夹权限
chmod -R 750 ./test_models/
chmod -R 750 ./configs/ 

# 设置config文件权限
config_path_array=$(find . -name "*.json")
for config_path in ${config_path_array[@]}
do
    chmod 640 $config_path
done

# 下载open-sora代码作为精度验证基线
if [ -d "./open_sora" ]; then
    echo "open_sora exists! "
else
    git clone https://gitee.com/xixihahas/Open-Sora.git open_sora
fi

# 下载hunyuandit代码作为精度验证基线
if [ -d "./hunyuandit" ]; then
    echo "hunyuandit exists! "
else
    git clone https://gitee.com/Tencent/HunyuanDiT.git hunyuandit
fi


if command -v python3 &> /dev/null; then
    python_command=python3
else
    python_command=python
fi

current_directory=$(dirname "$(readlink -f "$0")")

${python_command} -m coverage run --source=../mindiesd ${current_directory}/run.py 2>&1 | tee ${current_directory}/run.log

${python_command} -m coverage report
${python_command} -m coverage xml -o ${current_directory}/coverage.xml

${python_command} ${current_directory}/scripts/unittest_summary.py ${current_directory}/run.log
