#!/bin/bash
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# 构建环境使用CANN主线包，容易引入兼容性问题。同时为了更好地控制对外发布内容，我们
# 在构建环境用msopgen工具生成工程，然后将要发布的算子交付件拷贝到新生成的工程构建
set -e

current_script_dir=$(realpath $1)

if [ -n "${ASCEND_TOOLKIT_HOME}" ]; then
    local_toolkit=${ASCEND_TOOLKIT_HOME}
    echo "Using ASCEND_TOOLKIT_HOME: ${local_toolkit}"
elif [ -d "/usr/local/Ascend/ascend-toolkit/latest" ]; then
    local_toolkit=/usr/local/Ascend/ascend-toolkit/latest
    echo "Using default toolkit path: ${local_toolkit}"
elif [ -d "/home/slave1/Ascend/ascend-toolkit/latest" ]; then
    local_toolkit=/home/slave1/Ascend/ascend-toolkit/latest
    echo "Using alternative toolkit path: ${local_toolkit}"
else
    echo "Can not find toolkit path, please set ASCEND_TOOLKIT_HOME"
    echo "eg: export ASCEND_TOOLKIT_HOME=/usr/local/Ascend/ascend-toolkit/latest"
    exit 1
fi

msopgen=${local_toolkit}/python/site-packages/bin/msopgen
if [ ! -f ${msopgen} ]; then
    echo "${msopgen} not exists"
    exit 1
fi

function get_npu_type() {
    if command -v npu-smi &> /dev/null; then
        npu_info=$(npu-smi info -m)
        if [[ $? -eq 0 ]]; then
            if echo "$npu_info" | grep -q "Ascend 910"; then
                echo "910"
            elif echo "$npu_info" | grep -q "Ascend 310"; then
                echo "310"
            else
                echo "unknown"
            fi
        else
            echo "unknown"
        fi
    else
        npu_type=$(python3 -c "import torch_npu; print(torch_npu.npu.get_device_name())")
        if [[ $? -eq 0 ]]; then
            if echo "$npu_type" | grep -q "910"; then
                echo "910"
            elif echo "$npu_type" | grep -q "310"; then
                echo "310"
            else
                echo "unknown"
            fi
        else
            echo "unknown"
        fi
    fi
}


function build_ops() {
    ori_path=${PWD}
    cd ${current_script_dir}
    rm -rf vendors
    npu_type=$(get_npu_type)
    
    if [[ "$npu_type" == "910" ]]; then
        echo "Detected Ascend 910 NPU. Building AscendC ops..."
        source ${current_script_dir}/build_ascendc_ops.sh
        rm -rf ${current_script_dir}/vendors/aie_ascendc/bin
        rm -rf ${current_script_dir}/vendors/aie_ascendc/op_api
    elif [[ "$npu_type" == "310" ]]; then
        echo "Detected Ascend 310 NPU. Building 310 ops..."
        source ${current_script_dir}/build_tik_ops.sh
        rm -rf ${current_script_dir}/vendors/customize/bin
    else
        echo $npu_type
        echo "Unknown or unsupported NPU type. No action taken."
    fi
    
    cd ${ori_path}
}

copy_ops() {
    dir_path=$(dirname "$PWD")
    SRC_DIR="${dir_path}/build/vendors"
    DST_DIR="${dir_path}/mindiesd/ops/vendors"

    echo "Source directory: $SRC_DIR"
    echo "Destination directory: $DST_DIR"

    # Check source directory
    if [ ! -d "$SRC_DIR" ]; then
        echo "Error: source directory $SRC_DIR does not exist!"
        return 1
    fi

    # Create destination directory
    mkdir -p "$DST_DIR"

    # (Optional) Clean the target directory
    echo "Cleaning destination directory..."
    rm -rf "${DST_DIR:?}/"*

    echo "Copying all subdirectories under pkg to mindie/ops..."
    for subdir in "$SRC_DIR"/*; do
        if [ -d "$subdir" ]; then
            echo "Copying directory: $subdir → $DST_DIR"
            cp -a "$subdir" "$DST_DIR/"
        fi
    done
    echo "Copy finished!"
}

build_ops
copy_ops