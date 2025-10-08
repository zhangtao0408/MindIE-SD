/**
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

#include "register/register.h"

namespace domi {
    // Onnx ParseParams
    Status ParseParamAscendLaserAttention(const ge::Operator& opSrc, ge::Operator& opDest)
    {
        (void) opSrc;
        (void) opDest;
        return SUCCESS;
    }

    static std::vector<ge::AscendString> supportedOnnxVersion ({
        "ai.onnx::8::AscendLaserAttention",
        "ai.onnx::9::AscendLaserAttention",
        "ai.onnx::10::AscendLaserAttention",
        "ai.onnx::11::AscendLaserAttention",
        "ai.onnx::12::AscendLaserAttention",
        "ai.onnx::13::AscendLaserAttention",
        "ai.onnx::14::AscendLaserAttention",
        "ai.onnx::15::AscendLaserAttention",
        "ai.onnx::16::AscendLaserAttention",
        "ai.onnx::17::AscendLaserAttention",
        "ai.onnx::18::AscendLaserAttention",
    });

    // register AscendLaserAttention op info to GE
    REGISTER_CUSTOM_OP("AscendLaserAttention")
        .FrameworkType(ONNX)
        .OriginOpType(supportedOnnxVersion)
        .ParseParamsByOperatorFn(ParseParamAscendLaserAttention)
        .ImplyType(ImplyType::TVM);
}  // namespace domi
