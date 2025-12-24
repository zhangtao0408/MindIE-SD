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

#include <stdexcept>
#include <vector>

#include <torch/torch.h>
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include "torch_npu/csrc/libs/torch_npu.h"
#include "acl/acl.h"

namespace py = pybind11;

namespace mindiesd {
int32_t DeviceGetBareTgid()
{
    int32_t pid;
    aclError ret = aclrtDeviceGetBareTgid(&pid);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error("Call aclrtDeviceGetBareTgid failed! Please check ascend log for more details.");
    }
    return pid;
}

aclrtDrvMemHandle MallocPhysical(int32_t deviceId, size_t size)
{
    aclrtMemLocation location = {static_cast<uint32_t>(deviceId), ACL_MEM_LOCATION_TYPE_DEVICE};
    aclrtPhysicalMemProp prop = {ACL_MEM_HANDLE_TYPE_NONE, ACL_MEM_ALLOCATION_TYPE_PINNED,
        ACL_HBM_MEM_HUGE, location};
    aclrtDrvMemHandle handle;
    aclError ret = aclrtMallocPhysical(&handle, size, &prop, 0);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error("Call 'aclrtMallocPhysical' failed! Please check ascend log for more details.");
    }
    return handle;
}

uint64_t ExportToShareableHandle(aclrtDrvMemHandle handle, uint64_t flags)
{
    uint64_t shareableHandle;
    aclError ret = aclrtMemExportToShareableHandle(handle, ACL_MEM_HANDLE_TYPE_NONE, flags, &shareableHandle);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtMemExportToShareableHandle' failed! Please check ascend log for more details.");
    }
    return shareableHandle;
}

void SetPidToShareableHandle(uint64_t shareableHandle, std::vector<int>& pids)
{
    aclError ret = aclrtMemSetPidToShareableHandle(shareableHandle, pids.data(), pids.size());
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtMemSetPidToShareableHandle' failed! Please check ascend log for more details.");
    }
}

aclrtDrvMemHandle ImportFromShareableHandle(uint64_t shareableHandle, int32_t deviceId)
{
    aclrtDrvMemHandle handle;
    aclError ret = aclrtMemImportFromShareableHandle(shareableHandle, deviceId, &handle);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtMemImportFromShareableHandle' failed! Please check ascend log for more details.");
    }
    return handle;
}

uint8_t* ReserveMemAddressWithHandle(aclrtDrvMemHandle handle, size_t size, uint64_t flags)
{
    void* virPtr = nullptr;
    size_t alignment = 0;
    aclError ret = aclrtReserveMemAddress(&virPtr, size, alignment, nullptr, flags);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtReserveMemAddress' failed! Please check ascend log for more details.");
    }
    size_t offset = 0;
    ret = aclrtMapMem(virPtr, size, offset, handle, 0);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtMapMem' failed! Please check ascend log for more details.");
    }
    return static_cast<uint8_t*>(virPtr);
}

void MemcpyFromTensor(uint8_t* dst, const torch::Tensor& tensor, size_t size, size_t offset)
{
    void* dataPtr = tensor.storage().data_ptr().get();
    aclError ret = aclrtMemcpy(dst + offset, size, dataPtr, size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(
            "Call 'aclrtMemcpy' failed! Please check ascend log for more details.");
    }
}

void SetTensorDataPtr(torch::Tensor& tensor, uint8_t* dataPtr, size_t offset)
{
    at::Device device = tensor.device();
    tensor.storage().set_data_ptr(std::move(at::DataPtr(dataPtr + offset, device)));
}
}

PYBIND11_MODULE(share_memory, m)
{
    m.doc() = "The plugin for share memory";
    py::class_<torch::Tensor> torch_tensor_class(m, "Tensor");
    m.def("device_get_bare_tgid", &mindiesd::DeviceGetBareTgid);
    m.def("malloc_physical", &mindiesd::MallocPhysical, py::arg("device_id"), py::arg("size"));
    m.def("export_to_shareable_handle", &mindiesd::ExportToShareableHandle,
        py::arg("handle"), py::arg("flags")=0);
    m.def("set_pid_to_shareable_handle", &mindiesd::SetPidToShareableHandle,
        py::arg("shareable_handle"), py::arg("pids"));
    m.def("import_from_shareable_handle", &mindiesd::ImportFromShareableHandle,
        py::arg("shareable_handle"), py::arg("device_id"));
    m.def("reserve_mem_address_with_handle", &mindiesd::ReserveMemAddressWithHandle,
        py::arg("handle"), py::arg("size"), py::arg("flags"));
    m.def("memcpy_from_tensor", &mindiesd::MemcpyFromTensor,
        py::arg("dst"), py::arg("tensor"), py::arg("size"), py::arg("offset")=0);
    m.def("set_tensor_data_ptr", &mindiesd::SetTensorDataPtr,
        py::arg("tensor"), py::arg("data_ptr"), py::arg("offset")=0);
}