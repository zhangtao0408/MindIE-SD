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
import logging
import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import mindietorch


@dataclass
class RuntimeIOInfo:
    input_shapes: List[tuple]
    input_dtypes: List[type]
    output_shapes: List[tuple]
    output_dtypes: List[type]
    model_type: str = "StableDiffusion"


@dataclass
class RuntimeIoData:
    io_info: RuntimeIOInfo
    input_spaces: List[np.ndarray]
    output_spaces: List[np.ndarray]


class BackgroundRuntime:
    def __init__(
            self,
            device_id: int,
            model_path: str,
            io_info: RuntimeIOInfo
    ):
        # Create a pipe for process synchronization
        self.sync_pipe, sync_pipe_peer = mp.Pipe(duplex=True)

        # Create shared buffers
        input_spaces = self.create_shared_buffers(io_info.input_shapes,
                                                  io_info.input_dtypes)
        output_spaces = self.create_shared_buffers(io_info.output_shapes,
                                                   io_info.output_dtypes)

        self.input_arrays = []
        self.output_arrays = []
        # Build numpy arrays on the shared buffers
        for (b, s, t) in zip(input_spaces, io_info.input_shapes, io_info.input_dtypes):
            self.input_arrays.append(np.frombuffer(b, dtype=t).reshape(s))

        for (b, s, t) in zip(output_spaces, io_info.output_shapes, io_info.output_dtypes):
            self.output_arrays.append(np.frombuffer(b, dtype=t).reshape(s))

        runtime_iodata = RuntimeIoData(
            io_info=io_info, input_spaces=input_spaces, output_spaces=output_spaces
        )
        mp.set_start_method('fork', force=True)
        self.p = mp.Process(target=self.run_infer,
                            args=[
                                sync_pipe_peer, runtime_iodata, device_id, model_path
                            ])
        self.p.start()

        # Wait until the sub process is ready
        self.wait()

    @staticmethod
    def create_shared_buffers(shapes: List[tuple],
                              dtypes: List[type]) -> List[mp.RawArray]:
        buffers = []
        for shape, dtype in zip(shapes, dtypes):
            size = 1
            for x in shape:
                size *= x

            raw_array = mp.RawArray(np.ctypeslib.as_ctypes_type(dtype), size)
            buffers.append(raw_array)

        return buffers

    @staticmethod
    def run_infer(
            sync_pipe: mp.connection.Connection,
            runtime_iodata: RuntimeIoData,
            device_id: int,
            model_path: str,
    ) -> None:
        # The sub process function
        # Create a runtime
        mindietorch.set_device(device_id)
        logging.info("[INFO] bg device id: %d", device_id)

        # Tell the main function that we are ready
        model = torch.jit.load(model_path).eval()

        input_arrays = []
        output_arrays = []
        input_spaces = runtime_iodata.input_spaces
        output_spaces = runtime_iodata.output_spaces
        io_info = runtime_iodata.io_info
        # Build numpy arrays on the shared buffers
        for (b, s, t) in zip(input_spaces, io_info.input_shapes, io_info.input_dtypes):
            input_arrays.append(np.frombuffer(b, dtype=t).reshape(s))
        for (b, s, t) in zip(output_spaces, io_info.output_shapes, io_info.output_dtypes):
            output_arrays.append(np.frombuffer(b, dtype=t).reshape(s))

        # Tell the main function that we are ready
        sync_pipe.send('')

        infer_num = 0
        preprocess_time = 0
        infer_time = 0
        forward_time = 0

        stream = mindietorch.npu.Stream(f"npu:{device_id}")

        # Keep looping until recived a 'STOP'
        while sync_pipe.recv() != 'STOP':
            start = time.time()
            sample, timestep, encoder_hidden_states = \
                [torch.Tensor(input_array) for input_array in input_arrays]
            sample_npu = sample.to(torch.float32).to(f"npu:{device_id}")
            timestep_npu = timestep.to(torch.int64).to(f"npu:{device_id}")
            encoder_hidden_states_npu = encoder_hidden_states.to(torch.float32).to(f"npu:{device_id}")

            preprocess_time += time.time() - start

            start2 = time.time()
            with mindietorch.npu.stream(stream):
                inf_start = time.time()
                output_npu = model(sample_npu, timestep_npu, encoder_hidden_states_npu)
                stream.synchronize()
                inf_end = time.time()

            output_cpu = output_npu.to('cpu')
            forward_time += inf_end - inf_start
            infer_time += time.time() - start2

            for i, _ in enumerate(output_arrays):
                output = output_cpu.numpy()
                output_arrays[i][:] = output[i][:]

            infer_num += 1
            sync_pipe.send('')

        infer_num /= 50

    @classmethod
    def clone(cls, device_id: int, model_path: str, runtime_info: RuntimeIOInfo) -> 'BackgroundRuntime':
        # Get shapes, datatypes from an existed engine,
        # then use them to create a BackgroundRuntime
        return cls(device_id, model_path, runtime_info)

    def wait(self):
        self.sync_pipe.recv()

    def stop(self):
        # Stop the sub process
        self.sync_pipe.send('STOP')

    def get_outputs(self) -> List[np.ndarray]:
        return self.output_arrays

    def wait_and_get_outputs(self) -> List[np.ndarray]:
        self.wait()
        return self.get_outputs()

    def infer(self, feeds: List[np.ndarray]) -> List[np.ndarray]:
        self.infer_asyn(feeds)
        return self.wait_and_get_outputs()

    def infer_asyn(self, feeds: List[np.ndarray]):
        for i, _ in enumerate(self.input_arrays):
            self.input_arrays[i][:] = feeds[i][:]

        self.sync_pipe.send('')


class BackgroundRuntimeCache:
    def __init__(
            self,
            device_id: int,
            model_path: str,
            io_info: RuntimeIOInfo
    ):
        # Create a pipe for process synchronization
        self.sync_pipe, sync_pipe_peer = mp.Pipe(duplex=True)

        # Create shared buffers
        input_spaces = self.create_shared_buffers(io_info.input_shapes,
                                                  io_info.input_dtypes)
        output_spaces = self.create_shared_buffers(io_info.output_shapes,
                                                   io_info.output_dtypes)

        # Build numpy arrays on the shared buffers

        self.input_arrays = []
        self.output_arrays = []
        for (b, s, t) in zip(input_spaces, io_info.input_shapes, io_info.input_dtypes):
            self.input_arrays.append(np.frombuffer(b, dtype=t).reshape(s))
        for (b, s, t) in zip(output_spaces, io_info.output_shapes, io_info.output_dtypes):
            self.output_arrays.append(np.frombuffer(b, dtype=t).reshape(s))

        runtime_iodata = RuntimeIoData(
            io_info=io_info, input_spaces=input_spaces, output_spaces=output_spaces
        )
        mp.set_start_method('fork', force=True)
        self.p = mp.Process(target=self.run_infer,
                            args=[
                                sync_pipe_peer, runtime_iodata, device_id, model_path
                            ])
        self.p.start()

        # Wait until the sub process is ready
        self.wait()

    @staticmethod
    def create_shared_buffers(shapes: List[tuple],
                              dtypes: List[type]) -> List[mp.RawArray]:
        buffers = []
        for shape, dtype in zip(shapes, dtypes):
            size = 1
            for x in shape:
                size *= x

            raw_array = mp.RawArray(np.ctypeslib.as_ctypes_type(dtype), size)
            buffers.append(raw_array)

        return buffers

    @staticmethod
    def run_infer(
            sync_pipe: mp.connection.Connection,
            runtime_iodata: RuntimeIoData,
            device_id: int,
            model_path: list,
    ) -> None:
        # The sub process function
        # Create a runtime
        mindietorch.set_device(device_id)
        logging.info("[INFO] bg device id: %d", device_id)

        # Tell the main function that we are ready
        model_cache = torch.jit.load(model_path[0]).eval()
        model_skip = torch.jit.load(model_path[1]).eval()

        # Build numpy arrays on the shared buffers
        input_arrays = []
        output_arrays = []
        input_spaces = runtime_iodata.input_spaces
        output_spaces = runtime_iodata.output_spaces
        io_info = runtime_iodata.io_info
        for (b, s, t) in zip(input_spaces, io_info.input_shapes, io_info.input_dtypes):
            input_arrays.append(np.frombuffer(b, dtype=t).reshape(s))
        for (b, s, t) in zip(output_spaces, io_info.output_shapes, io_info.output_dtypes):
            output_arrays.append(np.frombuffer(b, dtype=t).reshape(s))

        # Tell the main function that we are ready
        sync_pipe.send('')

        stream = mindietorch.npu.Stream(f"npu:{device_id}")

        return_cache = None

        # Keep looping until recived a 'STOP'
        while True:
            flag = sync_pipe.recv()
            if flag == 'STOP':
                break

            if io_info.model_type == "StableDiffusion":
                sample, timestep, encoder_hidden_states, return_flag = \
                    [torch.Tensor(input_array) for input_array in input_arrays]
                encoder_hidden_states_npu = encoder_hidden_states.to(torch.float32).to(f"npu:{device_id}")
            elif io_info.model_type == "StableDiffusionXL":
                sample, timestep, prompt_embeds, add_text_embeds, add_time_ids, return_flag = [
                    torch.Tensor(input_array) for input_array in input_arrays
                ]
                prompt_embeds_npu = prompt_embeds.to(torch.float32).to(f"npu:{device_id}")
                add_text_embeds_npu = add_text_embeds.to(torch.float32).to(f"npu:{device_id}")
                add_time_ids_npu = add_time_ids.to(torch.float32).to(f"npu:{device_id}")
            else:
                logging.error("[ERROR]model_type is unsupported")
                raise ValueError

            sample_npu = sample.to(torch.float32).to(f"npu:{device_id}")
            timestep_npu = timestep.to(torch.int64).to(f"npu:{device_id}")
            flag_npu = return_flag.to(torch.int64).to(f"npu:{device_id}")

            if flag == 'cache':
                with mindietorch.npu.stream(stream):
                    if io_info.model_type == "StableDiffusion":
                        output_npu = model_cache(sample_npu, timestep_npu, encoder_hidden_states_npu, flag_npu)
                    elif io_info.model_type == "StableDiffusionXL":
                        output_npu = model_cache(sample_npu, timestep_npu, prompt_embeds_npu, add_text_embeds_npu,
                                                 add_time_ids_npu, flag_npu)
                    else:
                        logging.error("[ERROR]model_type is unsupported")
                        raise ValueError
                    stream.synchronize()

                    output_cpu0 = output_npu[0].to('cpu')
                    output0 = output_cpu0.numpy()
                    output_arrays[0][:] = output0
                    return_cache = output_npu[1]
            else:
                with mindietorch.npu.stream(stream):
                    if io_info.model_type == "StableDiffusion":
                        output_npu = model_skip(sample_npu, timestep_npu, encoder_hidden_states_npu,
                                                flag_npu, return_cache)
                    elif io_info.model_type == "StableDiffusionXL":
                        output_npu = model_skip(sample_npu, timestep_npu, prompt_embeds_npu, add_text_embeds_npu,
                                                add_time_ids_npu, flag_npu, return_cache)
                    else:
                        logging.error("[ERROR]model_type is unsupported")
                        raise ValueError
                    stream.synchronize()

                    output_cpu0 = output_npu.to('cpu')
                    output0 = output_cpu0.numpy()
                    output_arrays[0][:] = output0

            sync_pipe.send('')

    @classmethod
    def clone(cls, device_id: int, model_path: str, runtime_info: RuntimeIOInfo) -> 'BackgroundRuntimeCache':
        # Get shapes, datatypes from an existed engine,
        # then use them to create a BackgroundRuntimeCache
        return cls(device_id, model_path, runtime_info)

    def infer_asyn(self, feeds: List[np.ndarray], skip) -> None:
        for i, _ in enumerate(self.input_arrays):
            self.input_arrays[i][:] = feeds[i][:]

        if skip:
            self.sync_pipe.send('skip')
        else:
            self.sync_pipe.send('cache')

    def wait(self) -> None:
        self.sync_pipe.recv()

    def get_outputs(self) -> List[np.ndarray]:
        return self.output_arrays

    def wait_and_get_outputs(self) -> List[np.ndarray]:
        self.wait()
        return self.get_outputs()

    def infer(self, feeds: List[np.ndarray]) -> List[np.ndarray]:
        self.infer_asyn(feeds)
        return self.wait_and_get_outputs()

    def stop(self):
        # Stop the sub process
        self.sync_pipe.send('STOP')
