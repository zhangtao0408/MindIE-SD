# MindIE SD Benchmark

## 1. 简介

MindIE SD Benchmark 模块是针对 MindIE SD 内算子、算法和调用 MindIE SD 算子算法的生成模型所设计的轻量 benchmark。旨在通过性能评估、精度评估帮助MindIE SD 相关使用人员快速定位、看护相关算子和算法的性能精度问题。

## 2. 组成介绍

### 2.1 对外接口

#### 2.1.1 benchmark_pipeline

benchmark_pipeline 为针对模型 pipeline 实现的装饰器，其接收 三个参数 text_encoder、transformer 和 vae，他们的默认值为 text_encoder='text_encoder', transformer='transformer', vae='vae'，这三个参数的作用是，提供各个模块在模型pipeline中的名称字符串，好帮助装饰器定位其入口，以便非嵌入式地改写相关函数，增加必要的benchmark功能。

使用该接口，需在对应 模型 pipeline 上使用该 装饰器，并传入对应模块的名称（若和default值相同则不需要传入参数），例如：
```python
from mindiesd_benchmark import benchmark_pipeline

[...]

@benchmark_pipeline()
class CogVideoXPipeline(...)
[...]

```
请注意，被修饰的pipeline必须包含上述模块，否则请不要使用该装饰器，可能会导致意料之外的行为。


#### 2.1.2 benchmark_operation

benchmark_operation 为针对算子实现的装饰器，其不接收参数，只需要在目标算子上使用相关装饰器即可。

例如：
```python
from mindiesd_benchmark import benchmark_operation

[...]

@benchmark_operation()
class Attention(...)
[...]

```

### 2.2 benchmark 入口

benchmark 的入口为 benchmark_run.py 文件，该文件会接收一个 config.json 配置文件，并从中解析相关 benchmark 任务的配置，如若不提供，则默认使用 ./config.json 位置文件。

例如：

`python benchmark_run.py --config_path ./config.json`

### 2.3 配置文件

本benchmark 采用 config.json 或其他 json 格式的文件为配置文件，文件中会提供 模型 benchmark 或 算子 benchmark 运行所必要的配置以、相关文件权重的路径、环境变量等，具体配置信息会在后文中介绍。

## 3. benchmark 运行流程

待完善

## 4. 配置文件

### 4.1 配置文件的字段

对于配置文件来说，用户应当知晓相应的 模型/算子 接收什么类型的参数，并对参数可能产生的影响有充分的了解，此处仅作示例。

#### 4.1.1 模型 benchmark 配置字段（以 CogVideoX 模型为例）

模型 benchmark 能够配置的字段分为三部分

① 运行模型python code所必需的参数字段，以运行 CogVideoX模型为例：

 * `"enter"`: 模型推理的入口，为 `module + func_name` 的格式，例如  `"enter": "MultiModal.CogVideoX.inference:infer"`，即入口为 MultiModal/CogVideoX/inference.py 中的 infer 函数.

 * `"prompt_file"`: 模型推理所需的prompt文件，例如 `"prompt_file": "./prompt.txt"`，根据实际 prompts 文件设置。

 * `"model_path"`: 模型文件所在位置，例如 `"model_path": "/data/CogVideoX-2b"`，根据实际模型权重路径设置。

 * `"output_path"`：输出结果保存的路径，例如 `"output_path": "./output"`，根据实际需要设置。

 * `"num_frames"` `"width"` `"height"` `"fps"`：生成帧数、生成视频宽度、生成视频高度、生成视频fps，根据实际需要设置。

 * `"num_inference_steps"`：每帧生成使用的步数，例如 `"num_inference_steps": 50`，根据实际需要设置。

 * `"dtype"`：模型数据类型，例如 `"dtype": "float16"`，根据实际情况设置。

 * `"seed"`：生成时使用的种子数，例如 `"seed": 42`，根据实际需要设置。

 * `"enable_offload"`：若 device memory 放不下是否使用 host momory 承载部分权重，例如 `"enable_offload": ""`，增加了该参数即enable，根据实际需要设置。

② 运行模型需要设置的环境变量和torchrun 参数

* `"TASK_QUEUE_ENABLE"`：开启二级流水，例如 `"TASK_QUEUE_ENABLE": 2`，根据实际需要设置。

* `"ASCEND_RT_VISIBLE_DEVICES"`：可见的 Ascend 设备号，例如 `"ASCEND_RT_VISIBLE_DEVICES": ""0, 1, 2, 3, 4, 5, 6`，根据实际需要设置

* `"master_port"`：卡间通信的端口号，例如 `"master_port": "2002"`，根据实际需要设置。

* `"nproc_per_node"`：每个节点的进程数，例如 `"nproc_per_node": 4`，根据实际需要设置。

以上参数设置根据模型不同亦会不同，可参考各个模型的附带readme文件。

③ 运行模型benchmark 的相关配置

* `"range"`：需要运行 benchmark 的范围，因为当前SD模型一般由 text encoder/diffusion/vae decoder 三个大模块组成，也是我们进行性能分析和精度问题定位的主要模块，故当前的`"range"` 可选值有 \[ `"NONE"`, `"ALL"`, `"TEXT_ENCODER"`, `"TRANSFORMER"`, `"VAE"`\]，分别表示跳过、整个模型、text encoder部分、transformer部分和vae decoder部分。

* `"mode"`：需要运行benchmark 的模式，可选项有\[ `"SKIP"`, `"PERFORMANCE"`, `ACCURACY`, `ACCURACY_PERFORMANCE`\]，分别表示 跳过、性能、精度、性能与精度模式。

* `"record_profile"`：表示是否记录profile，该选项仅在 `"mode"` 为 \[`"PERFORMANCE"`, `ACCURACY_PERFORMANCE`\] 之一时有效，其应为 \[`true`, `false`\]之一。

* `"profile_path"`：表示记录profile时相关文件的保存路径，仅当 `"record_profile"` 为 `true`时有效，例如 `"profile_path": "./profiling"`。

* `"profiler_level"`：表示记录profile时采集数据的等级，请请在了解该选项的情况下设置该选项，例如 `"profiler_level": "Level0"`。

* `"record_time"`：表示是否记录选定benchmark范围的端到端时间，其应为 \[`true`, `false`\]之一。

上述参数可能会根据 benchmark 功能不同而变化。

#### 4.1.2 模型 benchmark 配置示例

```bash
PROMPT_FILE_PATH = "./prompts.txt"
MODEL_PATH = "/path_to_model/CogVideoX-2b/"
```


```json
{
    "model": {
        "CogVideoX": {
            "main": {
                "benchmark": {
                    "mode": "PERFORMANCE",
                    "record_profile": true,
                    "profile_path": "./profiling",
                    "profiler_level": "level0",
                    "record_time": true
                },
                "range": "ALL",
                "envs": {
                    "INF_NAN_MODE_FORCE_DISABLE": "1",
                    "TASK_QUEUE_ENABLE": "2",
                    "ASCEND_RT_VISIBLE_DEVICES": "0, 1, 2, 3, 4, 5, 6, 7"
                },
                "torchrun": {
                    "master_port": 2002,
                    "nproc_per_node": 8
                },
                "inference": {
                    "enter": "MultiModal.CogVideoX.inference:infer",
                    "prompt_file": ${PROMPT_FILE_PATH},
                    "model_path": ${MODEL_PATH},
                    "output_path": "./output",
                    "num_frames": 48,
                    "width": 720,
                    "height": 480,
                    "fps": 8,
                    "num_inference_steps": 50,
                    "dtype": "float16",
                    "seed": 42
                }
            }
        }
    }
}
```

#### 4.1.3 文件目录

以上，进行模型 benchmark 的准备工作已经完成，当前的文件结构和运行命令如下：

```bash
MindIE-SD
├── mindiesd_benchmarks
│   ├── README.md
│   ├── __init__.py
│   ├── benchmark_decorator.py
│   ├── benchmark_run.py
│   ├── benchmark_task.py
│   ├── benchmark_utils.py
│   ├── config.json
|   └── MultiModal
│       └── CogVideoX
│           ├── README.md
│           ├── __pycache__
│           ├── cogvideox_5b
│           ├── inference.py
│           ├── prompts.txt
│           └── requirements.txt
[...]

cd mindiesd_benchmarks
python benchmark_run.py
```

#### 4.1.4 算子

算子 benchmark 能够配置的字段亦分为三部分

+ 初始化算子所必须的参数及其对应值，以运行 Linear benchmark 为例

* `"in_features"`: 初始化 Attention 入参的维度

* `"out_features"`: 出书画多头注意力的 heads 的数值

* `"bias"`: 是否使用 qkv bias

* `"op_type"`: 是否使用 qk norm

这些参数来自 Linear 初始化所需参数，具体可以参考 `MindIE-SD/mindiesd/layers/linear.py` 中 Linear 类的初始化部分：
```python
class Linear(nn.Module):

    def __init__(
            self, in_features: int, out_features: int, bias: bool = True, device=None, dtype=None,
            op_type="matmulv2") -> None:
        [...]
```

对应参数应和初始化目标算子所需要的参数对齐。

+ 运行算子benchmark的相关配置

* `"mode"`：需要运行benchmark 的模式，可选项有\[ `"SKIP"`, `"PERFORMANCE"`, `ACCURACY`, `ACCURACY_PERFORMANCE`\]，分别表示 跳过、性能、精度、性能与精度模式。

* `"record_profile"`：表示是否记录profile，该选项仅在 `"mode"` 为 \[`"PERFORMANCE"`, `ACCURACY_PERFORMANCE`\] 之一时有效，其应为 \[`true`, `false`\]之一。

* `"profile_path"`：表示记录profile时相关文件的保存路径，仅当 `"record_profile"` 为 `true`时有效，例如 `"profile_path": "./profiling"`。

* `"profiler_level"`：表示记录profile时采集数据的等级，请请在了解该选项的情况下设置该选项，例如 `"profiler_level": "Level0"`。

* `"warmup"`: 表示 warmup 次数，warmup阶段的profiling数据不会记录。

* `"loop"`: 表示循环的次数，用于减小单次的误差。

* `"record_time"`：表示是否记录目标算子端到端时间，其应为 \[`true`, `false`\]之一。

+ 运行算子所必须的 mock 输入

* `"input"`: 其应该一个列表，内含所有进行算子forward时所需参数的名称及其shape，用于benchmark时生成随机数据进行性能或精度分析。

    本次例子中所使用的 Linear 在 forward 时接收一个名为 `input` 的 tensor：
    ```python
        def forward(self, input: Tensor) -> Tensor:
            [...]
    ```

#### 4.1.5 算子 benchmark 配置示例

```json
{
    "operation": {
        "Linear": {
            "main": {
                "benchmark": {
                    "mode": "PERFORMANCE",
                    "record_profile": true,
                    "profile_path": "./profiling",
                    "profiler_level": "Level0",
                    "warmup": 5,
                    "loop": 10,
                    "record_time": true
                },
                "dtype": "bfloat16",
                "init_params": {
                    "in_features": 1152,
                    "out_features": 16,
                    "bias": true,
                    "op_type": "matmulv2"
                },
                "input": {
                    "input": [16, 1152]
                }
            }
        }
    }
}
```

### 4.2 通过 main 和 supplement 配置多个 benchmark 任务

#### 4.2.1 main 和 supplement 的关系

无论是模型的 benchmark 还是 算子的benchmark，都需要提供一个main字段包含的config，用作主要的，完整的config信息。而在此基础上，supplement 中的字段，可以随意添加，在实际执行过程中，只会基于main config 的基础修改supplement中提到的配置字段，从而生成新的benchmark task，类似于子类重载基类的方法。

#### 4.2.2 supplement 示例

supplement config 应与 main config 是并列关系，假设现在需要跑额外两个 Attention 算子的benchmark，其中一个需要测试 fp16 下的精度/性能，第二个精度也变为 fp16，同时需要运行不同输入 shape下的性能，那么相应的 supplement 可以写作如下：
```json
    "supplement": [
        {
            "dtype": "float16"
        },
        {
            "dtype": "float16",
            "input": {
                "input": [2048, 1152]
            }
        }
    ]
```
