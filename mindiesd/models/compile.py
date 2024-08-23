import torch

class ModelCompileConfig:
    def __init__(self):
        self.backend = "npu"
        

def compile(torch_module: torch.nn.Module, cfg, input_shape=None, input_dtype=None):
    if cfg.backend == "npu":
        # Todo: 通过替换模块中的FA等NPU性能更优模块来修改模型，参考diffusers使用npu的attention的替换方法
        return torch_module
    # torch_compile，通过map先映射每个模块的编译shape和type
    return compile_torch(torch_module, input_shape, input_dtype, cfg)


def compile_torch(torch_module: torch.nn.Module, inputs, cfg):
    import mindietorch
    inputs = []
    torch_inputs = []
    for shape, dtype in zip(input_shape, input_dtype):
        inputs.append(torch.randn(shape, dtype=dtype))
        torch_inputs.append(mindietorch.Input(shape, dtype))

    precision_policy = mindietorch.PrecisionPolicy.FP16 if (cfg.dtype == torch.float16) else mindietorch.PrecisionPolicy.FP32
    try:
        ts_module = torch.jit.trace(torch_module, inputs)
        return mindietorch.compile(
            ts_module,
            inputs=torch_inputs,
            precision_policy=precision_policy,
            soc_version=cfg.soc_version)
    except:
        # 失败了就返回torch_module，保证开箱即用
        return torch_module