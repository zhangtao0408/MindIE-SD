from runtime.compile import compile
from models.compile_config import ModelCompileConfig


class PipelineCompileConfig:
    def __init__(self):
        self.backend = "npu"


def compile_pipe(pipe, cfg):
    model_build_cfg = get_model_compile_config(cfg)
    pipe.backend = cfg.backend
    if hasattr(pipe, transformers):
        pipe.transformers = compile(pipe.transformers)


def get_model_compile_config(cfg):
    # 需要将pipe编译的cfg改为ModelCompileConfig
    return ModelCompileConfig()