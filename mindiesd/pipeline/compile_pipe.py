from runtime.compile import compile

def compile_pipe(pipe, cfg):
    if hasattr(pipe, transformers):
        # 需要解决指定输入shape，使用map做映射还是提前运行一遍
        pipe.transformers = compile(pipe.transformers)
