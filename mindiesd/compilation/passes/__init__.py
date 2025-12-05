import threading

once_flag = threading.Event()


def activate_pattern_once():

    def activate_pattern():
        from ..compiliation_config import CompilationConfig
        from .register_pattern_to_pass import register_pattern_to_pass
        if CompilationConfig.fusion_patterns.enable_rms_norm:
            from ..patterns import RMSNormPattern
            register_pattern_to_pass(RMSNormPattern)
        if CompilationConfig.fusion_patterns.enable_rope:
            from ..patterns import RopePattern
            register_pattern_to_pass(RopePattern)

    if not once_flag.is_set():
        with threading.Lock():
            if not once_flag.is_set():
                activate_pattern()
                once_flag.set()