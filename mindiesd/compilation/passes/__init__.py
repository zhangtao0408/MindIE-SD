

def active_pattern():
    from ..compiliation_config import CompilationConfig
    from .register_pattern_to_pass import register_pattern_to_pass
    if CompilationConfig.fusion_patterns.enable_rms_norm:
        from ..patterns import RMSNormPattern
        register_pattern_to_pass(RMSNormPattern)