import logging

class CompilationConfig:
    enable_freezing = True

    class fusion_patterns:
        enable_rms_norm = False
        enable_rope = True

    class debug:
        graph_log_url = None
        log_level = logging.WARN