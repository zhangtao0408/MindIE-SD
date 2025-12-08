from torch.nn import Module
from .config import ParallelConfig
from .initialize.initialize import initialize
from .sharder.sharder import ModelSharder
from .fsdp.fsdp_wrapper import apply_fsdp


class Booster():
    def __init__(
        self,
        model: Module,
        parallel_config: ParallelConfig,
        parallel_policy
    ) -> None:
        super().__init__()
        self.model = model
        self.parallel_config = parallel_config
        self.parallel_policy = parallel_policy

    def boost(
        self,
        laucher
    ):
        # 初始化分布式环境，生成通信组
        initialize(laucher, self.parallel_config)
        #bind_cpus()
        #set_multi_thread_and_allocator()
        # 转换模型
        sharder = ModelSharder(self.model, self.parallel_policy, self.parallel_config)
        self.model = sharder.shard()

        #apply_fsdp(self.model, self.parallel_policy)
        return self.model



