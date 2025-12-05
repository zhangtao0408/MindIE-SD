from dataclasses import dataclass, field
from typing import List

@dataclass
class ParallelConfig:
    dp_degree: int = 1
    sp_degree: int = 1
    ring_degree: int = 1
    tp_degree: int = 1
    pp_degree: int = 1
    ep_degree: int = 1
    vae_degree: int = 1
    cfg_degree: int = 1
    order: str = ""
    device_id_list: List[int] = field(default_factory=list)