import torch
import torch.nn as nn
from torch.nn import functional as F
import torch.distributed as dist

class Pacthify(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def forward(self, input, dim=-1, is_overlap=True):
        length = input.shape[dim]
        if is_overlap:
            overlap = self.rank % 2
            start_idx = (length + self.world_size - 1) // self.world_size * self.rank - overlap
            end_idx = min((length + self.world_size - 1) // self. world_size * (self.rank + 1) - overlap + 1, length)
        else:
            start_idx = (length + self.world_size - 1) // self.world_size * self.rank
            end_idx = min((length + self.world_size - 1) // self.world_size * (self.rank + 1), length)
            idx = torch.arange(start_idx, end_idx, device=f"npu:{self.rank}")
            return input.index_select(dim, idx).clone()
        

class Depatchify(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

    def forward(self, patch_hidden_state, dim=-1, is_overlap=True):
        patch_shape = list(patch_hidden_state.shape)
        if is_overlap:
            overlap = self.rank % 2
            start_idx = overlap
            end_idx = patch_hidden_state.shape[dim] + overlap - 1
            idx = torch.arange(start_idx, end_idx, device=f"npu:{self.rank}")
            patch_hidden_state = patch_hidden_state.index_select(dim, idx)
        
        patch_length_list = [torch.empty([1], dtype=torch.init64, device=f"npu:{self.rank}") for _ in range(self.world_size)]
        dist.all_gather(
            patch_length_list,
            torch.tensor(
                [patch_hidden_state.shape[dim]],
                dtype=torch.int64,
                device=f"npu:{self.rank}"
            )
        )
        patch_shape = list(patch_hidden_state.shape)
        patch_hidden_state_list = []
        for i in range(self.world_size):
            patch_shape[dim] = patch_length_list[i].item()
            patch_hidden_state_list.append(
                torch.empty(tuple(patch_shape), dtype=patch_hidden_state.dtype, device=f"npu:{self.rank}"))
        dist.all_gather(
            patch_hidden_state_list,
            patch_hidden_state.contiguous()
        )

        return torch.cat(patch_hidden_state_list, dim)