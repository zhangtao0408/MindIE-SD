# Copyright 2024 xDiT team.
from typing import Any, Dict, List, Optional, Tuple, Union
import pickle

import torch
import torch.distributed
from torch.distributed import Backend, ProcessGroup

# Try to import MUSA support
_synchronize = None
try:
    import torch_musa
    from torch_musa.core.device import synchronize as musa_synchronize
    _synchronize = musa_synchronize
except ModuleNotFoundError:
    from torch.cuda import synchronize as cuda_synchronize
    _synchronize = cuda_synchronize


class TensorMetadata:
    """Metadata for a tensor used in distributed communication."""
    
    def __init__(self, device: str, dtype: torch.dtype, size: torch.Size):
        self.device = device
        self.dtype = dtype
        self.size = size
    
    def __repr__(self):
        return f"TensorMetadata(device={self.device}, dtype={self.dtype}, size={self.size})"


HAS_LONG_CTX_ATTN = True


class DistributedGroupManager:
    """
    Manager for distributed process groups and communication operations.
    
    This class wraps PyTorch ProcessGroup to provide advanced communication capabilities
    across different backends (HCCL, NCCL, Gloo, etc.).
    """
    
    def __init__(
        self,
        group_ranks: List[List[int]],
        local_rank: int,
        backend: Union[str, Backend] = "hccl",
    ):
        """Initialize distributed group manager.
        
        Args:
            group_ranks: List of rank lists, each defining a process group
            local_rank: Local rank for this process
            backend: Distributed backend to use
        """
        self.global_rank = torch.distributed.get_rank()
        self.local_rank = local_rank
        self.device_group = None
        self.cpu_group = None
        self.members = []
        self.group_size = 0
        self.rank_within_group = 0
        
        # Create process groups
        for ranks in group_ranks:
            # Create device group with specified backend
            dev_group = torch.distributed.new_group(ranks, backend=backend)
            # Create CPU group with Gloo backend for CPU-based coordination
            cpu_group = torch.distributed.new_group(ranks, backend="gloo")
            
            if self.global_rank in ranks:
                self.members = ranks
                self.group_size = len(ranks)
                self.rank_within_group = ranks.index(self.global_rank)
                self.device_group = dev_group
                self.cpu_group = cpu_group
        
        # Validate initialization
        if self.cpu_group is None:
            raise ValueError("Failed to initialize CPU group")
        if self.device_group is None:
            raise ValueError("Failed to initialize device group")
        
        self.device_type = "npu"
    
    @property
    def group_ranks(self) -> List[int]:
        """Return all ranks in this group."""
        return self.members
    
    @property
    def world_size(self) -> int:
        """Return the number of processes in this group."""
        return self.group_size
    
    @property
    def rank(self) -> int:
        """Return the global rank of this process."""
        return self.global_rank
    
    @property
    def group_rank(self) -> int:
        """Return the rank of this process within the group."""
        return self.rank_within_group
    
    @property
    def first_group_rank(self) -> int:
        """Return the first rank in this group."""
        return self.members[0]
    
    @property
    def last_group_rank(self) -> int:
        """Return the last rank in this group."""
        return self.members[-1]
    
    @property
    def is_first_rank(self) -> bool:
        """Check if this is the first rank in the group."""
        return self.global_rank == self.first_group_rank
    
    @property
    def is_last_rank(self) -> bool:
        """Check if this is the last rank in the group."""
        return self.global_rank == self.last_group_rank
    
    @property
    def next_global_rank(self) -> int:
        """Return the next rank in the group (wraps around)."""
        next_idx = (self.rank_within_group + 1) % self.group_size
        return self.members[next_idx]
    
    @property
    def prev_global_rank(self) -> int:
        """Return the previous rank in the group (wraps around)."""
        prev_idx = (self.rank_within_group - 1) % self.group_size
        return self.members[prev_idx]
    
    @property
    def next_group_rank(self) -> int:
        """Return the next rank index within the group (wraps around)."""
        return (self.rank_within_group + 1) % self.group_size
    
    @property
    def prev_group_rank(self) -> int:
        """Return the previous rank index within the group (wraps around)."""
        return (self.rank_within_group - 1) % self.group_size
    
    @property
    def skip_global_rank(self) -> int:
        """Return the skip rank for this process."""
        skip_idx = (self.group_size - self.rank_within_group - 1) % self.group_size
        return self.members[skip_idx]
    
    @property
    def skip_group_rank(self) -> int:
        """Return the skip rank index within the group."""
        return (self.group_size - self.rank_within_group - 1) % self.group_size
    
    def all_reduce(self, tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM) -> torch.Tensor:
        """Perform all-reduce operation on the given tensor.
        
        Args:
            tensor: Input tensor for all-reduce
            op: Reduction operation to perform
        
        Returns:
            The reduced tensor
        """
        if self.group_size == 1:
            return tensor
        
        torch.distributed.all_reduce(tensor, op=op, group=self.device_group)
        return tensor
    
    def all_gather(
        self, tensor: torch.Tensor, dim: int = 0, separate_tensors: bool = False
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        """Perform all-gather operation on the given tensor.
        
        Args:
            tensor: Input tensor for all-gather
            dim: Dimension along which to gather tensors
            separate_tensors: If True, return list of tensors instead of concatenated
        
        Returns:
            Gathered tensor or list of tensors
        """
        if self.group_size == 1:
            return tensor
        
        # Validate dimension
        if not (-tensor.dim() <= dim < tensor.dim()):
            raise ValueError(f"Invalid dim {dim} for tensor with shape {tensor.size()}")
        
        # Normalize negative dimension
        if dim < 0:
            dim += tensor.dim()
        
        # Allocate output tensor
        input_shape = list(tensor.size())
        output_shape = input_shape.copy()
        output_shape[0] *= self.group_size
        
        gathered_tensor = torch.empty(
            output_shape, dtype=tensor.dtype, device=tensor.device
        )
        
        # Perform all-gather operation
        torch.distributed.all_gather_into_tensor(
            gathered_tensor, tensor, group=self.device_group
        )
        
        if dim != 0:
            # Reshape for non-zero dimensions
            input_shape = list(tensor.size())
            gathered_tensor = gathered_tensor.view(
                [self.group_size] + input_shape
            ).movedim(0, dim)
        
        if separate_tensors:
            # Split into separate tensors
            tensor_list = []
            tensor_size = tensor.numel()
            flattened = gathered_tensor.view(-1)
            
            for i in range(self.group_size):
                start_idx = i * tensor_size
                end_idx = (i + 1) * tensor_size
                tensor_list.append(
                    flattened[start_idx:end_idx].view_as(tensor)
                )
            return tensor_list
        else:
            # Reshape to final shape
            final_shape = list(tensor.size())
            final_shape[dim] *= self.group_size
            return gathered_tensor.view(final_shape)
    
    def gather(
        self, tensor: torch.Tensor, dst_rank: int = 0, dim: int = -1
    ) -> Optional[torch.Tensor]:
        """Gather tensors from all processes to a single destination.
        
        Args:
            tensor: Input tensor to gather
            dst_rank: Rank within group to gather to
            dim: Dimension along which to gather
        
        Returns:
            Gathered tensor at destination, None otherwise
        """
        if self.group_size == 1:
            return tensor
        
        # Validate dimension
        if not (-tensor.dim() <= dim < tensor.dim()):
            raise ValueError(f"Invalid dim {dim} for tensor with shape {tensor.size()}")
        
        # Normalize negative dimension
        if dim < 0:
            dim += tensor.dim()
        
        # Prepare gather list
        gather_list = None
        if self.rank_within_group == dst_rank:
            gather_list = [torch.empty_like(tensor) for _ in range(self.group_size)]
        
        # Perform gather operation
        torch.distributed.gather(
            tensor, gather_list, dst=self.members[dst_rank], group=self.device_group
        )
        
        if gather_list is not None:
            return torch.cat(gather_list, dim=dim)
        return None
    
    def broadcast(self, tensor: torch.Tensor, src_rank: int = 0) -> torch.Tensor:
        """Broadcast tensor from source rank to all processes.
        
        Args:
            tensor: Tensor to broadcast (modified in-place)
            src_rank: Rank within group to broadcast from
        
        Returns:
            Broadcasted tensor
        """
        if self.group_size == 1:
            return tensor
        
        torch.distributed.broadcast(
            tensor, src=self.members[src_rank], group=self.device_group
        )
        return tensor
    
    def broadcast_object(self, obj: Optional[Any] = None, src_rank: int = 0) -> Any:
        """Broadcast a Python object to all processes.
        
        Args:
            obj: Object to broadcast (only used by source rank)
            src_rank: Rank within group to broadcast from
        
        Returns:
            Broadcasted object
        """
        if self.group_size == 1:
            return obj
        
        if self.rank_within_group == src_rank:
            torch.distributed.broadcast_object_list(
                [obj], src=self.members[src_rank], group=self.cpu_group
            )
            return obj
        else:
            recv_buffer = [None]
            torch.distributed.broadcast_object_list(
                recv_buffer, src=self.members[src_rank], group=self.cpu_group
            )
            return recv_buffer[0]
    
    def broadcast_object_list(
        self, obj_list: List[Any], src_rank: int = 0
    ) -> List[Any]:
        """Broadcast a list of Python objects to all processes.
        
        Args:
            obj_list: List of objects to broadcast
            src_rank: Rank within group to broadcast from
        
        Returns:
            Broadcasted object list
        """
        if self.group_size == 1:
            return obj_list
        
        torch.distributed.broadcast_object_list(
            obj_list, src=self.members[src_rank], group=self.device_group
        )
        return obj_list
    
    def send_object(self, obj: Any, dst_rank: int) -> None:
        """Send a Python object to a specific destination.
        
        Args:
            obj: Object to send
            dst_rank: Rank within group to send to
        """
        if dst_rank >= self.group_size:
            raise ValueError(f"Invalid destination rank {dst_rank}")
        
        if self.rank_within_group == dst_rank:
            raise ValueError("Cannot send to self")
        
        # Serialize object to tensor
        serialized = pickle.dumps(obj)
        obj_tensor = torch.frombuffer(serialized, dtype=torch.uint8)
        
        # Send size first
        size_tensor = torch.tensor([obj_tensor.numel()], dtype=torch.long, device="cpu")
        torch.distributed.send(
            size_tensor, dst=self.members[dst_rank], group=self.cpu_group
        )
        
        # Send serialized object
        torch.distributed.send(
            obj_tensor, dst=self.members[dst_rank], group=self.cpu_group
        )
    
    def recv_object(self, src_rank: int) -> Any:
        """Receive a Python object from a specific source.
        
        Args:
            src_rank: Rank within group to receive from
        
        Returns:
            Received object
        """
        if src_rank >= self.group_size:
            raise ValueError(f"Invalid source rank {src_rank}")
        
        if self.rank_within_group == src_rank:
            raise ValueError("Cannot receive from self")
        
        # Receive size
        size_tensor = torch.empty(1, dtype=torch.long, device="cpu")
        torch.distributed.recv(
            size_tensor, src=self.members[src_rank], group=self.cpu_group
        )
        
        # Receive serialized object
        obj_tensor = torch.empty(
            size_tensor.item(), dtype=torch.uint8, device="cpu"
        )
        torch.distributed.recv(
            obj_tensor, src=self.members[src_rank], group=self.cpu_group
        )
        
        # Deserialize object
        return pickle.loads(obj_tensor.numpy().tobytes())
    
    def barrier(self) -> None:
        """Perform a barrier synchronization across all processes in the group."""
        torch.distributed.barrier(group=self.cpu_group)
    
    def destroy(self) -> None:
        """Destroy the managed process groups."""
        if self.device_group is not None:
            torch.distributed.destroy_process_group(self.device_group)
            self.device_group = None
        
        if self.cpu_group is not None:
            torch.distributed.destroy_process_group(self.cpu_group)
            self.cpu_group = None


class PipelineDistributedManager(DistributedGroupManager):
    """Distributed group manager with pipeline parallelism support."""
    
    def __init__(
        self,
        group_ranks: List[List[int]],
        local_rank: int,
        backend: Union[str, Backend] = "hccl",
    ):
        """Initialize pipeline distributed manager.
        
        Args:
            group_ranks: List of rank lists, each defining a process group
            local_rank: Local rank for this process
            backend: Distributed backend to use
        """
        super().__init__(group_ranks, local_rank, backend)
        
        # Pipeline-specific attributes
        self.device_groups = []
        self.cpu_groups = []
        self.skip_device_group = None
        
        # Special handling for pipeline parallelism = 2
        if self.group_size == 2:
            # Create separate groups for each direction to avoid stalls
            for ranks in group_ranks:
                # Create two groups for bidirectional communication
                dev_group_0_1 = torch.distributed.new_group(ranks, backend=backend)
                dev_group_1_0 = torch.distributed.new_group(ranks, backend=backend)
                cpu_group_0_1 = torch.distributed.new_group(ranks, backend="gloo")
                cpu_group_1_0 = torch.distributed.new_group(ranks, backend="gloo")
                
                if self.global_rank in ranks:
                    self.device_groups = [dev_group_0_1, dev_group_1_0]
                    self.cpu_groups = [cpu_group_0_1, cpu_group_1_0]
        
        # Create skip device group for skip connections
        for ranks in group_ranks:
            skip_group = torch.distributed.new_group(ranks, backend=backend)
            if self.global_rank in ranks:
                self.skip_device_group = skip_group
        
        # Initialize pipeline buffers and state
        self.reset_pipeline_state()
    
    def reset_pipeline_state(self) -> None:
        """Reset pipeline communication state."""
        self.recv_tasks = []
        self.active_recv_tasks = []
        self.recv_buffers = {}
        self.send_shapes = {}
        self.recv_shapes = {}
        self.skip_recv_tasks = []
        self.active_skip_recv_tasks = []
        self.skip_recv_buffers = None
        self.dtype = None
        self.pipefusion_patches = None
    
    def set_config(self, dtype: torch.dtype) -> None:
        """Set pipeline configuration.
        
        Args:
            dtype: Data type for pipeline communication
        """
        self.dtype = dtype
    
    def pipeline_send(self, tensor: torch.Tensor, name: str = "latent", segment_idx: int = -1) -> None:
        """Send tensor through pipeline.
        
        Args:
            tensor: Tensor to send
            name: Name of the tensor for tracking
            segment_idx: Segment index for the tensor
        """
        tensor = tensor.contiguous()
        self._check_and_setup_pipeline_buffers(
            tensor_send_to_next=tensor, name=name, segment_idx=segment_idx
        )
        self._pipeline_send_impl(tensor).wait()
    
    def _pipeline_send_impl(self, tensor: torch.Tensor) -> torch.distributed.Work:
        """Implementation of pipeline send operation.
        
        Args:
            tensor: Tensor to send
        
        Returns:
            Async work handle
        """
        group = (self.device_groups[self.rank_within_group % 2]
                if self.group_size == 2 else self.device_group)
        
        return torch.distributed.isend(
            tensor, dst=self.next_global_rank, group=group
        )
    
    def _pipeline_recv_impl(self, tensor: torch.Tensor) -> torch.distributed.Work:
        """Implementation of pipeline receive operation.
        
        Args:
            tensor: Tensor buffer to receive into
        
        Returns:
            Async work handle
        """
        group = (self.device_groups[(self.rank_within_group + 1) % 2]
                if self.group_size == 2 else self.device_group)
        
        return torch.distributed.irecv(
            tensor, src=self.prev_global_rank, group=group
        )
    
    def _check_and_setup_pipeline_buffers(
        self,
        tensor_send_to_next: Optional[torch.Tensor] = None,
        recv_prev: bool = False,
        name: str = "latent",
        segment_idx: int = -1,
    ) -> None:
        """Check and setup pipeline buffers if needed.
        
        Args:
            tensor_send_to_next: Tensor being sent to next stage
            recv_prev: Whether receiving from previous stage
            name: Name of the tensor
            segment_idx: Segment index
        """
        # This method would contain the logic from _check_shape_and_buffer
        # and _communicate_shapes methods from the original code
        pass


class SequenceDistributedManager(DistributedGroupManager):
    """Distributed group manager for sequence parallelism."""
    
    def __init__(
        self,
        group_ranks: List[List[int]],
        local_rank: int,
        backend: Union[str, Backend] = "hccl",
        **kwargs,
    ):
        """Initialize sequence distributed manager.
        
        Args:
            group_ranks: List of rank lists, each defining a process group
            local_rank: Local rank for this process
            backend: Distributed backend to use
            **kwargs: Additional arguments
        """
        super().__init__(group_ranks, local_rank, backend)
        
        if HAS_LONG_CTX_ATTN:
            # Get Ulysses and ring groups from kwargs
            ulysses_group = kwargs.get("ulysses_group")
            ring_group = kwargs.get("ring_group")
            
            if ulysses_group is None:
                raise RuntimeError(
                    "Please provide 'ulysses_group' when initializing SequenceDistributedManager"
                )
            
            self.ulysses_group = ulysses_group
            self.ring_group = ring_group
            
            # Get group sizes and ranks
            self.ulysses_size = torch.distributed.get_world_size(self.ulysses_group)
            self.ulysses_rank = torch.distributed.get_rank(self.ulysses_group)
            
            if ring_group is not None:
                self.ring_size = torch.distributed.get_world_size(self.ring_group)
                self.ring_rank = torch.distributed.get_rank(self.ring_group)
            else:
                self.ring_size = 1
                self.ring_rank = 0
        else:
            # Default values when long context attention is not available
            self.ulysses_size = 1
            self.ulysses_rank = 0
            self.ring_size = 1
            self.ring_rank = 0


# Backward compatibility aliases
GroupCoordinator = DistributedGroupManager
PipelineParallelGroupCoordinator = PipelineDistributedManager
SequenceParallelGroupCoordinator = SequenceDistributedManager