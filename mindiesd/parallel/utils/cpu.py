#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import subprocess
from dataclasses import dataclass
from typing import List, Dict, Tuple, Union, Optional

import psutil
import torch_npu

from mindiesd.utils.env import ENV
from mindiesd.utils.logs.logging import logger


class CommandExecutor:
    """Command execution utility class."""
    
    @staticmethod
    def run_cmd(cmd_list: List[str]) -> str:
        """Execute command and return output."""
        with subprocess.Popen(cmd_list,
                              shell=False,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            out, _ = proc.communicate(timeout=1000)
        return out.decode()


@dataclass
class NpuDeviceInfo:
    """NPU device information dataclass."""
    original_line: str = ""
    device_id: int = 0
    chip_id: int = 0
    logic_id: Union[int, str] = 0
    chip_name: str = ""
    
    def __post_init__(self):
        """Parse device information from original line."""
        parts = self.original_line.strip().split(None, 3)
        self.device_id = int(parts[0])
        self.chip_id = int(parts[1])
        self.logic_id = parts[2]
        self.chip_name = parts[3]
        
        # Convert logic_id to int if possible
        if isinstance(self.logic_id, str) and self.logic_id.isnumeric():
            self.logic_id = int(self.logic_id)


class HbmMonitor:
    """HBM information monitor class."""
    _visible_devices: Optional[List[int]] = None
    _hbm_capacity: Optional[int] = None
    _hbm_usage: Optional[float] = None
    
    @classmethod
    def _get_device_map(cls) -> Dict[int, NpuDeviceInfo]:
        """Get device mapping information."""
        device_map = {}
        device_info_output = CommandExecutor.run_cmd(["npu-smi", "info", "-m"]).strip().split("\n")[1:]
        
        for line in device_info_output:
            device_info = NpuDeviceInfo(line.strip())
            if isinstance(device_info.logic_id, int):
                device_map[device_info.logic_id] = device_info
        
        return device_map
    
    @classmethod
    def set_visible_devices(cls, world_size: int) -> None:
        """Set visible devices for current process."""
        if cls._visible_devices is not None:
            return
        
        if ENV.visible_devices is None:
            # Get all available devices
            device_map = cls._get_device_map()
            devices = sorted(list(device_map.keys()))
        else:
            devices = ENV.visible_devices
        
        # Map logic devices to physical NPU IDs
        device_map = cls._get_device_map()
        physical_npu_ids = []
        
        for device in devices:
            device_info = device_map.get(device)
            if device_info:
                physical_npu_ids.append(device_info.device_id)
        
        cls._visible_devices = physical_npu_ids
    
    @classmethod
    def get_hbm_capacity(cls, rank: int, world_size: int, need_nz: bool = False) -> int:
        """Get HBM capacity for specific device."""
        if cls._hbm_capacity is not None:
            return cls._hbm_capacity
        
        # Ensure visible devices are set
        if cls._visible_devices is None:
            cls.set_visible_devices(world_size)
        
        npu_id = cls._visible_devices[rank]
        soc_version = torch_npu._C._npu_get_soc_version()
        
        # Get memory information
        memory_output = CommandExecutor.run_cmd(["npu-smi", "info", "-i", f"{npu_id}", "-t", "memory"])
        memory_lines = memory_output.split("\n")[1:]
        
        # Determine capacity key based on SOC version
        if soc_version == 240:
            capacity_key = 'Capacity(MB)'
        elif not need_nz:
            capacity_key = 'HBM Capacity(MB)'
        else:
            capacity_key = 'DDR Capacity(MB)'
        
        # Parse capacity
        for line in memory_lines:
            try:
                key_value = line.strip().split(':', 1)
                if len(key_value) != 2:
                    continue
                
                key, value = key_value
                if key.strip() == capacity_key:
                    cls._hbm_capacity = int(value.strip()) * 1024 * 1024  # Convert to bytes
                    return cls._hbm_capacity
            except ValueError:
                continue  # Skip invalid lines
        
        raise ValueError(f"Failed to get HBM capacity for device {npu_id}")
    
    @classmethod
    def get_hbm_usage(cls, rank: int, world_size: int, need_nz: bool = False) -> float:
        """Get HBM usage rate for specific device."""
        if cls._hbm_usage is not None:
            return cls._hbm_usage
        
        # Ensure visible devices are set
        if cls._visible_devices is None:
            cls.set_visible_devices(world_size)
        
        npu_id = cls._visible_devices[rank]
        soc_version = torch_npu._C._npu_get_soc_version()
        
        # Get usage information
        usage_output = CommandExecutor.run_cmd(["npu-smi", "info", "-i", f"{npu_id}", "-t", "usages"])
        usage_lines = usage_output.split("\n")[1:]
        
        # Determine usage key based on SOC version
        if soc_version == 240:
            usage_key = 'Memory Usage Rate(%)'
        elif not need_nz:
            usage_key = 'HBM Usage Rate(%)'
        else:
            usage_key = 'DDR Usage Rate(%)'
        
        # Parse usage rate
        for line in usage_lines:
            try:
                key_value = line.strip().split(':', 1)
                if len(key_value) != 2:
                    continue
                
                key, value = key_value
                if key.strip() == usage_key:
                    usage_percent = float(value.strip())
                    cls._hbm_usage = (usage_percent + 1) / 100  # Add 1% buffer
                    return cls._hbm_usage
            except ValueError:
                continue  # Skip invalid lines
        
        raise ValueError(f"Failed to get HBM usage for device {npu_id}")


class DeviceTopologyManager:
    """Device topology management class."""
    
    @staticmethod
    def get_device_map() -> Dict[int, NpuDeviceInfo]:
        """Get device mapping information."""
        return HbmMonitor._get_device_map()
    
    @staticmethod
    def get_pcie_mapping(devices: List[int], keyword: str = "PCIeBusInfo") -> Dict[int, str]:
        """Get PCIe mapping for devices."""
        device_map = DeviceTopologyManager.get_device_map()
        pcie_mapping = {}
        
        for device in devices:
            device_info = device_map.get(device)
            if not device_info:
                raise RuntimeError(f"Failed to get info for device {device}. Use BIND_CPU=0 to skip.")
            
            # Get PCIe information
            pcie_cmd = ["npu-smi", "info", "-t", "board", 
                       "-i", f"{device_info.device_id}", 
                       "-c", f"{device_info.chip_id}"]
            pcie_output = CommandExecutor.run_cmd(pcie_cmd).strip().split("\n")
            
            for line in pcie_output:
                normalized_line = ''.join(line.split())  # Normalize whitespace
                if normalized_line.startswith(keyword):
                    pcie_mapping[device] = normalized_line[len(keyword) + 1:]
                    break
        
        return pcie_mapping
    
    @staticmethod
    def get_numa_mapping(pcie_mapping: Dict[int, str], 
                        keyword: str = "NUMAnode") -> Tuple[Dict[int, int], Dict[int, List[int]]]:
        """Get NUMA mapping from PCIe information."""
        device_numa = {}  # device -> numa_id
        numa_devices = {}  # numa_id -> [devices]
        
        for device, pcie_addr in pcie_mapping.items():
            # Get NUMA information from lspci
            lspci_cmd = ["lspci", "-s", f"{pcie_addr}", "-vvv"]
            lspci_output = CommandExecutor.run_cmd(lspci_cmd).split("\n")
            
            for line in lspci_output:
                normalized_line = ''.join(line.split())
                if normalized_line.startswith(keyword):
                    numa_id = int(normalized_line[len(keyword) + 1:])
                    device_numa[device] = numa_id
                    
                    # Update numa_devices mapping
                    if numa_id not in numa_devices:
                        numa_devices[numa_id] = []
                    numa_devices[numa_id].append(device)
                    break
        
        return device_numa, numa_devices
    
    @staticmethod
    def get_numa_mapping_fallback(devices: List[int], 
                                 keyword: str = "NUMAnode(s)") -> Tuple[Dict[int, int], Dict[int, List[int]]]:
        """Fallback NUMA mapping when direct mapping fails."""
        # Detect number of NUMA nodes
        numa_nodes = 1
        lscpu_output = CommandExecutor.run_cmd(["lscpu"]).split("\n")
        
        for line in lscpu_output:
            normalized_line = ''.join(line.split())
            if keyword in normalized_line:
                numa_nodes = int(normalized_line[-1])
                break
        
        # Calculate devices per NUMA node
        total_devices = len(devices)
        devices_per_numa = total_devices // numa_nodes
        remainder = total_devices % numa_nodes
        
        # Create device count list with remainder distribution
        device_counts = [devices_per_numa + (1 if i < remainder else 0) for i in range(numa_nodes)]
        
        # Calculate device ranges
        start_indices = [sum(device_counts[:i]) for i in range(numa_nodes)]
        end_indices = [sum(device_counts[:i+1]) for i in range(numa_nodes)]
        
        # Create NUMA to devices mapping
        numa_devices = {}
        device_numa = {}
        
        for numa_id in range(numa_nodes):
            start = start_indices[numa_id]
            end = end_indices[numa_id]
            numa_devices[numa_id] = devices[start:end]
            
            # Create reverse mapping
            for device in numa_devices[numa_id]:
                device_numa[device] = numa_id
        
        return device_numa, numa_devices
    
    @staticmethod
    def get_cpu_info(numa_ids: List[int], 
                    keyword_prefix: str = "NUMAnode", 
                    keyword_suffix: str = "CPU(s)") -> Dict[int, List[int]]:
        """Get CPU information for specified NUMA nodes."""
        cpu_mapping = {}
        
        # Generate keywords for each NUMA node
        numa_keywords = [f"{keyword_prefix}{numa_id}{keyword_suffix}" for numa_id in numa_ids]
        
        # Get CPU information
        lscpu_output = CommandExecutor.run_cmd(["lscpu"]).split("\n")
        
        for line in lscpu_output:
            normalized_line = ''.join(line.split())
            
            for keyword in numa_keywords:
                if normalized_line.startswith(keyword):
                    # Parse CPU ranges
                    parts = normalized_line.split(":")
                    cpu_ranges = parts[-1].split(",")
                    
                    # Expand ranges to individual CPU IDs
                    cpu_ids = []
                    for cpu_range in cpu_ranges:
                        endpoints = cpu_range.split("-")
                        if len(endpoints) != 2:
                            raise RuntimeError("Failed to parse lscpu output")
                        
                        start = int(endpoints[0])
                        end = int(endpoints[1])
                        cpu_ids.extend(range(start, end + 1))
                    
                    # Extract NUMA ID from keyword
                    numa_id = int(keyword.replace(keyword_prefix, "").replace(keyword_suffix, ""))
                    cpu_mapping[numa_id] = cpu_ids
                    break
        
        return cpu_mapping


class CpuBinder:
    """CPU binding utility class."""
    
    @staticmethod
    def bind_cpu_cores(world_size: int, rank: int, ratio: float = 1.0) -> None:
        """Bind CPU cores to current process based on device topology."""
        # Get visible devices
        if ENV.visible_devices is None:
            device_map = DeviceTopologyManager.get_device_map()
            devices = sorted(list(device_map.keys()))
        else:
            devices = ENV.visible_devices
        
        # Get PCIe mapping
        pcie_mapping = DeviceTopologyManager.get_pcie_mapping(devices)
        
        # Get NUMA mapping, fallback if needed
        device_numa, numa_devices = DeviceTopologyManager.get_numa_mapping(pcie_mapping)
        if not device_numa or not numa_devices:
            device_numa, numa_devices = DeviceTopologyManager.get_numa_mapping_fallback(devices)
        
        # Get CPU information for NUMA nodes
        cpu_info = DeviceTopologyManager.get_cpu_info(list(numa_devices.keys()))
        
        # Get current device and NUMA information
        current_device = devices[rank]
        numa_id = device_numa.get(current_device)
        
        # Get devices sharing the same NUMA node
        numa_share_devices = numa_devices.get(numa_id, [])
        numa_share_devices.sort()
        
        # Get all CPU cores for this NUMA node
        numa_cpu_cores = cpu_info.get(numa_id, [])
        
        logger.info(
            f"Rank {rank}: device={current_device}, numa_id={numa_id}, "
            f"shared_devices={numa_share_devices}, cpu_cores={numa_cpu_cores}")
        
        # Calculate CPU cores per device
        total_cores = len(numa_cpu_cores)
        num_devices = len(numa_share_devices)
        
        if ENV.cpu_binding_num is None:
            # Use ratio to calculate cores per device
            cores_per_device = int((total_cores * ratio) // num_devices)
        else:
            # Use explicit binding number from environment
            cores_per_device = int(ENV.cpu_binding_num)
            
            # Validate binding number
            if cores_per_device * num_devices > total_cores:
                raise RuntimeError(
                    f"Insufficient CPU cores in NUMA {numa_id}: "
                    f"requested {cores_per_device} cores per device for {num_devices} devices, "
                    f"but only {total_cores} cores available. Reduce CPU_BINDING_NUM.")
            
            if cores_per_device < 0:
                raise ValueError("CPU_BINDING_NUM must be a positive integer")
        
        # Get device index in shared devices list
        device_index = numa_share_devices.index(current_device)
        
        # Calculate core range for this device
        start_core = device_index * cores_per_device
        end_core = start_core + cores_per_device
        binding_cores = numa_cpu_cores[start_core:end_core]
        
        # Bind CPU cores
        process = psutil.Process()
        process.cpu_affinity(binding_cores)
        
        # Log result
        new_affinity = process.cpu_affinity()
        logger.info(f"Process {process.pid}: Bound to {len(new_affinity)} CPU cores: {new_affinity}")


# Backward compatibility wrappers
def execute_command(cmd_list):
    return CommandExecutor.run_cmd(cmd_list)


DeviceInfo = NpuDeviceInfo
NpuHbmInfo = HbmMonitor

def _get_device_map_info() -> Dict[int, NpuDeviceInfo]:
    return DeviceTopologyManager.get_device_map()


def _get_pcie_info(devices: List[int], keyword="PCIeBusInfo"):
    return DeviceTopologyManager.get_pcie_mapping(devices, keyword)


def _get_numa_info(pcie_tbl, keyword="NUMAnode"):
    return DeviceTopologyManager.get_numa_mapping(pcie_tbl, keyword)


def _get_numa_info_v2(devices: List[int], keyword="NUMAnode(s)") -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    return DeviceTopologyManager.get_numa_mapping_fallback(devices, keyword)


def _get_cpu_info(numa_ids, keyword1="NUMAnode", keyword2="CPU(s)"):
    return DeviceTopologyManager.get_cpu_info(numa_ids, keyword1, keyword2)


def bind_cpus(world_size, rank_id, ratio=1.0):
    CpuBinder.bind_cpu_cores(world_size, rank_id, ratio)
