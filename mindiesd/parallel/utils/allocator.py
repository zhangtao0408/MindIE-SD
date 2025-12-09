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

import os
import subprocess
from glob import glob
from os.path import expanduser, join, sep


def _setup_lib_preload(lib_name: str) -> bool:
    """Setup LD_PRELOAD for specified library."""
    # Define library paths in priority order
    lib_search_paths = []
    
    # Check conda environment
    if 'CONDA_PREFIX' in os.environ:
        lib_search_paths.append(join(os.environ['CONDA_PREFIX'], 'lib'))
    
    # Check virtual environment
    if 'VIRTUAL_ENV' in os.environ:
        lib_search_paths.append(join(os.environ['VIRTUAL_ENV'], 'lib'))
    
    # System and user paths
    lib_search_paths.extend([
        join(expanduser('~'), '.local', 'lib'),
        '/usr/local/lib',
        '/usr/local/lib64',
        '/usr/lib',
        '/usr/lib64',
    ])
    
    # Check if library is already preloaded
    current_preload = os.getenv('LD_PRELOAD', '')
    preload_libs = [lib.strip() for lib in current_preload.split(':') if lib.strip()]
    lib_filename = f'lib{lib_name}.so'
    
    for lib_path in preload_libs:
        if lib_path.endswith(lib_filename):
            return True
    
    # Search for library in defined paths
    for search_path in lib_search_paths:
        full_lib_path = join(search_path, lib_filename)
        matching_libs = glob(full_lib_path)
        
        if matching_libs:
            # Found library, update LD_PRELOAD
            new_preload = [matching_libs[0]] + preload_libs
            os.environ['LD_PRELOAD'] = ':'.join(new_preload)
            return True
    
    return False


def _check_numactl_availability() -> bool:
    """Check if numactl is available on the system."""
    try:
        result = subprocess.run(
            ['numactl', '-C', '0', '-m', '0', 'hostname'],
            capture_output=True,
            text=True,
            check=False,
            timeout=5
        )
        return result.returncode == 0
    except (subprocess.SubprocessError, FileNotFoundError, TimeoutError):
        return False


def _configure_environment_var(var_name: str, var_value: str, logger) -> None:
    """Configure environment variable with logging."""
    if not var_value:
        logger.warning(f"Environment variable {var_name} has empty value")
        return
    
    current_value = os.getenv(var_name)
    if current_value is None:
        os.environ[var_name] = var_value
        logger.debug(f"Set {var_name} to {var_value}")
    elif current_value != var_value:
        logger.warning(
            f"Overriding {var_name} with existing value: {current_value}. "
            f"New value {var_value} will be ignored."
        )


def setup_memory_allocator(logger, enable_tcmalloc: bool = True, 
                           enable_jemalloc: bool = False, 
                           use_default: bool = False, 
                           msg_lib_notfound: str = "Library not found:") -> None:
    """
    Configure memory allocator (TCMalloc/JeMalloc) with LD_PRELOAD.
    
    Args:
        logger: Logger instance for logging messages
        enable_tcmalloc: Whether to enable TCMalloc
        enable_jemalloc: Whether to enable JeMalloc
        use_default: Whether to use default allocator
        msg_lib_notfound: Message to display when library is not found
    """
    if enable_tcmalloc and enable_jemalloc:
        raise RuntimeError("Cannot enable both TCMalloc and JeMalloc simultaneously")
    
    # Use default allocator if requested
    if use_default:
        logger.info("Using default memory allocator")
        return
    
    allocator_configured = False
    
    # Try TCMalloc first if enabled
    if enable_tcmalloc:
        logger.info("Attempting to use TCMalloc memory allocator")
        if _setup_lib_preload('tcmalloc'):
            logger.info("Successfully configured TCMalloc")
            allocator_configured = True
        else:
            logger.warning(
                f"{msg_lib_notfound} TCMalloc. "
                f"You can install it with: conda install -c conda-forge gperftools"
            )
    
    # Try JeMalloc if TCMalloc failed or not enabled
    if not allocator_configured and enable_jemalloc:
        logger.info("Attempting to use JeMalloc memory allocator")
        if _setup_lib_preload('jemalloc'):
            logger.info("Successfully configured JeMalloc")
            allocator_configured = True
            # Set JeMalloc specific configuration
            _configure_environment_var(
                'MALLOC_CONF',
                'oversize_threshold:1,background_thread:true,metadata_thp:auto',
                logger
            )
        else:
            logger.warning(
                f"{msg_lib_notfound} JeMalloc. "
                f"You can install it with: conda install -c conda-forge jemalloc"
            )
    
    # Try both allocators if none were explicitly enabled
    if not enable_tcmalloc and not enable_jemalloc:
        logger.info("Attempting to configure optimal memory allocator")
        
        # Try TCMalloc first
        if _setup_lib_preload('tcmalloc'):
            logger.info("Using TCMalloc memory allocator")
            allocator_configured = True
        # Try JeMalloc if TCMalloc failed
        elif _setup_lib_preload('jemalloc'):
            logger.info("Using JeMalloc memory allocator")
            _configure_environment_var(
                'MALLOC_CONF',
                'oversize_threshold:1,background_thread:true,metadata_thp:auto',
                logger
            )
            allocator_configured = True
        else:
            logger.warning(
                "Failed to find TCMalloc or JeMalloc. Using default memory allocator. "
                "This may impact performance."
            )


def setup_multi_threading(logger, ncores_per_instance: int, 
                          disable_iomp: bool = False, 
                          set_kmp_affinity: bool = True, 
                          enable_tcmalloc: bool = True, 
                          enable_jemalloc: bool = False, 
                          use_default_allocator: bool = False, 
                          msg_lib_notfound: str = "Library not found:") -> None:
    """
    Configure multi-threading settings and memory allocator.
    
    Args:
        logger: Logger instance for logging messages
        ncores_per_instance: Number of cores per instance
        disable_iomp: Whether to disable Intel OpenMP
        set_kmp_affinity: Whether to set KMP affinity
        enable_tcmalloc: Whether to enable TCMalloc
        enable_jemalloc: Whether to enable JeMalloc
        use_default_allocator: Whether to use default allocator
        msg_lib_notfound: Message to display when library is not found
    """
    # Setup memory allocator first
    setup_memory_allocator(
        logger=logger,
        enable_tcmalloc=enable_tcmalloc,
        enable_jemalloc=enable_jemalloc,
        use_default=use_default_allocator,
        msg_lib_notfound=msg_lib_notfound
    )
    
    # Configure OpenMP threads
    _configure_environment_var('OMP_NUM_THREADS', str(ncores_per_instance), logger)
    
    # Setup Intel OpenMP if not disabled
    if not disable_iomp:
        logger.info("Attempting to use Intel OpenMP")
        if _setup_lib_preload('iomp5'):
            logger.info("Successfully configured Intel OpenMP")
            
            # Configure KMP settings
            if set_kmp_affinity:
                _configure_environment_var(
                    'KMP_AFFINITY',
                    'granularity=fine,compact,1,0',
                    logger
                )
            _configure_environment_var('KMP_BLOCKTIME', '1', logger)
        else:
            logger.warning(
                f"{msg_lib_notfound} Intel OpenMP. "
                f"You can install it with: conda install mkl"
            )

# Compatibility wrappers for backward compatibility
def add_lib_preload(self, lib_type: str) -> bool:
    return _setup_lib_preload(lib_type)


def is_numactl_available(self) -> bool:
    return _check_numactl_availability()


def set_env(self, env_name: str, env_value: str) -> None:
    _configure_environment_var(env_name, env_value, self.logger)


def set_memory_allocator(self, enable_tcmalloc: bool = True, enable_jemalloc: bool = False, use_default_allocator: bool = False) -> None:
    setup_memory_allocator(
        logger=self.logger,
        enable_tcmalloc=enable_tcmalloc,
        enable_jemalloc=enable_jemalloc,
        use_default=use_default_allocator,
        msg_lib_notfound=self.msg_lib_notfound
    )


def set_multi_thread_and_allocator(self, ncores_per_instance: int, disable_iomp: bool = False, 
                                   set_kmp_affinity: bool = True, enable_tcmalloc: bool = True, 
                                   enable_jemalloc: bool = False, use_default_allocator: bool = False) -> None:
    setup_multi_threading(
        logger=self.logger,
        ncores_per_instance=ncores_per_instance,
        disable_iomp=disable_iomp,
        set_kmp_affinity=set_kmp_affinity,
        enable_tcmalloc=enable_tcmalloc,
        enable_jemalloc=enable_jemalloc,
        use_default_allocator=use_default_allocator,
        msg_lib_notfound=self.msg_lib_notfound
    )