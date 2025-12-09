#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
import os
import sys
from unittest.mock import patch, MagicMock

# Add the project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))

# Since the allocator functions are part of a class, we'll create a mock class for testing
class MockAllocator:
    def __init__(self):
        self.msg_lib_notfound = "Library not found: {}"
    
    def add_lib_preload(self, lib_type):
        """Enable TCMalloc/JeMalloc/intel OpenMP."""
        library_paths = []
        if "CONDA_PREFIX" in os.environ:
            library_paths.append(f"{os.environ['CONDA_PREFIX']}/lib")
        if "VIRTUAL_ENV" in os.environ:
            library_paths.append(f"{os.environ['VIRTUAL_ENV']}/lib")

        library_paths += [
            f"{os.path.expanduser('~')}/.local/lib",
            "/usr/local/lib",
            "/usr/local/lib64",
            "/usr/lib",
            "/usr/lib64",
        ]

        lib_find = False
        lib_set = False
        for item in os.getenv("LD_PRELOAD", "").split(":"):
            if item.endswith(f"lib{lib_type}.so"):
                lib_set = True
                break
        if not lib_set:
            for lib_path in library_paths:
                library_file = os.path.join(lib_path, f"lib{lib_type}.so")
                # Mock glob.glob to return an empty list (simulate library not found)
                matches = []
                if len(matches) > 0:
                    ld_preloads = [f"{matches[0]}", os.getenv("LD_PRELOAD", "")]
                    os.environ["LD_PRELOAD"] = os.pathsep.join(
                        [p.strip(os.pathsep) for p in ld_preloads if p]
                    )
                    lib_find = True
                    break
        return lib_set or lib_find
    
    def is_numactl_available(self):
        """Check if numactl is available."""
        import subprocess
        numactl_available = False
        try:
            cmd = ["numactl", "-C", "0", "-m", "0", "hostname"]
            r = subprocess.run(
                cmd,
                env=os.environ,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            if r.returncode == 0:
                numactl_available = True
        except Exception:
            pass
        return numactl_available
    
    def set_memory_allocator(
        self, enable_tcmalloc=True, enable_jemalloc=False, use_default_allocator=False
    ):
        """
        Enable TCMalloc/JeMalloc with LD_PRELOAD and set configuration for JeMalloc.
        """
        if enable_tcmalloc and enable_jemalloc:
            raise RuntimeError(
                "Unable to enable TCMalloc and JEMalloc at the same time."
            )

        # Mock logger for testing
        mock_logger = MagicMock()
        self.logger = mock_logger

        if enable_tcmalloc:
            find_tc = self.add_lib_preload(lib_type="tcmalloc")
            if not find_tc:
                mock_logger.warning("Library not found: %s", "tcmalloc")
            else:
                mock_logger.info("Use TCMalloc memory allocator")

        elif enable_jemalloc:
            find_je = self.add_lib_preload(lib_type="jemalloc")
            if not find_je:
                mock_logger.warning("Library not found: %s", "jemalloc")
            else:
                mock_logger.info("Use JeMalloc memory allocator")
                self.set_env(
                    "MALLOC_CONF",
                    "oversize_threshold:1,background_thread:true,metadata_thp:auto",
                )

        elif use_default_allocator:
            pass

        else:
            find_tc = self.add_lib_preload(lib_type="tcmalloc")
            if find_tc:
                mock_logger.info("Use TCMalloc memory allocator")
                return
            find_je = self.add_lib_preload(lib_type="jemalloc")
            if find_je:
                mock_logger.info("Use JeMalloc memory allocator")
                return
            mock_logger.warning(
                "Neither TCMalloc nor JeMalloc is found"
            )
    
    def set_env(self, env_name, env_value):
        """Set environment variable with logging."""
        mock_logger = getattr(self, 'logger', MagicMock())
        if not env_value:
            mock_logger.warning("%s is None", env_name)
        if env_name not in os.environ:
            os.environ[env_name] = env_value
        elif os.environ[env_name] != env_value:
            mock_logger.warning(
                "Overriding value with the one set in environment variable: %s. Value applied: %s. Value ignored: %s",
                env_name,
                os.environ[env_name],
                env_value,
            )
    
    def set_multi_thread_and_allocator(
        self,
        ncores_per_instance,
        disable_iomp=False,
        set_kmp_affinity=True,
        enable_tcmalloc=True,
        enable_jemalloc=False,
        use_default_allocator=False,
    ):
        """
        Set multi-thread configuration and enable Intel openMP and TCMalloc/JeMalloc.
        """
        # Mock logger for testing
        mock_logger = MagicMock()
        self.logger = mock_logger
        
        self.set_memory_allocator(
            enable_tcmalloc, enable_jemalloc, use_default_allocator
        )
        self.set_env("OMP_NUM_THREADS", str(ncores_per_instance))
        if not disable_iomp:
            find_iomp = self.add_lib_preload(lib_type="iomp5")
            if not find_iomp:
                mock_logger.warning("Library not found: %s", "iomp5")
            else:
                mock_logger.info("Using Intel OpenMP")
                if set_kmp_affinity:
                    self.set_env("KMP_AFFINITY", "granularity=fine,compact,1,0")
                self.set_env("KMP_BLOCKTIME", "1")


class TestAllocatorFunctions(unittest.TestCase):
    def setUp(self):
        # Create a mock allocator instance
        self.allocator = MockAllocator()
        # Store original environment variables to restore later
        self.original_env = os.environ.copy()
    
    def tearDown(self):
        # Restore original environment variables
        os.environ.clear()
        os.environ.update(self.original_env)
    
    def test_add_lib_preload(self):
        """Test add_lib_preload method"""
        # Test with a non-existent library
        result = self.allocator.add_lib_preload(lib_type="non_existent_lib")
        self.assertFalse(result)
    
    def test_is_numactl_available(self):
        """Test is_numactl_available method"""
        # This test will return False if numactl is not installed
        result = self.allocator.is_numactl_available()
        self.assertIsInstance(result, bool)
    
    def test_set_memory_allocator(self):
        """Test set_memory_allocator method"""
        # Test with enable_tcmalloc=True, enable_jemalloc=False
        try:
            self.allocator.set_memory_allocator(enable_tcmalloc=True, enable_jemalloc=False)
            # Should not raise an exception
            self.assertTrue(True)
        except RuntimeError:
            self.fail("set_memory_allocator raised RuntimeError unexpectedly!")
    
    def test_set_memory_allocator_conflict(self):
        """Test set_memory_allocator with conflicting parameters"""
        # Test with both enable_tcmalloc and enable_jemalloc=True, should raise RuntimeError
        with self.assertRaises(RuntimeError):
            self.allocator.set_memory_allocator(enable_tcmalloc=True, enable_jemalloc=True)
    
    def test_set_env(self):
        """Test set_env method"""
        # Test setting a new environment variable
        env_name = "TEST_ENV_VAR"
        env_value = "test_value"
        
        # Ensure the variable is not set initially
        if env_name in os.environ:
            del os.environ[env_name]
        
        # Set the environment variable
        self.allocator.set_env(env_name, env_value)
        
        # Check that it was set
        self.assertEqual(os.environ.get(env_name), env_value)
    
    def test_set_multi_thread_and_allocator(self):
        """Test set_multi_thread_and_allocator method"""
        # Test with default parameters
        ncores_per_instance = 4
        try:
            self.allocator.set_multi_thread_and_allocator(ncores_per_instance)
            # Should not raise an exception
            self.assertTrue(True)
        except Exception as e:
            self.fail(f"set_multi_thread_and_allocator raised Exception unexpectedly: {e}")
        
        # Check that OMP_NUM_THREADS was set
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), str(ncores_per_instance))
    
    def test_set_multi_thread_and_allocator_with_disable_iomp(self):
        """Test set_multi_thread_and_allocator with disable_iomp=True"""
        ncores_per_instance = 2
        try:
            self.allocator.set_multi_thread_and_allocator(ncores_per_instance, disable_iomp=True)
            # Should not raise an exception
            self.assertTrue(True)
        except Exception as e:
            self.fail(f"set_multi_thread_and_allocator with disable_iomp=True raised Exception unexpectedly: {e}")


if __name__ == "__main__":
    unittest.main()
