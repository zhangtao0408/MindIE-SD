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
from mindiesd.parallel.distributed.runtime_state import (
    RuntimeState, 
    is_runtime_state_initialized, 
    initialize_runtime_state, 
    get_parallel_config, 
    RUNTIME_STATE
)
from mindiesd.parallel.config.config import ParallelConfig


class TestRuntimeState(unittest.TestCase):
    def setUp(self):
        # Create a simple ParallelConfig for testing
        self.parallel_config = ParallelConfig(
            dp_degree=2,
            tp_degree=2,
            sp_degree=1,
            pp_degree=1
        )
    
    def tearDown(self):
        # Reset the global state after each test
        global RUNTIME_STATE
        RUNTIME_STATE = None
    
    def test_runtime_state_init(self):
        """Test RuntimeState initialization"""
        # Initialize RuntimeState
        runtime_state = RuntimeState(self.parallel_config)
        
        # Check that it holds the parallel config
        self.assertEqual(runtime_state.parallel_config, self.parallel_config)
    
    def test_initial_state(self):
        """Test initial state of RUNTIME_STATE"""
        # Check that RUNTIME_STATE is initially None
        self.assertIsNone(RUNTIME_STATE)
        
        # Check that is_runtime_state_initialized returns False
        self.assertFalse(is_runtime_state_initialized())
    
    def test_initialize_runtime_state(self):
        """Test initialize_runtime_state function"""
        # Initialize runtime state
        initialize_runtime_state(self.parallel_config)
        
        # Check that it's now initialized
        self.assertTrue(is_runtime_state_initialized())
        
        # Check that the global state is set
        global RUNTIME_STATE
        self.assertIsInstance(RUNTIME_STATE, RuntimeState)
        self.assertEqual(RUNTIME_STATE.parallel_config, self.parallel_config)
    
    def test_get_parallel_config(self):
        """Test get_parallel_config function"""
        # Initialize runtime state
        initialize_runtime_state(self.parallel_config)
        
        # Get the parallel config
        retrieved_config = get_parallel_config()
        
        # Check that it's the same as the original
        self.assertEqual(retrieved_config, self.parallel_config)
    
    def test_multiple_initialization(self):
        """Test multiple calls to initialize_runtime_state"""
        # First initialization
        initialize_runtime_state(self.parallel_config)
        
        # Get the initial instance
        first_instance = RUNTIME_STATE
        
        # Second initialization with different config
        different_config = ParallelConfig(
            dp_degree=4,
            tp_degree=1,
            sp_degree=1,
            pp_degree=1
        )
        initialize_runtime_state(different_config)
        
        # Check that the instance is the same (should not reinitialize)
        self.assertEqual(RUNTIME_STATE, first_instance)
        
        # Check that the config is still the original one
        self.assertEqual(RUNTIME_STATE.parallel_config, self.parallel_config)
    
    def test_get_parallel_config_before_initialization(self):
        """Test get_parallel_config before initialization"""
        # This should raise an AttributeError since RUNTIME_STATE is None
        with self.assertRaises(AttributeError):
            get_parallel_config()


if __name__ == "__main__":
    unittest.main()
