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
from unittest.mock import patch, MagicMock
import torch

from mindiesd.parallel.distributed.parallel_state import ParallelDim, ParallelState, PARALLEL_STATE
from mindiesd.parallel.config.config import ParallelConfig


class TestMeshDim(unittest.TestCase):
    def test_mesh_dim_constants(self):
        """Test MeshDim class TestParallelDim(unittest.TestCase):
    def test_parallel_dim_constants(self):
        """Test ParallelDim class constants"""
        self.assertEqual(ParallelDim.WORLD, "world")
        self.assertEqual(ParallelDim.DATA, "dp")
        self.assertEqual(ParallelDim.SEQUENCE, "sp")
        self.assertEqual(ParallelDim.RING, "ring")
        self.assertEqual(ParallelDim.TENSOR, "tp")
        self.assertEqual(ParallelDim.PIPELINE, "pp")
        self.assertEqual(ParallelDim.EXPERT, "ep")
        self.assertEqual(ParallelDim.VAE, "vae")

    def test_parallel_dim_types(self):
        """Test ParallelDim constants are strings"""
        for attr in dir(ParallelDim):
            if not attr.startswith("_"):
                self.assertIsInstance(getattr(ParallelDim, attr), str)


class TestParallelState(unittest.TestCase):
    def setUp(self):
        # Create a simple ParallelConfig for testing
        self.parallel_config = ParallelConfig(
            dp_degree=1,
            tp_degree=1,
            sp_degree=1,
            pp_degree=1,
            ep_degree=1,
            vae_degree=1
        )
        
        # Create a mock launcher
        self.mock_launcher = MagicMock()
        self.mock_launcher.get_world_size.return_value = 1
        self.mock_launcher.get_local_rank.return_value = 0
    
    @patch('mindiesd.parallel.distributed.parallel_state.version.parse')
    @patch('mindiesd.parallel.distributed.parallel_state.init_device_mesh')
    def test_parallel_state_init(self, mock_init_device_mesh, mock_version_parse):
        """Test ParallelState initialization"""
        # Mock version check to use manual mesh building
        mock_version_parse.return_value = mock_version_parse.return_value.__lt__(mock_version_parse.return_value)
        
        # Mock manual mesh building
        with patch.object(ParallelState, 'build_manual_mesh', return_value=MagicMock()) as mock_build_manual_mesh:
            # Initialize ParallelState
            parallel_state = ParallelState(self.parallel_config, self.mock_launcher)
            
            # Check that build_manual_mesh was called
            mock_build_manual_mesh.assert_called_once()
            
            # Check basic attributes
            self.assertEqual(parallel_state.parallel_config, self.parallel_config)
            self.assertEqual(parallel_state.world_size, 1)
            self.assertEqual(parallel_state.local_rank, 0)
            self.assertEqual(parallel_state.device_type, "npu")
    
    @patch('mindiesd.parallel.distributed.parallel_state.version.parse')
    @patch('mindiesd.parallel.distributed.parallel_state.init_device_mesh')
    def test_parallel_state_mesh_dimensions(self, mock_init_device_mesh, mock_version_parse):
        """Test ParallelState with different mesh dimensions"""
        # Mock version check to use manual mesh building
        mock_version_parse.return_value = mock_version_parse.return_value.__lt__(mock_version_parse.return_value)
        
        # Create a ParallelConfig with non-trivial parallel degrees
        custom_config = ParallelConfig(
            dp_degree=2,
            tp_degree=2,
            sp_degree=1,
            pp_degree=1,
            ep_degree=1,
            vae_degree=1
        )
        
        # Mock manual mesh building
        with patch.object(ParallelState, 'build_manual_mesh', return_value=MagicMock()) as mock_build_manual_mesh:
            # Initialize ParallelState
            parallel_state = ParallelState(custom_config, self.mock_launcher)
            
            # Check parallel degrees dictionary
            expected_degrees = {
                ParallelDim.DATA: 2,
                ParallelDim.TENSOR: 2,
                ParallelDim.SEQUENCE: 1,
                ParallelDim.PIPELINE: 1,
                ParallelDim.EXPERT: 1,
                ParallelDim.RING: 1
            }
            self.assertEqual(parallel_state.parallel_degrees, expected_degrees)
    
    def test_parallel_state_global_variable(self):
        """Test PARALLEL_STATE global variable"""
        # Check that PARALLEL_STATE is initially None
        self.assertIsNone(PARALLEL_STATE)
    
    @patch('mindiesd.parallel.distributed.parallel_state.version.parse')
    @patch('mindiesd.parallel.distributed.parallel_state.init_device_mesh')
    def test_parallel_state_validate(self, mock_init_device_mesh, mock_version_parse):
        """Test ParallelState validation"""
        # Mock version check to use manual mesh building
        mock_version_parse.return_value = mock_version_parse.return_value.__lt__(mock_version_parse.return_value)
        
        # Mock manual mesh building
        with patch.object(ParallelState, 'build_manual_mesh', return_value=MagicMock()):
            # Test with valid configuration (world_size matches product of parallel degrees)
            self.mock_launcher.get_world_size.return_value = 4
            
            custom_config = ParallelConfig(
                dp_degree=2,
                tp_degree=2,
                sp_degree=1,
                pp_degree=1,
                ep_degree=1,
                vae_degree=1
            )
            
            # This should not raise an exception
            parallel_state = ParallelState(custom_config, self.mock_launcher)
            self.assertIsInstance(parallel_state, ParallelState)


if __name__ == "__main__":
    unittest.main()
