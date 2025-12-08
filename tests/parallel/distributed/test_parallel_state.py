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

from mindiesd.parallel.distributed.parallel_state import MeshDim, ParallelState, PARALLEL_STATE
from mindiesd.parallel.config.config import ParallelConfig


class TestMeshDim(unittest.TestCase):
    def test_mesh_dim_constants(self):
        """Test MeshDim class constants"""
        # Test that all expected constants are defined
        self.assertEqual(MeshDim.world, "world")
        self.assertEqual(MeshDim.dp, "dp")
        self.assertEqual(MeshDim.sp, "sp")
        self.assertEqual(MeshDim.ring, "ring")
        self.assertEqual(MeshDim.tp, "tp")
        self.assertEqual(MeshDim.pp, "pp")
        self.assertEqual(MeshDim.ep, "ep")
        self.assertEqual(MeshDim.vae, "vae")
    
    def test_mesh_dim_types(self):
        """Test MeshDim constants are strings"""
        for attr in dir(MeshDim):
            if not attr.startswith("_"):
                self.assertIsInstance(getattr(MeshDim, attr), str)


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
                MeshDim.dp: 2,
                MeshDim.tp: 2,
                MeshDim.sp: 1,
                MeshDim.pp: 1,
                MeshDim.ep: 1,
                MeshDim.ring: 1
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
