#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import unittest
from unittest.mock import patch, MagicMock
import torch

from mindiesd.parallel.launcher.launch import launch


class TestLaunch(unittest.TestCase):
    def setUp(self):
        # Create mock objects for testing
        self.mock_model = MagicMock()
        self.mock_optimizer = MagicMock()
        self.mock_data_loader = MagicMock()
        self.mock_parallel_config = MagicMock()
        self.mock_parallel_policy = MagicMock()
    
    @patch('mindiesd.parallel.launcher.launch.Booster')
    @patch('mindiesd.parallel.launcher.launch.torchrun')
    def test_launch_basic(self, mock_torchrun, mock_booster_class):
        """Test basic launch function call"""
        # Mock booster object
        mock_booster = MagicMock()
        mock_booster_class.return_value = mock_booster
        
        # Call launch
        launch(
            self.mock_model,
            self.mock_optimizer,
            self.mock_data_loader,
            self.mock_parallel_config,
            self.mock_parallel_policy
        )
        
        # Check that Booster was instantiated
        mock_booster_class.assert_called_once()
        
        # Check that booster.boost was called
        mock_booster.boost.assert_called_once()
    
    @patch('mindiesd.parallel.launcher.launch.Booster')
    @patch('mindiesd.parallel.launcher.launch.torchrun')
    def test_launch_with_custom_args(self, mock_torchrun, mock_booster_class):
        """Test launch with custom arguments"""
        # Mock booster object
        mock_booster = MagicMock()
        mock_booster_class.return_value = mock_booster
        
        # Call launch with custom args
        custom_args = {
            'num_epochs': 10,
            'learning_rate': 0.001,
            'batch_size': 32
        }
        
        launch(
            self.mock_model,
            self.mock_optimizer,
            self.mock_data_loader,
            self.mock_parallel_config,
            self.mock_parallel_policy,
            **custom_args
        )
        
        # Check that Booster was instantiated
        mock_booster_class.assert_called_once()
        
        # Check that booster.boost was called
        mock_booster.boost.assert_called_once()
    
    @patch('mindiesd.parallel.launcher.launch.Booster')
    @patch('mindiesd.parallel.launcher.launch.torchrun')
    def test_launch_with_different_models(self, mock_torchrun, mock_booster_class):
        """Test launch with different model types"""
        # Mock booster object
        mock_booster = MagicMock()
        mock_booster_class.return_value = mock_booster
        
        # Create different model types
        models = [
            MagicMock(),
            torch.nn.Linear(100, 100),
            torch.nn.Sequential(
                torch.nn.Linear(100, 200),
                torch.nn.ReLU(),
                torch.nn.Linear(200, 100)
            )
        ]
        
        for model in models:
            with self.subTest(model=model):
                # Call launch with current model
                launch(
                    model,
                    self.mock_optimizer,
                    self.mock_data_loader,
                    self.mock_parallel_config,
                    self.mock_parallel_policy
                )
                
                # Check that Booster was instantiated
                mock_booster_class.assert_called()
                
        # Check that booster.boost was called for each model
        self.assertEqual(mock_booster.boost.call_count, len(models))


if __name__ == "__main__":
    unittest.main()