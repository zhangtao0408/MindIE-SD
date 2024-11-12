# See the License for the specific language governing permissions and
# limitations under the License

import unittest
import logging
import sys
import torch
from unittest.mock import MagicMock

sys.path.append('../')
from mindiesd.utils import ConfigError, ModelInitError, ParametersInvalid
from mindiesd.models.stdit3 import check_init_params, check_forward_params

class TestCheckInitParams(unittest.TestCase):

    def setUp(self):
        # Mock the target function and class
        self.mock_config = MagicMock()

    @check_init_params
    def test_function(self, config):
        pass

    def test_correct_param_types(self):
        # Set up the mock config with correct types
        self.mock_config.input_size = (1, 2)
        self.mock_config.in_channels = 3
        self.mock_config.caption_channels = 4
        self.mock_config.enable_flash_attn = True
        self.mock_config.enable_sequence_parallelism = False
        self.mock_config.use_cache = True
        self.mock_config.cache_interval = 5
        self.mock_config.cache_start = 6
        self.mock_config.num_cache_layer = 7
        self.mock_config.cache_start_steps = 8

        # Call the decorated function

        self.test_function(self, self.mock_config)

        # Assert that the original function was called
        self.mock_func.assert_called_once()

    def test_incorrect_param_types(self):
        # Set up the mock config with incorrect types
        self.mock_config.input_size = [1, 2]  # Should be tuple
        self.mock_config.in_channels = '3'  # Should be int
        self.mock_config.caption_channels = '4'  # Should be int
        self.mock_config.enable_flash_attn = 'True'  # Should be bool
        self.mock_config.enable_sequence_parallelism = 'False'  # Should be bool
        self.mock_config.use_cache = 'True'  # Should be bool
        self.mock_config.cache_interval = '5'  # Should be int
        self.mock_config.cache_start = '6'  # Should be int
        self.mock_config.num_cache_layer = '7'  # Should be int
        self.mock_config.cache_start_steps = '8'  # Should be int

        # Call the decorated function and assert it raises TypeError
        with self.assertRaises(ModelInitError):
            self.test_function(self, self.mock_config)

    def test_wrong_int_params(self):
        # Set up the mock config with negative int values
        self.mock_config.input_size = (1, 2)
        self.mock_config.in_channels = -3
        self.mock_config.caption_channels = -4
        self.mock_config.enable_flash_attn = True
        self.mock_config.enable_sequence_parallelism = False
        self.mock_config.use_cache = True
        self.mock_config.cache_interval = -5
        self.mock_config.cache_start = 0
        self.mock_config.num_cache_layer = -7
        self.mock_config.cache_start_steps = -8

        # Call the decorated function and assert it raises ModelInitError
        with self.assertRaises(ModelInitError):
            self.test_function(self, self.mock_config)

class TestCheckForwardParams(unittest.TestCase):

    @check_forward_params
    def test_function(self, x, timestep, y, mask=None, x_mask=None, fps=None, height=None, width=None, t_idx=0):
        pass

    def test_valid_parameters(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        try:
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)
        except ParametersInvalid:
            self.fail("ParametersInvalid raised unexpectedly!")

    def test_invalid_x_dimension(self):
        x = torch.randn(1, 2, 3, 4)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_timestep_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1, 2)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_y_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_mask_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2, 3)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_x_mask_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2, 3)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_height_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1, 2)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_width_dimension(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1, 2)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_fps_type(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = "30"
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = 0

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

    def test_invalid_t_idx_type(self):
        x = torch.randn(1, 2, 3, 4, 5)
        timestep = torch.randn(1)
        y = torch.randn(1, 2, 3, 4)
        mask = torch.randn(1, 2)
        x_mask = torch.randn(1, 2)
        fps = 30
        height = torch.randn(1)
        width = torch.randn(1)
        t_idx = "0"

        with self.assertRaises(ParametersInvalid):
            self.test_function(x, timestep, y, mask, x_mask, fps, height, width, t_idx)

if __name__ == '__main__':
    unittest.main()