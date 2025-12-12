#!/usr/bin/env python
import unittest
import torch
from unittest.mock import patch, MagicMock
from packaging.version import Version

from mindiesd.utils import register_ops

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from mindiesd.compilation import MindieSDBackend


class TestRegisterOps(unittest.TestCase):
    
    def setUp(self):
        self.torch_version = Version(torch.__version__.split("+")[0])
        self.skip_compilation = self.torch_version < Version("2.8.0")
    
    def test_check_mindie_operator_exists_existing(self):
        result = register_ops.check_mindie_operator_exists("rope_mindie_sd")
        self.assertTrue(result)
    
    def test_check_mindie_operator_exists_nonexistent(self):
        result = register_ops.check_mindie_operator_exists("nonexistent_operator_mindie_sd")
        self.assertFalse(result)
    
    def test_register_mindie_fake_op_decorator(self):
        @register_ops.register_mindie_fake_op("rope_mindie_sd")
        def test_fake_func(x, cos, sin, mode):
            return torch.empty_like(x)
        
        self.assertIsInstance(test_fake_func, callable)
    
    def test_register_mindie_fake_op_nonexistent_op(self):
        with self.assertRaises(RuntimeError):
            @register_ops.register_mindie_fake_op("nonexistent_operator_mindie_sd")
            def test_fake_func(x):
                return torch.empty_like(x)
    
    @patch('torch.__version__', return_value='2.1.0')
    def test_pytorch_21_compatibility(self, mock_version):
        with patch('torch.library.Library') as mock_library:
            mock_lib_instance = MagicMock()
            mock_library.return_value = mock_lib_instance
            
            import importlib
            importlib.reload(register_ops)
            
            mock_library.assert_called_once_with("mindie", "IMPL")
    
    @patch('torch.__version__', return_value='2.2.0')
    def test_pytorch_22_plus_compatibility_register_fake(self, mock_version):
        with patch('torch.library.register_fake') as mock_register_fake:
            import importlib
            importlib.reload(register_ops)
            
            decorator = register_ops._compatible_register_fake("test_op")
            self.assertIsNotNone(decorator)
    
    @patch('torch.__version__', return_value='2.2.0')
    def test_pytorch_22_plus_compatibility_impl_abstract(self, mock_version):
        with patch('torch.library.register_fake', side_effect=ImportError):
            with patch('torch.library.impl_abstract') as mock_impl_abstract:
                import importlib
                importlib.reload(register_ops)
                
                decorator = register_ops._compatible_register_fake("test_op")
                self.assertIsNotNone(decorator)
    
    def test_compatible_register_fake_decorator(self):
        def test_fake(x):
            return torch.empty_like(x)
        
        decorator = register_ops._compatible_register_fake("rope_mindie_sd")
        decorated_func = decorator(test_fake)
        
        self.assertIsInstance(decorated_func, callable)
        self.assertEqual(decorated_func.__name__, "test_fake")
    
    def test_compatible_register_fake_wrapper(self):
        x = torch.randn(2, 4)
        
        def test_fake(x):
            self.assertEqual(x.device.type, "meta")
            return torch.empty_like(x)
        
        decorator = register_ops._compatible_register_fake("rope_mindie_sd")
        decorated_func = decorator(test_fake)
        
        if torch.__version__.startswith("2.1"):
            decorated_func(x)
        else:
            pass


if __name__ == '__main__':
    unittest.main()