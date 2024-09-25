import unittest
import logging
import sys
sys.path.append('../')
from mindiesd.models.registry import registry, register

logger = logging.getLogger()
logger.setLevel(logging.INFO)

@register('test_function')
def test_function():
    logger.info("test register function ok!")

class TestModelCompile(unittest.TestCase):
    def test_registry(self):
        all_function = registry.get_all()
        self.assertTrue("test_function" in all_function)
        all_function.get("test_function")()


if __name__ == '__main__':
    unittest.main()