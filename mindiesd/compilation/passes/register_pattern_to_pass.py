from abc import ABC, abstractmethod
from .pattern_match_pass import PatternMatchPass


class PatternBase(ABC):
    @staticmethod
    @abstractmethod
    def inputs():
        raise NotImplementedError(
            f"Pass must implement the 'pattern' method!"
        )

    @staticmethod
    @abstractmethod
    def pattern(*args, **kwargs):
        raise NotImplementedError(
            f"Pass must implement the 'pattern' method!"
        )

    @staticmethod
    @abstractmethod
    def replacement(*args, **kwargs):
        raise NotImplementedError(
            f"Pass must implement the 'replacement' method!"
        )


patterns = PatternMatchPass()

def register_pattern_to_pass(cls : PatternBase):
    name = cls.__name__
    patterns.register_pattern(name, cls.pattern, cls.replacement, cls.inputs())