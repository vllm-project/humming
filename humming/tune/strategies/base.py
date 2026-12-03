from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar

from humming.config import MmaType
from humming.tune.candidate import TuningProblem


class Strategy(ABC):
    name: ClassVar[str]
    backend: ClassVar[MmaType]

    @abstractmethod
    def is_applicable(self, problem: TuningProblem) -> bool:
        raise NotImplementedError

    @abstractmethod
    def propose(self, problem: TuningProblem) -> Iterable[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def refine(self, problem: TuningProblem, config: dict[str, Any]) -> Iterable[dict[str, Any]]:
        raise NotImplementedError
