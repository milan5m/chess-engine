"""A chess engine with alpha-beta search, written in Python."""

from .evaluation import ClassicalEvaluator, Evaluator
from .search import Searcher, SearchInfo, SearchLimits, SearchResult

__all__ = [
    "ClassicalEvaluator",
    "Evaluator",
    "Searcher",
    "SearchInfo",
    "SearchLimits",
    "SearchResult",
]

__version__ = "0.1.0"
