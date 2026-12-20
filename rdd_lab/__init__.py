"""rdd-lab: exact simulation of relaxed decision diagram ranking
(arXiv:2612.28741) on plain TSP with Held-Karp oracles."""

from .core import *  # noqa: F401,F403
from . import core as _core

__all__ = [name for name in dir(_core) if not name.startswith("_")]
__version__ = "0.1.0"
