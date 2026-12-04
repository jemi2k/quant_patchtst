"""Offline event-driven simulation of linear futures."""

from .config import BacktestConfig, Contract, Threshold
from .engine import Backtester
from .market import MarketData
from .research import ResearchMonth

__all__ = [
    "BacktestConfig",
    "Backtester",
    "Contract",
    "MarketData",
    "ResearchMonth",
    "Threshold",
]
