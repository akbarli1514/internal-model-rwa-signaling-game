"""Costly signaling game of CET1 steering under the Basel III output floor."""

from rwa_signaling.model import (
    DEFAULT_PARAMS,
    BankType,
    ModelParams,
    compression_cost,
    equity_cost,
    feasible_equity_interval,
    funding_spread,
    implied_action,
    payoff,
    rwa_reported,
)
from rwa_signaling.equilibria import (
    solve_least_cost_separating,
    solve_pooling,
)

__all__ = [
    "DEFAULT_PARAMS",
    "BankType",
    "ModelParams",
    "compression_cost",
    "equity_cost",
    "feasible_equity_interval",
    "funding_spread",
    "implied_action",
    "payoff",
    "rwa_reported",
    "solve_least_cost_separating",
    "solve_pooling",
]

__version__ = "0.1.0"
