"""Two-type costly signaling model of CET1 steering.

A bank privately knows whether its credit portfolio is Safe or Risky. Both
types must reach a market CET1 target. They can get there by building genuine
equity or by compressing internal-model (IRB) risk-weighted assets. The Basel
III output floor bounds how far reported RWA can fall below the standardised
measure. Investors observe the reported CET1 ratio and the equity/disclosure
mix, form a posterior that the bank is Safe, and price the funding spread.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Iterable

import numpy as np


class BankType(str, Enum):
    SAFE = "Safe"
    RISKY = "Risky"


TYPES: tuple[BankType, BankType] = (BankType.SAFE, BankType.RISKY)


@dataclass(frozen=True)
class ModelParams:
    """Stylised calibration in index units with standardised RWA = 100."""

    rwa_std: float = 100.0
    capital_0: float = 7.0
    cet1_target: float = 0.15
    d_max: float = 0.55
    prior_safe: float = 0.55
    funding_base: float = 90.0
    spread_safe: float = 0.012
    spread_risky: float = 0.019
    # Equity cost: kappa * e + 0.5 * psi * e^2. Raising genuine equity is
    # cheaper for the Safe bank (single-crossing).
    kappa_safe: float = 0.050
    kappa_risky: float = 0.160
    psi_safe: float = 0.010
    psi_risky: float = 0.026
    # Compression cost: 0.5 * eta * d^2 + q * phi * d^2 + 0.5 * tau * d^2.
    # phi * d^2 is the audit/re-rating penalty F(d, type).
    eta_safe: float = 1.60
    eta_risky: float = 0.22
    phi_safe: float = 2.80
    phi_risky: float = 6.50
    tau_safe: float = 1.20
    tau_risky: float = 1.50
    rwa_true_safe: float = 100.0
    rwa_true_risky: float = 120.0
    alpha: float = 0.725
    audit_q: float = 0.25

    def with_updates(self, **kwargs: float) -> "ModelParams":
        return replace(self, **kwargs)

    def kappa(self, bank_type: BankType) -> float:
        return self.kappa_safe if bank_type is BankType.SAFE else self.kappa_risky

    def psi(self, bank_type: BankType) -> float:
        return self.psi_safe if bank_type is BankType.SAFE else self.psi_risky

    def eta(self, bank_type: BankType) -> float:
        return self.eta_safe if bank_type is BankType.SAFE else self.eta_risky

    def phi(self, bank_type: BankType) -> float:
        return self.phi_safe if bank_type is BankType.SAFE else self.phi_risky

    def tau(self, bank_type: BankType) -> float:
        return self.tau_safe if bank_type is BankType.SAFE else self.tau_risky

    def rwa_true(self, bank_type: BankType) -> float:
        return self.rwa_true_safe if bank_type is BankType.SAFE else self.rwa_true_risky


DEFAULT_PARAMS = ModelParams()


def rwa_irb(d: float, params: ModelParams = DEFAULT_PARAMS) -> float:
    """IRB RWA after compression fraction d."""
    _check_compression(d, params)
    return params.rwa_std * (1.0 - d)


def rwa_reported(
    d: float,
    alpha: float | None = None,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """Basel III output-floor RWA: max(RWA_IRB, alpha * RWA_STD)."""
    alpha = params.alpha if alpha is None else alpha
    _check_alpha(alpha)
    return max(rwa_irb(d, params), alpha * params.rwa_std)


def effective_compression_cap(alpha: float, params: ModelParams = DEFAULT_PARAMS) -> float:
    """Largest compression that still moves reported RWA."""
    _check_alpha(alpha)
    return min(params.d_max, max(0.0, 1.0 - alpha))


def cet1_reported(equity: float, d: float, params: ModelParams = DEFAULT_PARAMS) -> float:
    capital = params.capital_0 + equity
    return capital / rwa_reported(d, params.alpha, params)


def cet1_true(equity: float, bank_type: BankType, params: ModelParams = DEFAULT_PARAMS) -> float:
    capital = params.capital_0 + equity
    return capital / params.rwa_true(bank_type)


def cet1_gap(
    equity: float,
    d: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
) -> float:
    """Reported CET1 minus true CET1. Positive means the ratio is flattered."""
    return cet1_reported(equity, d, params) - cet1_true(equity, bank_type, params)


def equity_cost(equity: float, bank_type: BankType, params: ModelParams = DEFAULT_PARAMS) -> float:
    if equity < -1e-12:
        raise ValueError("Equity building cannot be negative.")
    equity = max(0.0, equity)
    return params.kappa(bank_type) * equity + 0.5 * params.psi(bank_type) * equity**2


def marginal_equity_cost(
    equity: float, bank_type: BankType, params: ModelParams = DEFAULT_PARAMS
) -> float:
    return params.kappa(bank_type) + params.psi(bank_type) * max(0.0, equity)


def audit_penalty(d: float, bank_type: BankType, params: ModelParams = DEFAULT_PARAMS) -> float:
    """F(d, type) = phi_type * d^2. Expected penalty is q * F."""
    _check_compression(d, params)
    return params.phi(bank_type) * d**2


def compression_cost(
    d: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    audit_q: float | None = None,
) -> float:
    """Model-optimisation cost, expected audit penalty, and model-risk tail cost."""
    _check_compression(d, params)
    q = params.audit_q if audit_q is None else audit_q
    if q < -1e-12:
        raise ValueError("Audit probability q must be non-negative.")
    d = max(0.0, d)
    operational = 0.5 * params.eta(bank_type) * d**2
    expected_audit = q * audit_penalty(d, bank_type, params)
    tail = 0.5 * params.tau(bank_type) * d**2
    return operational + expected_audit + tail


def marginal_compression_cost(
    d: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    audit_q: float | None = None,
) -> float:
    q = params.audit_q if audit_q is None else audit_q
    d = max(0.0, d)
    return (params.eta(bank_type) + 2.0 * q * params.phi(bank_type) + params.tau(bank_type)) * d


def feasible_equity_interval(
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
) -> tuple[float, float]:
    """Equity range that hits the CET1 target exactly, given the output floor.

    The lower end is pinned by the tightest reported RWA the floor (or d_max)
    allows. The upper end is the equity needed with no compression.
    """
    alpha = params.alpha if alpha is None else alpha
    _check_alpha(alpha)
    rwa_min = max(alpha, 1.0 - params.d_max) * params.rwa_std
    e_min = max(0.0, params.cet1_target * rwa_min - params.capital_0)
    e_max = params.cet1_target * params.rwa_std - params.capital_0
    if e_min > e_max + 1e-12:
        raise ValueError("CET1 target is infeasible under the current floor and d_max.")
    return float(e_min), float(e_max)


def implied_action(
    equity: float,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
) -> tuple[float, float, float]:
    """Map equity e to the compression d and reported RWA that hit the CET1 target.

    Returns (d, rwa_reported, cet1_reported). The bank does not compress past
    the point where the floor binds, because extra model compression is costly
    and does not raise reported CET1.
    """
    alpha = params.alpha if alpha is None else alpha
    e_min, e_max = feasible_equity_interval(params, alpha)
    if equity < e_min - 1e-9 or equity > e_max + 1e-9:
        raise ValueError(
            f"Equity {equity:.6f} is outside the feasible interval [{e_min:.6f}, {e_max:.6f}]."
        )
    equity = min(max(equity, e_min), e_max)
    rwa_needed = (params.capital_0 + equity) / params.cet1_target
    rwa_floor = max(alpha, 1.0 - params.d_max) * params.rwa_std
    rwa_rep = min(max(rwa_needed, rwa_floor), params.rwa_std)
    d = max(0.0, 1.0 - rwa_rep / params.rwa_std)
    cet1 = (params.capital_0 + equity) / rwa_rep
    return float(d), float(rwa_rep), float(cet1)


def total_resource_cost(
    equity: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
) -> float:
    d, _, _ = implied_action(equity, params, alpha)
    return equity_cost(equity, bank_type, params) + compression_cost(
        d, bank_type, params, audit_q
    )


def funding_spread(mu_safe: float, params: ModelParams = DEFAULT_PARAMS) -> float:
    """Investor funding spread. Higher posterior on Safe lowers the spread."""
    if not 0.0 - 1e-12 <= mu_safe <= 1.0 + 1e-12:
        raise ValueError("Belief mu must lie in [0, 1].")
    mu = min(max(mu_safe, 0.0), 1.0)
    return params.spread_risky - (params.spread_risky - params.spread_safe) * mu


def payoff(
    equity: float,
    bank_type: BankType,
    mu_safe: float,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
) -> float:
    """Bank payoff: minus resource cost of the CET1 mix, minus funding cost."""
    cost = total_resource_cost(equity, bank_type, params, alpha, audit_q)
    return -cost - funding_spread(mu_safe, params) * params.funding_base


def net_signal_marginal_cost(
    equity: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
    eps: float = 1e-6,
) -> float:
    """Numerical derivative of resource cost with respect to the equity signal."""
    e_min, e_max = feasible_equity_interval(params, alpha)
    lo = max(e_min, equity - eps)
    hi = min(e_max, equity + eps)
    if hi <= lo:
        raise ValueError("Cannot evaluate marginal cost at the boundary with this step.")
    c_hi = total_resource_cost(hi, bank_type, params, alpha, audit_q)
    c_lo = total_resource_cost(lo, bank_type, params, alpha, audit_q)
    return (c_hi - c_lo) / (hi - lo)


def single_crossing_holds(
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
    grid_size: int = 25,
) -> bool:
    """True when Safe has the weakly lower marginal equity cost and signal cost."""
    e_min, e_max = feasible_equity_interval(params, alpha)
    grid = np.linspace(e_min, e_max, grid_size)
    for equity in grid:
        if marginal_equity_cost(equity, BankType.SAFE, params) > marginal_equity_cost(
            equity, BankType.RISKY, params
        ) + 1e-12:
            return False
    interior = grid[1:-1] if grid_size > 2 else grid
    for equity in interior:
        mc_safe = net_signal_marginal_cost(equity, BankType.SAFE, params, alpha, audit_q)
        mc_risky = net_signal_marginal_cost(equity, BankType.RISKY, params, alpha, audit_q)
        if mc_safe > mc_risky + 1e-8:
            return False
    return True


def action_summary(
    equity: float,
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
) -> dict[str, float]:
    d, rwa_rep, cet1_rep = implied_action(equity, params, alpha)
    true_cet1 = cet1_true(equity, bank_type, params)
    return {
        "equity": float(equity),
        "compression": d,
        "rwa_reported": rwa_rep,
        "cet1_reported": cet1_rep,
        "cet1_true": true_cet1,
        "cet1_gap": cet1_rep - true_cet1,
        "equity_cost": equity_cost(equity, bank_type, params),
        "compression_cost": compression_cost(d, bank_type, params, audit_q),
        "resource_cost": total_resource_cost(equity, bank_type, params, alpha, audit_q),
        "floor_binds": float(rwa_rep <= (params.alpha if alpha is None else alpha) * params.rwa_std + 1e-10
                             and d + 1e-12 >= 1.0 - (params.alpha if alpha is None else alpha)),
    }


def _check_alpha(alpha: float) -> None:
    if not 0.0 - 1e-12 <= alpha <= 1.0 + 1e-12:
        raise ValueError("Output floor alpha must lie in [0, 1].")


def _check_compression(d: float, params: ModelParams) -> None:
    if d < -1e-12 or d > params.d_max + 1e-12:
        raise ValueError(f"Compression d must lie in [0, {params.d_max}].")


def as_type(value: BankType | str) -> BankType:
    if isinstance(value, BankType):
        return value
    return BankType(value)


def type_grid(values: Iterable[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=float)
