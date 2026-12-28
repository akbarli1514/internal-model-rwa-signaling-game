"""Equilibrium solvers and comparative statics for the CET1 signaling game."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar

from rwa_signaling.model import (
    DEFAULT_PARAMS,
    BankType,
    ModelParams,
    cet1_true,
    feasible_equity_interval,
    funding_spread,
    implied_action,
    payoff,
    total_resource_cost,
)

IC_TOL = 1e-8
ROOT_TOL = 1e-12


@dataclass(frozen=True)
class FullInformationOutcome:
    bank_type: BankType
    equity: float
    compression: float
    rwa_reported: float
    cet1_reported: float
    cet1_true: float
    cet1_gap: float
    resource_cost: float
    payoff: float
    spread: float


@dataclass(frozen=True)
class SeparatingEquilibrium:
    exists: bool
    alpha: float
    audit_q: float
    equity_safe_fi: float
    equity_risky_fi: float
    equity_safe: float
    equity_risky: float
    compression_safe: float
    compression_risky: float
    rwa_reported_safe: float
    rwa_reported_risky: float
    cet1_reported_safe: float
    cet1_reported_risky: float
    cet1_true_safe: float
    cet1_true_risky: float
    cet1_gap_safe: float
    cet1_gap_risky: float
    signaling_cost_safe: float
    resource_cost_safe: float
    resource_cost_risky: float
    payoff_safe: float
    payoff_risky: float
    spread_safe: float
    spread_risky: float
    ic_risky_gap: float
    ic_safe_gap: float
    ic_risky_holds: bool
    ic_safe_holds: bool
    ic_risky_tight: bool
    survives_intuitive_criterion: bool
    floor_binds_safe: bool
    floor_binds_risky: bool
    message: str


@dataclass(frozen=True)
class PoolingEquilibrium:
    exists: bool
    alpha: float
    audit_q: float
    equity_pool: float
    compression_pool: float
    rwa_reported_pool: float
    cet1_reported_pool: float
    cet1_true_safe: float
    cet1_true_risky: float
    cet1_gap_safe: float
    cet1_gap_risky: float
    payoff_safe: float
    payoff_risky: float
    spread_pool: float
    posterior_safe: float
    pooling_interval_low: float
    pooling_interval_high: float
    survives_intuitive_criterion: bool
    intuitive_witness: float | None
    message: str


def full_information_outcome(
    bank_type: BankType,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
) -> FullInformationOutcome:
    """Cost-minimising CET1 mix when the market already knows the type."""
    alpha = params.alpha if alpha is None else alpha
    audit_q = params.audit_q if audit_q is None else audit_q
    equity = _full_information_equity(bank_type, params, alpha, audit_q)
    d, rwa_rep, cet1_rep = implied_action(equity, params, alpha)
    mu = 1.0 if bank_type is BankType.SAFE else 0.0
    true_cet1 = cet1_true(equity, bank_type, params)
    return FullInformationOutcome(
        bank_type=bank_type,
        equity=equity,
        compression=d,
        rwa_reported=rwa_rep,
        cet1_reported=cet1_rep,
        cet1_true=true_cet1,
        cet1_gap=cet1_rep - true_cet1,
        resource_cost=total_resource_cost(equity, bank_type, params, alpha, audit_q),
        payoff=payoff(equity, bank_type, mu, params, alpha, audit_q),
        spread=funding_spread(mu, params),
    )


def solve_least_cost_separating(
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
) -> SeparatingEquilibrium:
    """Least-cost separating PBE under the Cho-Kreps logic.

    The Risky bank plays its full-information mix and is revealed as Risky.
    The Safe bank plays the cheapest equity signal that keeps the Risky bank
    from mimicking, provided that signal is incentive-compatible for Safe.
    """
    alpha = params.alpha if alpha is None else alpha
    audit_q = params.audit_q if audit_q is None else audit_q
    e_safe_fi = _full_information_equity(BankType.SAFE, params, alpha, audit_q)
    e_risky_fi = _full_information_equity(BankType.RISKY, params, alpha, audit_q)
    e_min, e_max = feasible_equity_interval(params, alpha)

    def ic_risky_gap(e_safe: float) -> float:
        # Positive gap: Risky prefers revealing to mimicking the Safe signal.
        u_reveal = payoff(e_risky_fi, BankType.RISKY, 0.0, params, alpha, audit_q)
        u_mimic = payoff(e_safe, BankType.RISKY, 1.0, params, alpha, audit_q)
        return u_reveal - u_mimic

    start = max(e_safe_fi, e_min)
    e_sep = _least_equity_satisfying(ic_risky_gap, start, e_max)
    if e_sep is None:
        return _missing_separating(
            params,
            alpha,
            audit_q,
            e_safe_fi,
            e_risky_fi,
            "No feasible equity signal deters the Risky bank from mimicking.",
        )

    ic_r = ic_risky_gap(e_sep)
    u_safe_sep = payoff(e_sep, BankType.SAFE, 1.0, params, alpha, audit_q)
    u_safe_pool_as_risky = payoff(e_risky_fi, BankType.SAFE, 0.0, params, alpha, audit_q)
    ic_s = u_safe_sep - u_safe_pool_as_risky
    ic_risky_holds = ic_r >= -IC_TOL
    ic_safe_holds = ic_s >= -IC_TOL
    exists = ic_risky_holds and ic_safe_holds
    tight = abs(ic_r) <= 1e-6 or e_sep <= e_safe_fi + 1e-8

    d_s, rwa_s, cet1_s = implied_action(e_sep, params, alpha)
    d_r, rwa_r, cet1_r = implied_action(e_risky_fi, params, alpha)
    cost_s = total_resource_cost(e_sep, BankType.SAFE, params, alpha, audit_q)
    cost_s_fi = total_resource_cost(e_safe_fi, BankType.SAFE, params, alpha, audit_q)
    survives = exists and _separating_survives_intuitive_criterion(
        e_sep, e_risky_fi, params, alpha, audit_q
    )
    message = (
        "Least-cost separating PBE found."
        if exists
        else "Separating actions exist, but the Safe bank prefers to be pooled as Risky."
    )
    return SeparatingEquilibrium(
        exists=exists,
        alpha=alpha,
        audit_q=audit_q,
        equity_safe_fi=e_safe_fi,
        equity_risky_fi=e_risky_fi,
        equity_safe=e_sep,
        equity_risky=e_risky_fi,
        compression_safe=d_s,
        compression_risky=d_r,
        rwa_reported_safe=rwa_s,
        rwa_reported_risky=rwa_r,
        cet1_reported_safe=cet1_s,
        cet1_reported_risky=cet1_r,
        cet1_true_safe=cet1_true(e_sep, BankType.SAFE, params),
        cet1_true_risky=cet1_true(e_risky_fi, BankType.RISKY, params),
        cet1_gap_safe=cet1_s - cet1_true(e_sep, BankType.SAFE, params),
        cet1_gap_risky=cet1_r - cet1_true(e_risky_fi, BankType.RISKY, params),
        signaling_cost_safe=max(0.0, cost_s - cost_s_fi),
        resource_cost_safe=cost_s,
        resource_cost_risky=total_resource_cost(e_risky_fi, BankType.RISKY, params, alpha, audit_q),
        payoff_safe=u_safe_sep,
        payoff_risky=payoff(e_risky_fi, BankType.RISKY, 0.0, params, alpha, audit_q),
        spread_safe=funding_spread(1.0, params),
        spread_risky=funding_spread(0.0, params),
        ic_risky_gap=ic_r,
        ic_safe_gap=ic_s,
        ic_risky_holds=ic_risky_holds,
        ic_safe_holds=ic_safe_holds,
        ic_risky_tight=tight,
        survives_intuitive_criterion=survives,
        floor_binds_safe=_floor_binds(d_s, rwa_s, alpha, params),
        floor_binds_risky=_floor_binds(d_r, rwa_r, alpha, params),
        message=message,
    )


def solve_pooling(
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
    grid_size: int = 801,
) -> PoolingEquilibrium:
    """Pooling PBE with prior beliefs on path and Risky beliefs off path.

    Among pooling actions that both types prefer to their full-information
    mix priced as Risky, the solver selects the action that maximises the
    Safe bank's pooling payoff.
    """
    alpha = params.alpha if alpha is None else alpha
    audit_q = params.audit_q if audit_q is None else audit_q
    e_min, e_max = feasible_equity_interval(params, alpha)
    e_safe_fi = _full_information_equity(BankType.SAFE, params, alpha, audit_q)
    e_risky_fi = _full_information_equity(BankType.RISKY, params, alpha, audit_q)
    prior = params.prior_safe
    grid = np.linspace(e_min, e_max, grid_size)

    feasible: list[float] = []
    for equity in grid:
        if _pooling_incentive_compatible(
            float(equity), e_safe_fi, e_risky_fi, params, alpha, audit_q
        ):
            feasible.append(float(equity))

    if not feasible:
        return PoolingEquilibrium(
            exists=False,
            alpha=alpha,
            audit_q=audit_q,
            equity_pool=float("nan"),
            compression_pool=float("nan"),
            rwa_reported_pool=float("nan"),
            cet1_reported_pool=float("nan"),
            cet1_true_safe=float("nan"),
            cet1_true_risky=float("nan"),
            cet1_gap_safe=float("nan"),
            cet1_gap_risky=float("nan"),
            payoff_safe=float("nan"),
            payoff_risky=float("nan"),
            spread_pool=funding_spread(prior, params),
            posterior_safe=prior,
            pooling_interval_low=float("nan"),
            pooling_interval_high=float("nan"),
            survives_intuitive_criterion=False,
            intuitive_witness=None,
            message="No pooling action satisfies both types' incentive constraints.",
        )

    equity_pool = max(
        feasible,
        key=lambda e: payoff(e, BankType.SAFE, prior, params, alpha, audit_q),
    )
    d, rwa_rep, cet1_rep = implied_action(equity_pool, params, alpha)
    survives, witness = pooling_survives_intuitive_criterion(
        equity_pool, params, alpha, audit_q, grid_size=grid_size
    )
    true_s = cet1_true(equity_pool, BankType.SAFE, params)
    true_r = cet1_true(equity_pool, BankType.RISKY, params)
    return PoolingEquilibrium(
        exists=True,
        alpha=alpha,
        audit_q=audit_q,
        equity_pool=equity_pool,
        compression_pool=d,
        rwa_reported_pool=rwa_rep,
        cet1_reported_pool=cet1_rep,
        cet1_true_safe=true_s,
        cet1_true_risky=true_r,
        cet1_gap_safe=cet1_rep - true_s,
        cet1_gap_risky=cet1_rep - true_r,
        payoff_safe=payoff(equity_pool, BankType.SAFE, prior, params, alpha, audit_q),
        payoff_risky=payoff(equity_pool, BankType.RISKY, prior, params, alpha, audit_q),
        spread_pool=funding_spread(prior, params),
        posterior_safe=prior,
        pooling_interval_low=min(feasible),
        pooling_interval_high=max(feasible),
        survives_intuitive_criterion=survives,
        intuitive_witness=witness,
        message=(
            "Pooling PBE survives the Intuitive Criterion."
            if survives
            else "Pooling PBE exists but fails the Intuitive Criterion."
        ),
    )


def pooling_survives_intuitive_criterion(
    equity_pool: float,
    params: ModelParams = DEFAULT_PARAMS,
    alpha: float | None = None,
    audit_q: float | None = None,
    grid_size: int = 801,
) -> tuple[bool, float | None]:
    """Cho-Kreps test: pooling fails if a Safe-only profitable deviation exists.

    A deviation e' kills pooling when the Risky bank would not take e' even if
    investors then believed it was Safe, while the Safe bank would take e' if
    that belief were assigned.
    """
    alpha = params.alpha if alpha is None else alpha
    audit_q = params.audit_q if audit_q is None else audit_q
    prior = params.prior_safe
    e_min, e_max = feasible_equity_interval(params, alpha)
    u_risky_pool = payoff(equity_pool, BankType.RISKY, prior, params, alpha, audit_q)
    u_safe_pool = payoff(equity_pool, BankType.SAFE, prior, params, alpha, audit_q)
    for equity in np.linspace(e_min, e_max, grid_size):
        equity = float(equity)
        if abs(equity - equity_pool) <= 1e-12:
            continue
        u_risky_dev = payoff(equity, BankType.RISKY, 1.0, params, alpha, audit_q)
        u_safe_dev = payoff(equity, BankType.SAFE, 1.0, params, alpha, audit_q)
        risky_unwilling = u_risky_dev < u_risky_pool - IC_TOL
        safe_willing = u_safe_dev > u_safe_pool + IC_TOL
        if risky_unwilling and safe_willing:
            return False, equity
    return True, None


def classify_regime(
    separating: SeparatingEquilibrium,
    pooling: PoolingEquilibrium,
) -> str:
    if separating.exists and separating.survives_intuitive_criterion:
        return "separating"
    if pooling.exists and pooling.survives_intuitive_criterion:
        return "pooling"
    if pooling.exists and not pooling.survives_intuitive_criterion:
        return "pooling_fails_intuitive_criterion"
    if separating.exists and not separating.survives_intuitive_criterion:
        return "separating_fails_intuitive_criterion"
    return "no_pure_pbe"


def output_floor_comparative_statics(
    params: ModelParams = DEFAULT_PARAMS,
    alphas: Iterable[float] | None = None,
    audit_q: float | None = None,
) -> pd.DataFrame:
    audit_q = params.audit_q if audit_q is None else audit_q
    if alphas is None:
        alphas = np.round(np.linspace(0.0, 0.85, 35), 6)
    rows = []
    for alpha in alphas:
        sep = solve_least_cost_separating(params, float(alpha), audit_q)
        pool = solve_pooling(params, float(alpha), audit_q)
        rows.append(_floor_row(sep, pool, params, float(alpha), audit_q))
    return pd.DataFrame(rows)


def supervisory_audit_comparative_statics(
    params: ModelParams = DEFAULT_PARAMS,
    audit_qs: Iterable[float] | None = None,
    alphas: Iterable[float] | None = None,
) -> pd.DataFrame:
    if audit_qs is None:
        audit_qs = np.round(np.linspace(0.0, 1.0, 21), 6)
    if alphas is None:
        alphas = (0.0, 0.50, 0.60, 0.725, 0.85)
    rows = []
    for alpha in alphas:
        for audit_q in audit_qs:
            sep = solve_least_cost_separating(params, float(alpha), float(audit_q))
            pool = solve_pooling(params, float(alpha), float(audit_q))
            rows.append(_floor_row(sep, pool, params, float(alpha), float(audit_q)))
    return pd.DataFrame(rows)


def equilibrium_regime_map(
    params: ModelParams = DEFAULT_PARAMS,
    alphas: Iterable[float] | None = None,
    audit_qs: Iterable[float] | None = None,
) -> pd.DataFrame:
    if alphas is None:
        alphas = np.round(np.linspace(0.0, 0.85, 18), 6)
    if audit_qs is None:
        audit_qs = np.round(np.linspace(0.0, 1.0, 21), 6)
    rows = []
    for alpha in alphas:
        for audit_q in audit_qs:
            sep = solve_least_cost_separating(params, float(alpha), float(audit_q))
            pool = solve_pooling(params, float(alpha), float(audit_q), grid_size=401)
            rows.append(
                {
                    "alpha": float(alpha),
                    "audit_q": float(audit_q),
                    "regime": classify_regime(sep, pool),
                    "separating_exists": bool(sep.exists),
                    "separating_survives_ic": bool(sep.survives_intuitive_criterion),
                    "pooling_exists": bool(pool.exists),
                    "pooling_survives_ic": bool(pool.survives_intuitive_criterion),
                    "equity_safe": sep.equity_safe if sep.exists else np.nan,
                    "equity_risky": sep.equity_risky if sep.exists else np.nan,
                    "compression_risky": sep.compression_risky if sep.exists else np.nan,
                    "signaling_cost_safe": sep.signaling_cost_safe if sep.exists else np.nan,
                    "cet1_gap_risky": sep.cet1_gap_risky if sep.exists else np.nan,
                    "spread_safe": sep.spread_safe if sep.exists else pool.spread_pool,
                    "spread_risky": sep.spread_risky if sep.exists else pool.spread_pool,
                }
            )
    return pd.DataFrame(rows)


def _full_information_equity(
    bank_type: BankType,
    params: ModelParams,
    alpha: float,
    audit_q: float,
) -> float:
    e_min, e_max = feasible_equity_interval(params, alpha)

    def objective(equity: float) -> float:
        return total_resource_cost(float(equity), bank_type, params, alpha, audit_q)

    result = minimize_scalar(
        objective,
        bounds=(e_min, e_max),
        method="bounded",
        options={"xatol": ROOT_TOL},
    )
    candidates = [e_min, e_max, float(result.x)]
    return float(min(candidates, key=objective))


def _least_equity_satisfying(gap_fn, start: float, end: float) -> float | None:
    if gap_fn(start) >= -IC_TOL:
        return float(start)
    if gap_fn(end) < -IC_TOL:
        grid = np.linspace(start, end, 401)
        values = [gap_fn(float(x)) for x in grid]
        if max(values) < -IC_TOL:
            return None
    grid = np.linspace(start, end, 801)
    values = [gap_fn(float(x)) for x in grid]
    for left, right, v_left, v_right in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if v_left < -IC_TOL <= v_right or (v_left < 0.0 <= v_right):
            root = brentq(gap_fn, float(left), float(right), xtol=ROOT_TOL)
            return float(root)
        if abs(v_left) <= IC_TOL:
            return float(left)
    if values[-1] >= -IC_TOL:
        return float(end)
    return None


def _pooling_incentive_compatible(
    equity_pool: float,
    e_safe_fi: float,
    e_risky_fi: float,
    params: ModelParams,
    alpha: float,
    audit_q: float,
) -> bool:
    prior = params.prior_safe
    for bank_type, e_fi in (
        (BankType.SAFE, e_safe_fi),
        (BankType.RISKY, e_risky_fi),
    ):
        u_pool = payoff(equity_pool, bank_type, prior, params, alpha, audit_q)
        # Off-path beliefs treat a deviation as coming from the Risky bank.
        # The best such deviation is the type's full-information mix, unless
        # that mix is the pooling action itself.
        deviation = e_fi if abs(e_fi - equity_pool) > 1e-10 else _best_offpath_equity(
            bank_type, equity_pool, params, alpha, audit_q
        )
        u_dev = payoff(deviation, bank_type, 0.0, params, alpha, audit_q)
        if u_pool < u_dev - IC_TOL:
            return False
    return True


def _best_offpath_equity(
    bank_type: BankType,
    equity_pool: float,
    params: ModelParams,
    alpha: float,
    audit_q: float,
) -> float:
    e_min, e_max = feasible_equity_interval(params, alpha)
    grid = np.linspace(e_min, e_max, 401)
    best_e = e_min
    best_u = -np.inf
    for equity in grid:
        if abs(float(equity) - equity_pool) <= 1e-12:
            continue
        u = payoff(float(equity), bank_type, 0.0, params, alpha, audit_q)
        if u > best_u:
            best_u = u
            best_e = float(equity)
    return best_e


def _separating_survives_intuitive_criterion(
    equity_safe: float,
    equity_risky: float,
    params: ModelParams,
    alpha: float,
    audit_q: float,
) -> bool:
    """Least-cost separating survives IC when no unused signal is Safe-only attractive.

    Off-path, a message that is equilibrium-dominated for Risky but not for
    Safe is assigned belief mu=1. The equilibrium fails IC if Safe would then
    prefer that message to the equilibrium signal.
    """
    e_min, e_max = feasible_equity_interval(params, alpha)
    u_safe_eq = payoff(equity_safe, BankType.SAFE, 1.0, params, alpha, audit_q)
    u_risky_eq = payoff(equity_risky, BankType.RISKY, 0.0, params, alpha, audit_q)
    for equity in np.linspace(e_min, e_max, 401):
        equity = float(equity)
        if abs(equity - equity_safe) <= 1e-8 or abs(equity - equity_risky) <= 1e-8:
            continue
        # Most favourable belief for a deviation is mu=1.
        u_risky_best = payoff(equity, BankType.RISKY, 1.0, params, alpha, audit_q)
        u_safe_best = payoff(equity, BankType.SAFE, 1.0, params, alpha, audit_q)
        risky_dominated = u_risky_best < u_risky_eq - IC_TOL
        safe_gains = u_safe_best > u_safe_eq + IC_TOL
        if risky_dominated and safe_gains:
            return False
        # Symmetric check: a message dominated for Safe but attractive to Risky
        # would be assigned mu=0 and could break Risky incentive compatibility.
        u_safe_worst_best = payoff(equity, BankType.SAFE, 1.0, params, alpha, audit_q)
        safe_dominated = u_safe_worst_best < u_safe_eq - IC_TOL
        u_risky_as_risky = payoff(equity, BankType.RISKY, 0.0, params, alpha, audit_q)
        if safe_dominated and u_risky_as_risky > u_risky_eq + IC_TOL:
            return False
    return True


def _floor_binds(d: float, rwa_rep: float, alpha: float, params: ModelParams) -> bool:
    return bool(rwa_rep + 1e-10 >= alpha * params.rwa_std and d + 1e-10 >= (1.0 - alpha) and alpha > 0.0)


def _missing_separating(
    params: ModelParams,
    alpha: float,
    audit_q: float,
    e_safe_fi: float,
    e_risky_fi: float,
    message: str,
) -> SeparatingEquilibrium:
    d_r, rwa_r, cet1_r = implied_action(e_risky_fi, params, alpha)
    nan = float("nan")
    return SeparatingEquilibrium(
        exists=False,
        alpha=alpha,
        audit_q=audit_q,
        equity_safe_fi=e_safe_fi,
        equity_risky_fi=e_risky_fi,
        equity_safe=nan,
        equity_risky=e_risky_fi,
        compression_safe=nan,
        compression_risky=d_r,
        rwa_reported_safe=nan,
        rwa_reported_risky=rwa_r,
        cet1_reported_safe=nan,
        cet1_reported_risky=cet1_r,
        cet1_true_safe=nan,
        cet1_true_risky=cet1_true(e_risky_fi, BankType.RISKY, params),
        cet1_gap_safe=nan,
        cet1_gap_risky=cet1_r - cet1_true(e_risky_fi, BankType.RISKY, params),
        signaling_cost_safe=nan,
        resource_cost_safe=nan,
        resource_cost_risky=total_resource_cost(e_risky_fi, BankType.RISKY, params, alpha, audit_q),
        payoff_safe=nan,
        payoff_risky=payoff(e_risky_fi, BankType.RISKY, 0.0, params, alpha, audit_q),
        spread_safe=funding_spread(1.0, params),
        spread_risky=funding_spread(0.0, params),
        ic_risky_gap=nan,
        ic_safe_gap=nan,
        ic_risky_holds=False,
        ic_safe_holds=False,
        ic_risky_tight=False,
        survives_intuitive_criterion=False,
        floor_binds_safe=False,
        floor_binds_risky=_floor_binds(d_r, rwa_r, alpha, params),
        message=message,
    )


def _floor_row(
    sep: SeparatingEquilibrium,
    pool: PoolingEquilibrium,
    params: ModelParams,
    alpha: float,
    audit_q: float,
) -> dict[str, float | str | bool]:
    regime = classify_regime(sep, pool)
    if sep.exists:
        equity_safe = sep.equity_safe
        equity_risky = sep.equity_risky
        compression_safe = sep.compression_safe
        compression_risky = sep.compression_risky
        gap_safe = sep.cet1_gap_safe
        gap_risky = sep.cet1_gap_risky
        cet1_true_safe = sep.cet1_true_safe
        cet1_true_risky = sep.cet1_true_risky
        payoff_safe = sep.payoff_safe
        payoff_risky = sep.payoff_risky
        spread_safe = sep.spread_safe
        spread_risky = sep.spread_risky
        signaling_cost = sep.signaling_cost_safe
        rwa_safe = sep.rwa_reported_safe
        rwa_risky = sep.rwa_reported_risky
    elif pool.exists:
        equity_safe = pool.equity_pool
        equity_risky = pool.equity_pool
        compression_safe = pool.compression_pool
        compression_risky = pool.compression_pool
        gap_safe = pool.cet1_gap_safe
        gap_risky = pool.cet1_gap_risky
        cet1_true_safe = pool.cet1_true_safe
        cet1_true_risky = pool.cet1_true_risky
        payoff_safe = pool.payoff_safe
        payoff_risky = pool.payoff_risky
        spread_safe = pool.spread_pool
        spread_risky = pool.spread_pool
        signaling_cost = np.nan
        rwa_safe = pool.rwa_reported_pool
        rwa_risky = pool.rwa_reported_pool
    else:
        equity_safe = equity_risky = compression_safe = compression_risky = np.nan
        gap_safe = gap_risky = cet1_true_safe = cet1_true_risky = np.nan
        payoff_safe = payoff_risky = spread_safe = spread_risky = signaling_cost = np.nan
        rwa_safe = rwa_risky = np.nan

    return {
        "alpha": alpha,
        "audit_q": audit_q,
        "regime": regime,
        "separating_exists": bool(sep.exists),
        "pooling_exists": bool(pool.exists),
        "pooling_survives_ic": bool(pool.survives_intuitive_criterion),
        "equity_safe_fi": sep.equity_safe_fi,
        "equity_risky_fi": sep.equity_risky_fi,
        "equity_safe": equity_safe,
        "equity_risky": equity_risky,
        "compression_safe": compression_safe,
        "compression_risky": compression_risky,
        "rwa_reported_safe": rwa_safe,
        "rwa_reported_risky": rwa_risky,
        "cet1_gap_safe": gap_safe,
        "cet1_gap_risky": gap_risky,
        "cet1_true_safe": cet1_true_safe,
        "cet1_true_risky": cet1_true_risky,
        "signaling_cost_safe": signaling_cost,
        "payoff_safe": payoff_safe,
        "payoff_risky": payoff_risky,
        "spread_safe": spread_safe,
        "spread_risky": spread_risky,
        "ic_risky_gap": sep.ic_risky_gap,
        "ic_safe_gap": sep.ic_safe_gap,
        "floor_binds_risky": bool(sep.floor_binds_risky),
        "prior_safe": params.prior_safe,
    }
