import numpy as np

from rwa_signaling.equilibria import (
    full_information_outcome,
    solve_least_cost_separating,
)
from rwa_signaling.model import DEFAULT_PARAMS, BankType, feasible_equity_interval, payoff


def test_least_cost_separating_exists_at_baseline():
    sep = solve_least_cost_separating(DEFAULT_PARAMS, alpha=0.725, audit_q=0.25)
    assert sep.exists
    assert sep.ic_risky_holds
    assert sep.ic_safe_holds
    assert sep.survives_intuitive_criterion
    assert sep.equity_safe > sep.equity_risky


def test_ic_risky_holds_tightly_at_least_cost_separating_signal():
    sep = solve_least_cost_separating(DEFAULT_PARAMS, alpha=0.0, audit_q=0.25)
    assert sep.exists
    if sep.equity_safe > sep.equity_safe_fi + 1e-8:
        assert abs(sep.ic_risky_gap) < 1e-6
        # A slightly cheaper Safe signal must tempt the Risky bank.
        cheaper = sep.equity_safe - 1e-3
        e_min, _ = feasible_equity_interval(DEFAULT_PARAMS, 0.0)
        if cheaper >= e_min:
            u_reveal = payoff(
                sep.equity_risky, BankType.RISKY, 0.0, DEFAULT_PARAMS, 0.0, 0.25
            )
            u_mimic = payoff(cheaper, BankType.RISKY, 1.0, DEFAULT_PARAMS, 0.0, 0.25)
            assert u_mimic > u_reveal


def test_neither_type_has_profitable_on_path_deviation():
    params = DEFAULT_PARAMS
    alpha = 0.60
    q = 0.25
    sep = solve_least_cost_separating(params, alpha, q)
    assert sep.exists

    # Risky bank: mimicking the Safe signal and being priced as Safe is not profitable.
    u_risky_eq = payoff(sep.equity_risky, BankType.RISKY, 0.0, params, alpha, q)
    u_risky_mimic = payoff(sep.equity_safe, BankType.RISKY, 1.0, params, alpha, q)
    assert u_risky_eq + 1e-8 >= u_risky_mimic

    # Safe bank: dropping to the Risky signal and being priced as Risky is not profitable.
    u_safe_eq = payoff(sep.equity_safe, BankType.SAFE, 1.0, params, alpha, q)
    u_safe_dev = payoff(sep.equity_risky, BankType.SAFE, 0.0, params, alpha, q)
    assert u_safe_eq + 1e-8 >= u_safe_dev

    # Off-path, with pessimistic beliefs, no grid point beats the equilibrium payoff.
    e_min, e_max = feasible_equity_interval(params, alpha)
    for equity in np.linspace(e_min, e_max, 81):
        equity = float(equity)
        if abs(equity - sep.equity_safe) < 1e-8 or abs(equity - sep.equity_risky) < 1e-8:
            continue
        assert payoff(equity, BankType.SAFE, 0.0, params, alpha, q) <= u_safe_eq + 1e-8
        assert payoff(equity, BankType.RISKY, 0.0, params, alpha, q) <= u_risky_eq + 1e-8


def test_safe_full_information_equity_exceeds_risky():
    safe = full_information_outcome(BankType.SAFE, DEFAULT_PARAMS, alpha=0.0, audit_q=0.25)
    risky = full_information_outcome(BankType.RISKY, DEFAULT_PARAMS, alpha=0.0, audit_q=0.25)
    assert safe.equity > risky.equity
    assert safe.compression < risky.compression
