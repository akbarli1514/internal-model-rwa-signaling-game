import numpy as np

from rwa_signaling.model import (
    DEFAULT_PARAMS,
    BankType,
    feasible_equity_interval,
    marginal_equity_cost,
    net_signal_marginal_cost,
    single_crossing_holds,
)


def test_marginal_equity_cost_is_lower_for_safe_bank():
    params = DEFAULT_PARAMS
    for equity in np.linspace(0.0, 8.0, 17):
        mc_safe = marginal_equity_cost(equity, BankType.SAFE, params)
        mc_risky = marginal_equity_cost(equity, BankType.RISKY, params)
        assert mc_safe < mc_risky


def test_net_signal_marginal_cost_orders_safe_below_risky():
    params = DEFAULT_PARAMS
    for alpha in (0.0, 0.50, 0.60, 0.725, 0.85):
        e_min, e_max = feasible_equity_interval(params, alpha)
        grid = np.linspace(e_min + 0.05, e_max - 0.05, 9)
        for equity in grid:
            mc_safe = net_signal_marginal_cost(
                equity, BankType.SAFE, params, alpha, params.audit_q
            )
            mc_risky = net_signal_marginal_cost(
                equity, BankType.RISKY, params, alpha, params.audit_q
            )
            assert mc_safe < mc_risky


def test_single_crossing_holds_on_default_calibration():
    for alpha in (0.0, 0.50, 0.725, 0.85):
        assert single_crossing_holds(DEFAULT_PARAMS, alpha=alpha, audit_q=0.25)
