import numpy as np

from rwa_signaling.equilibria import solve_least_cost_separating
from rwa_signaling.model import (
    DEFAULT_PARAMS,
    BankType,
    cet1_gap,
    effective_compression_cap,
    implied_action,
    rwa_reported,
)


def test_reported_rwa_respects_output_floor():
    params = DEFAULT_PARAMS
    for alpha in (0.0, 0.50, 0.60, 0.725, 0.85):
        for d in np.linspace(0.0, params.d_max, 12):
            reported = rwa_reported(float(d), alpha, params)
            assert reported + 1e-12 >= alpha * params.rwa_std
            assert reported <= params.rwa_std + 1e-12


def test_tighter_floor_caps_compression_and_narrows_cet1_gap():
    params = DEFAULT_PARAMS
    alphas = [0.0, 0.50, 0.60, 0.725, 0.85]
    caps = [effective_compression_cap(alpha, params) for alpha in alphas]
    assert caps == sorted(caps, reverse=True)

    risky_gaps = []
    risky_compression = []
    for alpha in alphas:
        sep = solve_least_cost_separating(params, alpha, audit_q=0.05)
        assert sep.exists
        risky_compression.append(sep.compression_risky)
        risky_gaps.append(sep.cet1_gap_risky)
        d, rwa_rep, _ = implied_action(sep.equity_risky, params, alpha)
        assert rwa_rep + 1e-10 >= alpha * params.rwa_std
        assert d <= effective_compression_cap(alpha, params) + 1e-10

    # At low audit intensity the Risky bank wants aggressive compression, so a
    # tighter floor weakly reduces equilibrium compression and the CET1 gap.
    assert risky_compression[-1] <= risky_compression[0] + 1e-10
    assert risky_gaps[-1] <= risky_gaps[0] + 1e-10
    assert all(
        later <= earlier + 1e-8
        for earlier, later in zip(risky_compression, risky_compression[1:])
    )
    assert all(
        later <= earlier + 1e-8 for earlier, later in zip(risky_gaps, risky_gaps[1:])
    )


def test_cet1_gap_is_zero_without_compression_for_safe_true_rwa():
    params = DEFAULT_PARAMS
    # Safe true RWA equals standardised RWA, so the gap is purely from compression.
    equity = 4.0
    gap = cet1_gap(equity, 0.0, BankType.SAFE, params.with_updates(alpha=0.0))
    assert abs(gap) < 1e-12
