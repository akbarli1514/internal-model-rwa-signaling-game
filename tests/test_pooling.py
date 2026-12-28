from rwa_signaling.equilibria import (
    pooling_survives_intuitive_criterion,
    solve_pooling,
)
from rwa_signaling.model import DEFAULT_PARAMS, BankType, payoff


def test_pooling_equilibrium_exists_at_baseline():
    pool = solve_pooling(DEFAULT_PARAMS, alpha=0.725, audit_q=0.25)
    assert pool.exists
    assert pool.pooling_interval_low <= pool.equity_pool <= pool.pooling_interval_high
    assert abs(pool.posterior_safe - DEFAULT_PARAMS.prior_safe) < 1e-12


def test_pooling_incentive_compatibility_against_risky_belief_deviation():
    params = DEFAULT_PARAMS
    alpha = 0.50
    q = 0.25
    pool = solve_pooling(params, alpha, q)
    assert pool.exists
    prior = params.prior_safe
    for bank_type in (BankType.SAFE, BankType.RISKY):
        u_pool = payoff(pool.equity_pool, bank_type, prior, params, alpha, q)
        # Best deviation treated as Risky cannot beat pooling.
        from rwa_signaling.equilibria import full_information_outcome

        fi = full_information_outcome(bank_type, params, alpha, q)
        if abs(fi.equity - pool.equity_pool) > 1e-8:
            u_dev = payoff(fi.equity, bank_type, 0.0, params, alpha, q)
            assert u_pool + 1e-7 >= u_dev


def test_intuitive_criterion_rejects_baseline_pooling():
    pool = solve_pooling(DEFAULT_PARAMS, alpha=0.0, audit_q=0.25)
    assert pool.exists
    survives, witness = pooling_survives_intuitive_criterion(
        pool.equity_pool, DEFAULT_PARAMS, alpha=0.0, audit_q=0.25
    )
    assert survives is False
    assert witness is not None
    assert pool.survives_intuitive_criterion is False
    assert pool.intuitive_witness is not None
