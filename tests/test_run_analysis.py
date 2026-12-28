from pathlib import Path

import pandas as pd

from rwa_signaling.run_analysis import run_analysis


EXPECTED = [
    "output_floor_comparative_statics.csv",
    "supervisory_audit_comparative_statics.csv",
    "equilibrium_regime_map.csv",
    "output_floor_signaling.png",
    "equilibrium_regime_map.png",
    "funding_spread_payoffs.png",
]


def test_run_analysis_writes_expected_csvs_and_pngs(tmp_path: Path):
    paths = run_analysis(tmp_path, audit_q=0.25)
    for name in EXPECTED:
        target = tmp_path / name
        assert target.exists(), name
        assert target.stat().st_size > 0

    floor = pd.read_csv(tmp_path / "output_floor_comparative_statics.csv")
    audit = pd.read_csv(tmp_path / "supervisory_audit_comparative_statics.csv")
    regime = pd.read_csv(tmp_path / "equilibrium_regime_map.csv")

    for column in (
        "alpha",
        "regime",
        "signaling_cost_safe",
        "compression_risky",
        "cet1_gap_risky",
        "spread_safe",
        "spread_risky",
    ):
        assert column in floor.columns
    assert set(np_round(floor["alpha"])).issuperset({0.0, 0.5, 0.6, 0.725, 0.85})
    assert {"alpha", "audit_q", "regime", "compression_risky"}.issubset(audit.columns)
    assert {"alpha", "audit_q", "regime"}.issubset(regime.columns)
    assert paths["output_floor_signaling"].name == "output_floor_signaling.png"


def np_round(series):
    return {round(float(x), 3) for x in series}
