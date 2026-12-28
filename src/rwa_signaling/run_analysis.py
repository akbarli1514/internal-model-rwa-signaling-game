"""Generate comparative-static tables and publication charts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rwa_signaling.equilibria import (
    equilibrium_regime_map,
    output_floor_comparative_statics,
    solve_least_cost_separating,
    solve_pooling,
    supervisory_audit_comparative_statics,
)
from rwa_signaling.model import DEFAULT_PARAMS, ModelParams

FLOOR_MARKS = (0.50, 0.60, 0.725)
REGIME_COLORS = {
    "separating": "#1f4e79",
    "pooling": "#2e7d4f",
    "pooling_fails_intuitive_criterion": "#c47b17",
    "separating_fails_intuitive_criterion": "#8c4a3a",
    "no_pure_pbe": "#6b6b6b",
}
REGIME_LABELS = {
    "separating": "Separating PBE",
    "pooling": "Pooling PBE survives IC",
    "pooling_fails_intuitive_criterion": "Pooling fails IC",
    "separating_fails_intuitive_criterion": "Separating fails IC",
    "no_pure_pbe": "No pure PBE",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the CET1 signaling-game comparative statics and write outputs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV tables and PNG charts.",
    )
    parser.add_argument(
        "--audit-q",
        type=float,
        default=DEFAULT_PARAMS.audit_q,
        help="Baseline supervisory audit probability for the output-floor sweep.",
    )
    args = parser.parse_args(argv)
    run_analysis(args.output_dir, audit_q=args.audit_q)
    return 0


def run_analysis(output_dir: Path | str, audit_q: float = DEFAULT_PARAMS.audit_q) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    params = DEFAULT_PARAMS.with_updates(audit_q=audit_q)

    floor_alphas = np.unique(
        np.concatenate([np.round(np.linspace(0.0, 0.85, 35), 6), np.array(FLOOR_MARKS)])
    )
    floor_df = output_floor_comparative_statics(params, alphas=floor_alphas, audit_q=audit_q)
    audit_df = supervisory_audit_comparative_statics(params)
    regime_df = equilibrium_regime_map(params)

    paths = {
        "output_floor_comparative_statics": output_dir / "output_floor_comparative_statics.csv",
        "supervisory_audit_comparative_statics": output_dir
        / "supervisory_audit_comparative_statics.csv",
        "equilibrium_regime_map": output_dir / "equilibrium_regime_map.csv",
        "output_floor_signaling": output_dir / "output_floor_signaling.png",
        "equilibrium_regime_map_png": output_dir / "equilibrium_regime_map.png",
        "funding_spread_payoffs": output_dir / "funding_spread_payoffs.png",
    }
    floor_df.to_csv(paths["output_floor_comparative_statics"], index=False, float_format="%.8f")
    audit_df.to_csv(paths["supervisory_audit_comparative_statics"], index=False, float_format="%.8f")
    regime_df.to_csv(paths["equilibrium_regime_map"], index=False, float_format="%.8f")

    _plot_output_floor(floor_df, paths["output_floor_signaling"], audit_q)
    _plot_regime_map(regime_df, paths["equilibrium_regime_map_png"])
    _plot_funding_payoffs(params, paths["funding_spread_payoffs"])
    return paths


def _plot_output_floor(df: pd.DataFrame, path: Path, audit_q: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), constrained_layout=True)
    alpha = df["alpha"].to_numpy()

    axes[0].plot(alpha, df["signaling_cost_safe"], color="#1f4e79", lw=2.0)
    axes[0].set_title("Safe bank signaling cost")
    axes[0].set_ylabel("Extra resource cost vs full information")

    axes[1].plot(alpha, df["compression_risky"], color="#8c2f2f", lw=2.0, label="Risky")
    axes[1].plot(alpha, df["compression_safe"], color="#1f4e79", lw=2.0, label="Safe")
    axes[1].set_title("Equilibrium RWA compression")
    axes[1].set_ylabel("Compression fraction d")
    axes[1].legend(frameon=False)

    axes[2].plot(alpha, 100.0 * df["cet1_gap_risky"], color="#8c2f2f", lw=2.0, label="Risky")
    axes[2].plot(alpha, 100.0 * df["cet1_gap_safe"], color="#1f4e79", lw=2.0, label="Safe")
    axes[2].set_title("Reported minus true CET1")
    axes[2].set_ylabel("Gap (percentage points)")
    axes[2].legend(frameon=False)

    for ax in axes:
        ax.axvline(0.725, color="#444444", ls="--", lw=1.0)
        ax.set_xlabel("Output floor α")
        ax.set_xlim(0.0, 0.85)
        ax.grid(True, axis="y", color="#dddddd", lw=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ymin, ymax = axes[0].get_ylim()
    axes[0].text(0.732, ymax - 0.04 * (ymax - ymin), "72.5%", va="top", ha="left", fontsize=8, color="#444444")

    fig.suptitle(
        f"Output-floor comparative statics at audit probability q = {audit_q:.2f}",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_regime_map(df: pd.DataFrame, path: Path) -> None:
    alphas = np.sort(df["alpha"].unique())
    qs = np.sort(df["audit_q"].unique())
    regime_order = list(REGIME_COLORS)
    from matplotlib.colors import BoundaryNorm, ListedColormap

    observed = [name for name in regime_order if name in set(df["regime"])]
    remap = {name: i for i, name in enumerate(observed)}
    grid = np.full((len(qs), len(alphas)), np.nan)
    for _, row in df.iterrows():
        i = int(np.where(np.isclose(qs, row["audit_q"]))[0][0])
        j = int(np.where(np.isclose(alphas, row["alpha"]))[0][0])
        grid[i, j] = remap[row["regime"]]

    cmap = ListedColormap([REGIME_COLORS[name] for name in observed])
    norm = BoundaryNorm(np.arange(-0.5, len(observed) + 0.5, 1.0), cmap.N)

    fig, ax = plt.subplots(figsize=(8.4, 5.6), constrained_layout=True)
    mesh = ax.pcolormesh(alphas, qs, grid, cmap=cmap, norm=norm, shading="nearest")
    ax.axvline(0.725, color="white", ls="--", lw=1.1)
    ax.set_xlabel("Output floor α")
    ax.set_ylabel("Supervisory audit probability q")
    ax.set_title("Equilibrium regime over the output floor and audit intensity")
    cbar = fig.colorbar(mesh, ax=ax, ticks=range(len(observed)))
    cbar.ax.set_yticklabels([REGIME_LABELS[name] for name in observed])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_funding_payoffs(params: ModelParams, path: Path) -> None:
    scenarios = [("Unconstrained IRB\nα = 0", 0.0), ("Basel III floor\nα = 0.725", 0.725)]
    labels = []
    payoff_safe = []
    payoff_risky = []
    spread_safe = []
    spread_risky = []
    for label, alpha in scenarios:
        sep = solve_least_cost_separating(params, alpha, params.audit_q)
        pool = solve_pooling(params, alpha, params.audit_q)
        labels.append(label)
        if sep.exists:
            payoff_safe.append(sep.payoff_safe)
            payoff_risky.append(sep.payoff_risky)
            spread_safe.append(10000.0 * sep.spread_safe)
            spread_risky.append(10000.0 * sep.spread_risky)
        else:
            payoff_safe.append(pool.payoff_safe)
            payoff_risky.append(pool.payoff_risky)
            spread_safe.append(10000.0 * pool.spread_pool)
            spread_risky.append(10000.0 * pool.spread_pool)

    x = np.arange(len(labels))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), constrained_layout=True)

    axes[0].bar(x - width / 2, payoff_safe, width, color="#1f4e79", label="Safe")
    axes[0].bar(x + width / 2, payoff_risky, width, color="#8c2f2f", label="Risky")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Equilibrium payoff")
    axes[0].set_title("Bank payoffs")
    axes[0].legend(frameon=False)
    axes[0].axhline(0.0, color="#444444", lw=0.8)

    axes[1].bar(x - width / 2, spread_safe, width, color="#1f4e79", label="Safe")
    axes[1].bar(x + width / 2, spread_risky, width, color="#8c2f2f", label="Risky")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Funding spread (bp)")
    axes[1].set_title("Funding spreads")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", color="#dddddd", lw=0.7)

    fig.suptitle(
        f"Separating outcomes at audit probability q = {params.audit_q:.2f}",
        fontsize=12,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
