# Internal-model RWA signaling game

I built this repository to work through a small, fully specified game: a bank that knows its own portfolio risk chooses how to reach a CET1 target, and investors price the bank from the reported ratio and the mix of equity versus internal-model RWA compression. The Basel III output floor sits in the middle of that choice. Once reported RWA cannot fall below `α` times standardised RWA, compression stops being a free substitute for equity.

The code is a two-type Perfect Bayesian signaling game. It is not a calibrated supervisory model of any particular bank.

## The banking problem

A bank starts with CET1 capital `K0 = 7` on standardised RWA `RWA_std = 100`, so the opening standardised CET1 ratio is 7%. Both types want a market CET1 target of 15%. They can close that gap in two ways:

- Build equity `e` through retained earnings, payout restraint, or a capital raise. This is genuine capital. I make it more expensive for the Risky bank than for the Safe bank.
- Compress IRB RWA by a fraction `d`. Reported RWA is

```text
RWA_IRB(d) = RWA_std * (1 - d)
RWA_reported(d, α) = max(RWA_IRB(d), α * RWA_std)
```

`α = 0` is unconstrained IRB. `α = 0.725` is the Basel III finalisation floor. Compression is cheap for the Risky bank in operating terms, but it carries an expected supervisory penalty `q * F(d, type)` and a model-risk tail cost.

Because the CET1 target binds, equity and compression are locked together:

```text
(K0 + e) / RWA_reported(d, α) = 0.15
```

The market sees the reported ratio and the equity/disclosure mix. That mix is the signal. Investors form

```text
μ = P(Safe | signal)
```

and set the funding spread

```text
s(μ) = s_Risky - (s_Risky - s_Safe) * μ
```

with `s_Safe = 1.2%` and `s_Risky = 1.9%`. The bank's payoff is minus the resource cost of the CET1 mix, minus `s(μ)` times a funding base of 90.

## Costs and single-crossing

Equity cost:

```text
C_e(e, θ) = κ_θ * e + (ψ_θ / 2) * e^2
```

with `κ_Safe = 0.050 < κ_Risky = 0.160` and `ψ_Safe = 0.010 < ψ_Risky = 0.026`. Raising or holding genuine equity is relatively cheaper for the Safe bank at every `e`. That is the single-crossing condition I need for a Spence-style separating argument.

Compression cost:

```text
F(d, θ) = φ_θ * d^2
C_d(d, θ, q) = (η_θ / 2) * d^2 + q * F(d, θ) + (τ_θ / 2) * d^2
```

The Risky bank has the lower operating cost of model compression (`η_Risky = 0.22` versus `η_Safe = 1.60`) and the higher audit penalty (`φ_Risky = 6.50` versus `φ_Safe = 2.80`). True RWA is 100 for Safe and 120 for Risky, so the reported-versus-true CET1 gap is larger for the Risky bank even before compression.

The Safe bank's true RWA equals standardised RWA. Any positive gap for Safe is therefore pure IRB compression. The Risky bank's gap also includes the 20-point wedge between true and standardised RWA.

## Equilibrium

I solve two pure-strategy Perfect Bayesian equilibria.

**Least-cost separating PBE.** The Risky bank plays its full-information mix and is priced as Risky. The Safe bank plays the cheapest equity signal `e_sep` that satisfies Risky incentive compatibility:

```text
IC_Risky:  U_Risky(e_Risky, μ=0) ≥ U_Risky(e_sep, μ=1)
IC_Safe:   U_Safe(e_sep, μ=1) ≥ U_Safe(e_Risky, μ=0)
```

At the least-cost signal, `IC_Risky` holds with equality whenever separation requires more equity than the Safe bank's full-information choice. Off-path beliefs treat an unused mix as coming from the Risky bank, except where the Cho-Kreps Intuitive Criterion assigns `μ = 1` to a deviation that is equilibrium-dominated for Risky and not for Safe.

**Pooling PBE.** Both types play the same mix. On-path beliefs equal the prior `π = 0.55`. Off-path beliefs treat a deviation as Risky. Among pooling actions that both types prefer to being revealed as Risky, I pick the action that maximises the Safe bank's pooling payoff. I then apply the Intuitive Criterion: pooling fails if there is a mix that Safe would take if believed Safe, and that Risky would refuse even under that favourable belief.

## What the baseline run shows

The default audit probability is `q = 0.25`. I swept `α` from 0 to 0.85.

At unconstrained IRB, the separating equilibrium has the Risky bank compressing RWA by `d = 0.510` and building only `e = 0.348` of equity. Its reported CET1 is 15%, but its true CET1 is 6.12%, a gap of 8.88 percentage points. The Safe bank separates with `e = 5.466` and `d = 0.169`. The extra resource cost of that signal, relative to the Safe bank's full-information mix, is 0.057.

The floor does nothing until it cuts into the compression the Risky bank actually wants. At `α = 0.50`, Risky compression is capped at 0.500 and the Risky CET1 gap falls to 8.75 percentage points. At `α = 0.60`, compression falls to 0.400 and the gap to 7.50 points. At the Basel III floor `α = 0.725`, Risky compression is 0.275, the Risky CET1 gap is 5.94 points, and the Safe signaling cost rises to 0.135. At `α = 0.85`, Risky compression is 0.150, the gap is 4.38 points, and the Safe signaling cost is 0.193.

So a tighter floor does two things at once. It narrows the reported-versus-true CET1 gap, because reported RWA is forced back toward the standardised measure. It also raises the Safe bank's cost of looking Safe, because the Risky bank can no longer hit the CET1 target with cheap compression and must be deterred with a still larger equity signal.

In the separating equilibrium, funding spreads stay at 120 bp for Safe and 190 bp for Risky under both `α = 0` and `α = 0.725`. Separation already identifies type, so the floor does not change the spread schedule. It does change payoffs. Safe payoff moves from -1.563 to -1.643. Risky payoff moves from -2.414 to -2.713. The Risky bank loses more, because the floor removes its cheapest way to manufacture the reported ratio.

Audit intensity and the floor interact. With unconstrained IRB, raising `q` from 0 to 1 cuts Risky compression from 0.533 to 0.268 and the Risky CET1 gap from 9.17 to 5.85 percentage points. Once `α = 0.725` already binds, further audit pressure does little to compression until `q` is high enough that the Risky bank would have chosen less compression anyway. At `q = 1` and `α = 0.725`, Risky compression is 0.268, just inside the floor.

The regime map is mostly separating. On the 18-by-21 grid over `α ∈ [0, 0.85]` and `q ∈ [0, 1]`, 373 cells are least-cost separating PBEs. The other 5 cells sit at `α = 0.85` and `q ≥ 0.80`. There the floor has already forced both types into a narrow equity range, separation fails, a pooling PBE still exists, and that pooling PBE fails the Intuitive Criterion. Pooling exists at the baseline points I checked, and it fails the Intuitive Criterion there as well. That is the usual Spence pattern: pooling can be supported by pessimistic off-path beliefs, but a Safe-only equity deviation unravels it.

![Output floor comparative statics](outputs/output_floor_signaling.png)

![Equilibrium regime map](outputs/equilibrium_regime_map.png)

![Funding spreads and payoffs](outputs/funding_spread_payoffs.png)

## Layout

```text
src/rwa_signaling/model.py         types, CET1 accounting, costs, spreads
src/rwa_signaling/equilibria.py    separating and pooling solvers, sweeps
src/rwa_signaling/run_analysis.py  CSV tables and the three charts
tests/                             pytest checks
outputs/                           tables and figures from the baseline run
```

## Usage

```bash
python -m pip install -e ".[dev]"
python -m rwa_signaling.run_analysis --output-dir outputs
python -m pytest
```

`run_analysis.py` writes:

- `outputs/output_floor_comparative_statics.csv`
- `outputs/supervisory_audit_comparative_statics.csv`
- `outputs/equilibrium_regime_map.csv`
- `outputs/output_floor_signaling.png`
- `outputs/equilibrium_regime_map.png`
- `outputs/funding_spread_payoffs.png`

## References

- Spence, A. M. (1973). Job Market Signaling. *Quarterly Journal of Economics*, 87(3), 355–374.
- Cho, I.-K., and Kreps, D. M. (1987). Signaling Games and Stable Equilibria. *Quarterly Journal of Economics*, 102(2), 179–221.
- Behn, M., Haselmann, R., and Vig, V. (2022). The Limits of Model-Based Regulation. *Journal of Finance*, 77(3), 1635–1684.
- Basel Committee on Banking Supervision (2017). *Basel III: Finalising post-crisis reforms*. Bank for International Settlements. The final output floor is 72.5% of standardised RWA.

## Limitations

This is a two-type static game. Real IRB portfolios are continuous in risk, and banks choose models, capital, and disclosure over many periods. The audit penalty `q * F(d, type)` is a reduced-form stand-in for TRIM-style reviews, model re-rating, and Pillar 2 add-ons. I do not model reputation, repeated inspection, or the lag between a weak model and a later loss. The CET1 target is assumed to bind, so the bank does not hold spare capital above 15%. Standardised RWA is treated as observed, and the only private information is the Safe/Risky type. Those restrictions keep the equilibrium solvable and the comparative statics readable. They also mean the numbers above are properties of this calibration, not estimates of a live capital regime.
