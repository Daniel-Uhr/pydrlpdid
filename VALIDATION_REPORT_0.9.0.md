# Validation report — pydrlpdid 0.9.0

Date: 2026-11-11  
Status: local release candidate validated; not pushed or published by this
report.

## Scientific contract

Version 0.9.0 retains the established `LPDID` benchmark and the parametric
`DRLPDID` methods. It closes two additional estimator contracts:

- `dr-ab-ipt` with a fixed penalty is explicitly OR-route robust only. The
  certified deterministic schedule is
  `balance_penalty_rate=(c,a)`, meaning `lambda_h=c G_h^{-a}`, with `c>0` and
  `a>1/2`. The independent cluster count in each local horizon, not the number
  of stacked rows, determines the realized penalty.
- `dr-crossfit` uses one prespecified cluster-cohesive allocation, out-of-fold
  propensity and untreated-outcome predictions, and the Chang/AIPW ATT score.
  Point identification is union-model doubly robust. Generic root-cluster DML
  inference requires both nuisance learners to be consistent and their `L2`
  error product to be `o_p(G^{-1/2})` over a fixed finite horizon set.

The complete conditional propositions, proofs, counterexamples, and
non-results are in `theory/THEORY_DR_AB_IPT_0.9.0.md` and
`theory/THEORY_DR_CROSSFIT_0.9.0.md`.

## Automated validation

The complete repository suite passed:

```text
118 passed, 25 warnings
```

The warnings are expected test fixtures or explicit scientific warnings:
short bootstrap smoke tests, deliberate rank/support failures, fixed-penalty
scope warnings, and the still-experimental paired cluster bootstrap. No test
failed.

The suite includes:

1. `diff-diff` parity tests for the public `LPDID` surface;
2. absorbing and nonabsorbing/switch-in support rules;
3. analytic cluster sandwiches, CR1, multiplier weights, scalar aggregation,
   and explicit horizon-failure handling;
4. exact Li--Matsushita two-period IPT/DR-IPT formula oracles;
5. approximate-balance equations, scale invariance, diagnostics, and equality
   of the deterministic rate with its realized fixed-penalty oracle;
6. direct manual and `diff-diff` Chang-score oracles for `dr-crossfit`;
7. cluster-cohesive fold allocation and Webb simultaneous bands.

## Installable artifact

Wheel:

`dist/pydrlpdid-0.9.0-py3-none-any.whl`

SHA-256:

`7b6ef86272b939390895a4f646519a5c29da8a02419c32eb4f1168895907b5e1`

The wheel was installed into a new validation environment with inherited
scientific dependencies. `verify_install.py` loaded both public estimators
from that environment and confirmed version `0.9.0`.

## Remaining scientific limits

- No universal efficiency or MSE dominance is claimed for any DR method.
- The constant `c` in the AB penalty schedule is prespecified, not optimized.
- Outcome-informed or balance-selected penalty tuning is not covered.
- CrossFit does not create overlap and can be unstable at sparse long
  horizons; one globally wrong nuisance is not a generic DML inference result.
- Repeated cross-fit splits, growing-horizon asymptotics, and paired cluster
  bootstrap certification remain outside this release contract.
- External switching applications are empirical evaluations, not proofs of
  the estimators' superiority.
