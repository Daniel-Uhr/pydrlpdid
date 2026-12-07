# Migrating to pydrlpdid 0.12.0

## Propensity score and outcome regression

For propensity-based parametric methods, `propensity_score` takes the values below. A cohort is the entry date in the local comparison. With switching, a country can contribute multiple eligible entries.

| Option | Intercept | Covariate slopes |
| --- | --- | --- |
| `"cohort_interacted"` (default) | By cohort | By cohort |
| `"cohort_fe"` | By cohort | Shared across cohorts |
| `"pooled"` | Shared across cohorts | Shared across cohorts |

The three doubly robust parametric methods also default to
`or_slope_structure="calendar_interacted"`. Pass `or_slope_structure="common"` to
share control-regression slopes while keeping cohort intercepts. Changing the
propensity option alone does not change the outcome basis or the clean-control
rules. The standalone `LPDID` and regression adjustment keep their existing
specifications. The normalization option applies to the parametric propensity
methods.

The default `dr_normalization="cohort"` normalizes control odds within each cohort and
weights each comparison by its share of eligible treated entries. For the
0.11.3 nuisance and score conventions, select the following:

```python
DRLPDID(
    estimation_method="dr-ipw",
    propensity_score="cohort_fe",
    or_slope_structure="common",
    dr_normalization="global",
)
```

For exact or approximate tilting, preserve the original regression type and
penalty choices when replicating previous results.

## DR-CrossFit

`dr-crossfit` defaults to `propensity_score="cohort_fe"`, which keeps the
entry-date indicators used in earlier releases. Set
`propensity_score="cohort_interacted"` to add interactions of the entry-date
indicators with the propensity covariates. The `"pooled"` option supplies the
declared propensity covariates with no automatic entry-date indicators.
`or_slope_structure="calendar_interacted"` remains a separate opt-in for the
outcome learner. Every learner candidate for a given role uses the same
feature basis within each split.

The learner-based method continues to use the Chang (2020) score and rejects
`dr_normalization`. The calendar options govern the nuisance features.
Grouped nested tuning keeps cluster members together and selects each learner
inside its outer training complement. This applies to retrospective estimation
at observed dates. Prospective exercises require chronological validation
with training information available at the forecast date and a calendar basis
that can handle dates absent from training.

## Example

```python
from pydrlpdid import DRLPDID

result = DRLPDID(
    estimation_method="dr-ipw",
    pre_window=5,
    post_window=10,
    control_group="clean",
    cluster="id",
    inference="cluster",
    horizon_failure_policy="continue",
).fit(
    df,
    outcome="y",
    unit="id",
    time="year",
    treatment="treated",
    covariates=["x1_pre", "x2_pre"],
)

print(result.summary())
```

Supply predetermined covariates in the appropriate row of the input panel.
When the design requires (X_{g-1}), construct calendar lags before calling
`fit`. The propensity option does not change covariate timing.

For a sustained switch-in, pass `non_absorbing="effect_stabilization"`,
`stabilization_window=L`, `switch_in="sustained"`, `control_pool="untreated_only"`
and `control_window="horizon"`. The eligibility rules and the assumptions about
past exposure are separate from the propensity specification. The local
duration rule itself does not exactly match a unit's complete earlier history.

## Statistical interpretation

Write $R=\Delta_hY-m_{0,g,h}(X)$. The local DR score subtracts the
weighted mean of $R$ among controls from its mean among entrants.
The control weights are proportional to $\omega_{g,h}(X)=e_{g,h}(X)/(1-e_{g,h}(X))$.
If the outcome model is correct, the conditional mean of the control residual
is zero. If the odds have the correct shape within the cohort, the weighted
control covariate distribution recovers the entrant covariate distribution.
Either route also requires the design's causal identification assumptions.

For each horizon the interacted specification approximates
`Pr(entry at g | eligible for the local comparison, g, X)`. Restricting
slopes to be equal assumes a common relationship between covariates and the
log odds of entry. Pooling the intercept as well specifies the same entry
probability at the same covariate values across the admitted cohorts. These
restrictions concern selection into treatment and allow heterogeneous effects.

With separate normalization, any common multiplicative factor in the odds
within a cohort cancels. A pooled logit fit can nevertheless distort the
slopes when cohort-specific intercepts differ. For example, let two equally
weighted cohorts have intercepts `-log(4)` and 0, and let the coefficient on
a binary covariate be `log(4)` in both cohorts. If the covariate is
equiprobable in both cohorts, the pooled probabilities at 0 and 1 are 0.35 and
0.65. The implied odds ratio is `(13/7)^2`, about 3.45, while the true
within-cohort odds ratio is 4.

Sharing correctly restricted nuisance coefficients can improve finite-sample
stability and reduce nuisance estimation error. With both nuisance models
correct and regular, the same locally normalized orthogonal score has the
same first-order influence function under either parameterization. Smaller
propensity models offer no universal improvement in ATT precision. Valid
causal comparisons still require the identifying assumptions and overlap in
the declared risk set.

For exact IPT, cohort interactions impose balance on the corresponding
within-cohort moments. Its equality with augmented IPT requires the outcome
basis to lie in the balanced span, with compatible normalization. With a
fixed positive approximate-balancing penalty, use the
outcome-regression route to robustness unless a separate argument establishes
the relevant limiting balance. A vanishing-penalty specification retains the
regularity requirements on overlap and the nuisance models.
