# pydrlpdid 0.12.1

`pydrlpdid` estimates local-projection Difference-in-Differences effects for
staggered absorbing adoption and sustained treatment switch-ins. The formal
API contains RA, IPW, IPT, DR-IPW, and DR-IPT estimators on one common
horizon-specific comparison stack, plus approximate balancing, augmented
approximate balancing, and cluster-cross-fitted orthogonal scores.

`pyFCDSB` provides fixed-composition bounds, conditional effects, and the
`EfficientDRLPDID` path-system estimator. See the
[0.11.1 migration guide](MIGRATION_0.11.1.md).

## Install

To install the 0.12.1 source in the current directory, run `python -m pip install .`.
Install the tagged GitHub release with

```bash
python -m pip install "git+https://github.com/Daniel-Uhr/pydrlpdid.git@v0.12.1"
```

On Windows, `py -3.10` can be used to select Python 3.10 explicitly:

```powershell
py -3.10 -m pip install "git+https://github.com/Daniel-Uhr/pydrlpdid.git@v0.12.1"
```

Alternatively, clone the project and install it from the repository folder:

```bash
git clone https://github.com/Daniel-Uhr/pydrlpdid.git
cd pydrlpdid
python -m pip install .
```

For an editable development installation with the test dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

`pydrlpdid` requires Python 3.9 or later. No machine-specific path is required.

## Minimal use

### Literature LP-DiD

`LPDID` is the package's single public implementation of the literature
benchmark and follows the functional pattern of `diff-diff.LPDiD`:

```python
from pydrlpdid import LPDID

result = LPDID(
    pre_window=5,
    post_window=10,
    control_group="clean",
    reweight=True,
    cluster="id",
).fit(
    df,
    outcome="y",
    unit="id",
    time="year",
    treatment="treated",
    covariates=["x1", "x2"],
)

print(result.summary())
event_study = result.to_dataframe()
pooled_pre_post = result.pooled
att = result.att
```

`LPDID` uses the same defaults as `diff-diff` 3.12:
`pre_window=2`, `post_window=0`, `control_group="clean"`, and
`reweight=False`. With `reweight=False`, the target is the variance-weighted
LP-DiD coefficient. With `reweight=True` and no controls it is the reweighted
ATT; with covariates, `ylags`, `dylags`, or `absorb`, it is regression
adjustment. `LPDID` also supports `no_composition`, `pmd`, custom
`pre_pooled`/`post_pooled` windows, `non_absorbing="first_entry"`, and
`non_absorbing="effect_stabilization"`.

`rank_deficient_action` is `"warn"`, `"error"`, or `"silent"`; every removed
column remains recorded in result metadata. `survey_design` is not yet
certified and raises explicitly. Following `diff-diff`, `LPDID` retains
overlapping outcome-change lags, including a mechanically zero
placebo when the regressor is the negative of that placebo outcome. This is
reported as a design convention and must not be interpreted as an empirical
pre-trend result. The RA method inside `DRLPDID` retains the same benchmark
convention. Propensity and doubly robust methods omit and report the overlap
instead.

### Doubly robust LP-DiD

Parametric propensity methods default to `propensity_score="cohort_interacted"`
and `dr_normalization="cohort"`. The augmented methods also default to
`or_slope_structure="calendar_interacted"`. Choose `propensity_score="cohort_fe"`
for cohort intercepts and shared slopes or `propensity_score="pooled"`
for a single intercept and shared slopes. See the
[0.12.0 migration guide](MIGRATION_0.12.0.md) for assumptions and the
exact settings to rerun previous specifications.
For the learner-based method, see the separate [DR-CrossFit settings](#cross-fitted-dr-score).

```python
from pydrlpdid import DRLPDID

result = DRLPDID(
    estimation_method="dr-ipt",
    pre_window=5,
    post_window=10,
    control_group="clean",
    cluster="id",
    inference="cluster",
    unsupported_event_policy="drop",
).fit(
    df,
    outcome="y",
    unit="id",
    time="year",
    treatment="treated",
    covariates=["x1", "x2"],
    ylags=1,
    dylags=1,
)

print(result.summary())
event_study = result.event_study
pooled = result.pooled
att = result.att
p_value = result.p_value
```

The causal score is always evaluated on reference dates containing at least
one eligible event and one clean control. With
`unsupported_event_policy="drop"` (default), events on dates without a clean
control are excluded and counted in `result.metadata["support_diagnostics"]`;
use `"error"` when changing the requested event population is unacceptable.

For `estimation_method="ra"`, the Dube et al. default is
`or_training_support="all_clean_controls"`: clean controls from dates without
an event may estimate the common covariate slopes, but never enter the ATT as
additional support. Set `or_training_support="event_dates"` for a strictly
matched RA benchmark. Propensity-based methods keep their nuisance scores on
event dates; auxiliary OR training is not yet certified for DR-IPW or DR-IPT.

`DRLPDID` uses the same public window defaults as the literature API:
`pre_window=2`, `post_window=0`, and `control_group="clean"`. Pass
`pre_window=None, post_window=None` explicitly to evaluate the full
data-supported grid. The default post-treatment scalar is the pooled ATT over
`h=0,...,post_window`; the pre row is a pooled placebo regression over the
requested leads, excluding the normalized base `h=-1`. Both `LPDID` and
`DRLPDID` support the same explicit aggregation vocabulary:

- `pooled`: one joint Dube et al. pooled-outcome regression on a complete
  common stack;
- `equal_horizon`: an equal-weighted average of separately estimated horizon
  effects;
- `event_weighted`: a horizon average weighted by eligible treated event
  rows, so every supported event-horizon observation receives equal weight;
- `all`: report all three summaries. The headline `result.att` remains the
  first requested method (`pooled` under `all` and by default).

`mean_horizons` remains accepted as a legacy spelling of `equal_horizon`. To
request all summaries on a specific post-treatment window:

```python
result = DRLPDID(
    estimation_method="dr-ipt",
    pre_window=5,
    post_window=10,
    aggregate_window=(0, 5),
    pre_aggregation="all",
    post_aggregation="all",
    inference="multiplier",
    seed=123,
).fit(
    df, outcome="y", unit="id", time="year",
    treatment="treated", covariates=["x1", "x2"],
)

aggregates = result.aggregates
comparison_att = result.aggregate("post", "event_weighted")
```

`event_weighted` is the natural common target for comparison with a simple
group-time ATT aggregation in Callaway--Sant'Anna and with treated-observation
aggregates in Gardner or Borusyak--Jaravel--Spiess, provided all methods use
the same sample, horizon window, support rule, and event weights. This is
comparability of target weighting, not a claim of numerical identity.
For `LPDID`, this comparison also requires `reweight=True`; the default
`reweight=False` retains the variance-weighted LP-DiD estimand within each
horizon. Neither linear aggregation by itself imposes fixed cohort
composition across horizons.
`equal_horizon` is useful when every event-time horizon should receive equal
policy weight, including summaries of an interaction-weighted Sun--Abraham
path. Each linear aggregate stores its realized `horizons` and `weights`.

`first_treat="first_treat"` remains accepted for panels that already contain
the adoption cohort (use 0 for never-treated units). Supplying both
`first_treat` and `treatment` triggers a consistency check.

## Sustained switch-ins

```python
result = DRLPDID(
    estimation_method="dr-ipt",
    pre_window=2,
    post_window=5,
    non_absorbing="effect_stabilization",
    stabilization_window=2,
    control_group="clean",
    history_policy="observed",
    inference="cluster",
).fit(
    df,
    outcome="y",
    unit="id",
    time="year",
    treatment="treatment",
    covariates=["x1", "x2"],
)
```

For the first-entry estimand:

```python
result = DRLPDID(
    estimation_method="dr-ipt",
    pre_window=2,
    post_window=5,
    non_absorbing="first_entry",
    control_group="clean",
    inference="cluster",
).fit(
    df, outcome="y", unit="id", time="year",
    treatment="treatment", covariates=["x1", "x2"],
)
```

The effect-stabilization design exposes three substantive sample choices.
They are not cosmetic options: changing any one changes the estimand or its
identifying comparison.

```python
# Dube et al. democracy application, CCC1
ccc1 = DRLPDID(
    estimation_method="dr-ipw",
    non_absorbing="effect_stabilization",
    stabilization_window=20,
    switch_in="onset",              # reversals after entry remain eligible
    control_pool="untreated_only",  # stable autocracies only
    control_window="entry",         # no conditioning on future treatment
)

# CCC2 changes only the clean-control reach to t+h
ccc2 = DRLPDID(
    estimation_method="dr-ipw",
    non_absorbing="effect_stabilization",
    stabilization_window=20,
    switch_in="onset",
    control_pool="untreated_only",
    control_window="horizon",
)
```

The formal equation-(13) defaults remain `switch_in="sustained"`,
`control_pool="stabilized_all"`, and `control_window="horizon"`. The three
selectors are rejected for absorbing and first-entry designs rather than
silently ignored. They are available in both `LPDID` and `DRLPDID` and are
stored in result metadata.

The compatibility defaults follow `diff-diff`: `history_policy="diff_diff"`
and `left_censoring="keep_as_control_after_L"`. For a design that must never
interpret an unobserved initial state as a transition, request
`history_policy="observed"` together with `left_censoring="error"` or
`"drop"`. This choice is recorded in result metadata.

## Advanced nuisance specifications

`covariates` supplies the same predetermined variables to both nuisance
models. The public fit vocabulary accepts `ylags=`, `dylags=`, and `absorb=`.
For diagnostics or research designs that require distinct bases, use
`ps_covariates=` and `or_covariates=` in `fit`. A generated outcome change or
target-period outcome level that is an algebraic component of a placebo is
omitted and recorded rather than used to manufacture a placebo fit. The older
constructor spelling `outcome_change_lags=` remains explicit only for
replication of pre-rc6 notebooks.

## Estimators and inference

- `ra`: regression adjustment;
- `ipw`: logit inverse-probability weighting;
- `ipt`: inverse-probability tilting;
- `dr-ipw`: logit-based doubly robust estimation;
- `dr-ipt`: doubly robust estimation with exact IPT weights;
- `ab-ipt`: regularized approximate inverse-probability tilting;
- `dr-ab-ipt`: outcome-regression-augmented approximate tilting;
- `dr-crossfit`: cross-fitted doubly robust score with explicit
  propensity and untreated-outcome learners.

For a logistic basis, `ipt` is the exact CBPS-DiD estimator of
[Li and Matsushita (2025)](https://arxiv.org/abs/2508.02097) applied to each
supported local horizon. It should not be counted as a separate estimator from
CBPS-DiD in benchmark tables. Exact `dr-ipt` uses an odds-weighted auxiliary outcome regression by default.
When the outcome basis is nested in the balancing basis,
`ipt` and `dr-ipt` are point-identical and share the same uncorrected influence
function. An independent published-formula oracle is included in
`tests/test_li_matsushita_cbps_oracle.py`.

`LPDID` is the Dube et al. literature estimator (`vw`, `rw`, and `ra`, selected
through `reweight` and the supplied controls). `DRLPDID` contains the article's
RA, IPW, IPT, DR-IPW, and DR-IPT extensions, together with
approximate-balancing and cross-fitted variants. They target the equally weighted ATT on
the same supported semiparametric stack; `DRLPDID` therefore does not expose a
binary `reweight` option. `dr-ipw` and `dr-ipt` carry the package's classical
parametric double-robustness claim without additional penalty-rate conditions.
RA, IPW, and IPT are single-model components and benchmarks.

For `dr-ipt` and `dr-ab-ipt`, the constructor option `outcome_regression="wls"`
is the default. It fits the outcome regression on eligible controls using the
same odds as the ATT score. With `dr-ipt` these are the exact IPT odds, and with
`dr-ab-ipt` they are the fitted approximate odds for that horizon. Set
`outcome_regression="ols"` to fit an unweighted control regression while keeping
the same ATT score weights. This setting also reproduces the outcome-regression
convention of `dr-ab-ipt` in 0.11.0. Inference uses the moments of the chosen
regression and accounts for estimated odds in the WLS regression. Weighted
centering and scaling with a QR solve stabilize the existing WLS objective.
Both regression options for augmented tilting use an analytic sandwich
Jacobian with numerical equilibration. For either DR-AB-IPT regression choice
the sandwich also propagates the empirical covariate
variances used in the penalty. Explicit OLS preserves the 0.11.0 point
estimates up to numerical tolerance, while its updated standard errors can
differ. `dr-ipw` continues to use OLS on eligible controls with logit odds in
the ATT score.

The two approximate-balancing methods require exactly one declared penalty
rule. `balance_penalty=lambda` is fixed: it stabilizes the weights and
`dr-ab-ipt` retains the outcome-regression route, but the propensity route is
not claimed. The theoretically certified alternative is
`balance_penalty_rate=(c,a)`, which sets `lambda_h=c*G_h**(-a)` using the
number of independent inference clusters in the local horizon. The rule
requires `c>0` and `a>0.5`. Under the documented fixed-dimensional, overlap,
and log-linear-odds assumptions, it restores the propensity route and
first-order equivalence to exact DR-IPT with the same outcome-regression
procedure. Both rules are scale invariant, penalize only covariate slopes,
and preserve exact intercept and calendar margins.

For a reference DR-AB-IPT analysis, specify `balance_penalty_rate=(1.0, 0.75)`
explicitly. It uses `G_h**(-0.75)` on each local horizon. Prespecify a fixed
grid such as `0.001`, `0.01`, `0.05`, and `0.1` for sensitivity analysis, and
compare the paths at the same covariates, risk sets and aggregation weights.
Report the differences in estimates and available intervals. The rate is a
reference specification under the regularity conditions above. Finite-sample
risk and coverage depend on the design. With a fixed penalty, OLS can also
show how the results depend on the control outcome regression while retaining
the approximate odds in the score. A penalty chosen after inspecting the
estimates or their intervals requires its own inferential justification.

```python
approximate = DRLPDID(
    estimation_method="ab-ipt",
    pre_window=5,
    post_window=25,
    balance_penalty=1e-3,  # fixed-penalty stability analysis
).fit(df, outcome="y", unit="id", time="year",
      treatment="treated", covariates=["x1", "x2"])

augmented = DRLPDID(
    estimation_method="dr-ab-ipt",
    outcome_regression="wls",  # default; use "ols" for an unweighted outcome regression
    pre_window=5,
    post_window=25,
    inference="cluster",
    balance_penalty_rate=(1.0, 0.75),  # lambda_h=G_h^(-3/4)
).fit(df, outcome="y", unit="id", time="year",
      treatment="treated", covariates=["x1", "x2"])
```

### Cross-fitted DR score

`dr-crossfit` accepts scikit-learn-compatible learner templates. The package
deep-copies each template within each fold, fits the propensity on the training
risk set, fits the outcome model on training clean controls only, and evaluates
the chosen DR contrast using out-of-fold predictions. Install the optional reference learner
dependency with `python -m pip install -e ".[crossfit]"`, or provide compatible
learners from another library.

For `dr-crossfit`, `propensity_score` selects the calendar columns supplied to
the propensity learner. A cohort is the entry date `g` in the local comparison,
including the date of an eligible re-entry.

| Propensity option | Calendar features supplied by the package |
| --- | --- |
| `"cohort_fe"` (default) | Entry-date indicators, as in earlier releases |
| `"cohort_interacted"` | Entry-date indicators and their interactions with the propensity covariates |
| `"pooled"` | The propensity design uses the supplied covariates with no automatic entry-date indicators or interactions |
| `"adaptive"` | Chooses among the three bases and the named `ps_candidates` inside grouped inner validation |

The setting supplies features to the learner. With a nonlinear learner, the
entry-date indicators can already allow relationships to vary by date. Use
`or_slope_structure="calendar_interacted"` to opt into outcome interactions
separately from the default outcome basis with calendar indicators.

The default `dr_normalization="global"` retains the Chang (2020) panel
score. With `dr_normalization="cohort"`, DR-CrossFit subtracts the
odds-weighted control mean of the residual outcome change from the entrant
mean within each cohort. In each cohort the control weights sum to one.
The horizon effect averages the contrasts using observed eligible-entrant
shares. The default `cohort_share_inference="estimated"` includes variation
in those shares in the influence function. Set
`cohort_share_inference="fixed"` to condition inference on the observed
shares. Both choices produce the same point estimate. With CR1, the
reference moment dimension is one control ratio per cohort plus one
aggregate moment for estimated shares, or two residual means per cohort
for fixed shares. Use `small_sample_correction="none"` for the unscaled
cluster covariance.

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor
from pydrlpdid import DRLPDID

crossfit = DRLPDID(
    estimation_method="dr-crossfit",
    pre_window=5,
    post_window=10,
    cluster="state",
    cross_fit_folds=5,
    cross_fit_seed=2026,
    ps_learner=HistGradientBoostingClassifier(max_iter=100),
    or_learner=HistGradientBoostingRegressor(max_iter=100),
    pscore_trim=0.01,  # explicit sensitivity choice; None means no clipping
    inference="multiplier",
    bootstrap_weights="webb",
    n_bootstrap=999,
    seed=2027,
).fit(
    df, outcome="y", unit="county", time="year",
    treatment="treated", covariates=["x1", "x2"],
)
```

An explicit integer `cross_fit_seed` is required. The fold member is the
declared inference cluster (`state` above), or the
physical panel unit when `cluster=None`. One allocation is frozen before
nuisance fitting and reused for every horizon; rows are never split locally.
To replay a prespecified partition, supply `fit(..., cross_fit_fold="fold")`
with zero-based integer labels constant within the original inference
cluster. Every specified fold must be represented in the input panel.
The point functional remains doubly robust. Root-cluster DML inference requires
both nuisance estimates to obey the stated consistency and product-rate
conditions; cross-fitting alone does not provide uniformly valid inference
when one nuisance converges to an arbitrary misspecified limit. Propensity
clipping is never hidden: `pscore_trim=None` is the default and a boundary
prediction then fails explicitly.

The certified result uses a prespecified single split and a fixed finite set
of horizons. Population double robustness of the score must not be read as a
generic DML inference theorem under one arbitrarily misspecified nuisance.

Learners follow the scikit-learn protocol. The propensity learner must provide
`fit()` and `predict_proba()` with a class labelled 1; the untreated-outcome
learner must provide `fit()` and `predict()`. Pipelines and tree ensembles can
therefore be used. With small panels, regularized logistic regression and a
low-dimensional spline or ridge outcome regression are usually more stable
than an unrestricted tree. Any outcome-informed tuning must occur inside the
training complement of each outer fold (or be prespecified); tuning once on
the full panel leaks information into held-out predictions.

The optional `pydrlpdid.learners` module supplies a conservative reference
pair for small panels. `NaturalSplineRidge` keeps intercept and binary calendar
indicators linear and expands only continuous design columns. Preprocessing is
fitted inside each outer training complement.

```python
from pydrlpdid import DRLPDID
from pydrlpdid.learners import NaturalSplineRidge, make_ridge_logit

result = DRLPDID(
    estimation_method="dr-crossfit",
    cross_fit_folds=3,
    cross_fit_seed=77,
    ps_learner=make_ridge_logit(seed=2026, C=1.0),
    or_learner=NaturalSplineRidge(spline_df=4, alpha=10.0),
    pscore_trim=0.02,
).fit(
    df, outcome="y", unit="id", time="year", treatment="treated",
    covariates=["x1", "x2"], ylags=4,
)
```

Fold selection must use only design support, never estimates or outcomes. A
valid allocation keeps both local classes in the relevant training complements
and represents the calendar levels needed by the chosen nuisance designs.
If no allocation satisfies these conditions, reduce the fold count, simplify
the time basis, or report the horizon as unsupported.

### Grouped nested validation for DR-CrossFit

To tune a nuisance inside the package, supply a named mapping in
`ps_candidates` or `or_candidates` in place of its fixed learner. Each outer
training complement gets its own inner cross-validation by physical unit or
the declared inference cluster. Calendar effects, rank selection and learner
preprocessing are fitted separately inside each inner training split.
Propensity candidates are scored by log loss. Outcome candidates are scored by
mean squared prediction error among controls. The winner for each role is
refitted on the corresponding outer training complement. Candidate settings
must be specified independently of the outer held-out predictions.
With a fixed propensity specification, all its candidates share the same
feature basis. With `propensity_score="adaptive"`, inner validation ranks
bases and learners by propensity log loss on common rows. The outcome basis
is set independently and its candidates are ranked by prediction loss among
controls. Selection uses the outer training complement. Where an outer
prediction date is missing from that complement, the affected cohort bases
are ineligible and the audit records why.

```python
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from pydrlpdid import DRLPDID
from pydrlpdid.learners import NaturalSplineRidge, make_ridge_logit

result = DRLPDID(
    estimation_method="dr-crossfit",
    propensity_score="adaptive",
    dr_normalization="cohort",
    or_slope_structure="calendar_interacted",
    inference="cluster",
    cross_fit_folds=3,
    cross_fit_seed=77,
    inner_cv_folds=2,
    ps_candidates={
        "ridge_logit": make_ridge_logit(seed=77, C=1.0),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=77,
        ),
    },
    or_candidates={
        "spline_ridge": NaturalSplineRidge(spline_df=4, alpha=10.0),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=10, random_state=77,
        ),
    },
).fit(df, outcome="y", unit="id", time="year", treatment="treated",
      covariates=["x1", "x2"], ylags=4)
```

`result.metadata["nuisance_diagnostics"][h]["cross_fit_inner_cv_by_fold"]`
records choices, losses and validation support for horizon `h`. The grouped
propensity audit also records the selected basis and each eligible basis's
validation losses when using adaptive selection. Overlap and adequate
first-stage fits still govern interpretation and inference. The grouped
procedure targets retrospective comparisons at observed dates, including
staggered adoption. A chronological forecast exercise needs time-ordered
splits based on the last date used by each horizon-specific outcome and by
its features. It also needs a calendar representation that can predict dates
absent from training. With treatment reversals, also account for the date at
which eligibility of the treatment path is observed. Generic row-wise
cross-validation inside a supplied learner can mix the same panel unit across
inner training and validation.
Grouped nested tuning supports `inference="cluster"` and
`inference="multiplier"`. Paired cluster bootstrapping with tuning requires
keeping all resampled copies of each source cluster together in the folds.

For parametric `DRLPDID` methods, `inference="cluster"` is the stacked
M-estimation sandwich. The
bread is the inverse Jacobian of the complete nuisance-and-ATT moment system;
the meat is formed from cluster-summed empirical scores. The default
`small_sample_correction="cr1"` multiplies the variance by
`G/(G-1) * (n-1)/(n-K)`, using the effective parameter count `K` of the method
actually fitted. Set it to `"none"` for the uncorrected sandwich. Pointwise
tests use Student `t` reference tails with `G-1` degrees of freedom. The bread,
meat provenance, parameter count, cluster count, Jacobian rank, and condition
number are audited by tests and compact diagnostics are retained in metadata.
For `dr-crossfit`, inference instead uses the out-of-fold orthogonal-score
influence contribution, summed at the declared cluster level; CR1 counts only
the target moment (`K=1`), not an undefined number of learner parameters.

`LPDID(small_sample_correction="method_default")` reproduces the
method-specific `diff-diff` covariance convention; explicit `"cr1"` and
`"none"` remain available.

`DRLPDID` distinguishes failures to fit the point estimate from unavailable
inference on a fitted estimate.

- If a horizon's point fit fails, `horizon_failure_policy="error"` raises
  by default. With `"continue"`, the failed horizon keeps a NaN estimate and
  `horizon_status="failed"`. The exception is recorded in
  `result.metadata["failed_horizons"]` and later horizons are attempted.
- With `horizon_failure_policy="continue"`, a failed pooled pre- or
  post-treatment fit leaves the event-study results available and retains a
  row with `aggregate_status="failed"` and NaN estimates and intervals.
  `result.aggregate("post", "pooled")` returns the requested post row with
  `failure_type` and `failure_message`. See
  `result.metadata["failed_aggregates"]` for all failed pooled summaries.
- For `dr-ipt` and `dr-ab-ipt`, with either WLS or OLS, a fitted horizon whose
  inference fails a numerical or support check retains its estimate with
  `horizon_status="point_only"`. Its standard error, p-value and confidence
  limits are unavailable. Read `inference_unavailable_reason` in the event-study
  table and `result.metadata["inference_unavailable_horizons"]` for the recorded
  reasons. This status applies with either failure policy.

Examples of guarded cases are a single treated cluster, effectively all
control odds mass in one cluster at machine precision, a singular Jacobian
and degenerate influence contributions. A horizon that passes these checks
still requires a credible comparison and enough independent information for
the asymptotic approximation.

For a fitted horizon, inspect `result.metadata["nuisance_diagnostics"][h]`:

- `tilting_treated_cluster_count` and `tilting_control_cluster_count` count
  distinct clusters in each arm. `tilting_control_cluster_ess` and
  `tilting_max_control_cluster_share` use odds mass summed within each control
  cluster. In finite samples unequal odds generally put ESS below the number
  of control clusters, so use those quantities as distinct diagnostics.
- `tilting_marginal_disjoint_reference_cells` counts reference dates at which
  at least one numeric propensity covariate has disjoint ranges across arms.
  `tilting_marginal_outside_mean_reference_cells` counts dates where at least
  one treated covariate mean falls outside the corresponding control range.
  These are marginal checks. Assess joint support on the full design.
- `tilting_or_weighted_condition`, `sandwich_jacobian_raw_condition`, and
  `sandwich_jacobian_condition`, when available, describe the numerical
  conditioning of the regression and the sandwich before and after
  equilibration. Assess overlap separately from numerical convergence.

A linear aggregate over a declared window uses its original horizons and
weights. If a required point fit failed, the aggregate is unavailable. If all
points are available and at least one required horizon has only a point estimate,
the point aggregate is available and its interval is unavailable. See
`result.metadata["inference_unavailable_scalars"]` for aggregate-level reasons. The
simultaneous band for the whole event path is unavailable when it contains a
`point_only` horizon. A paired cluster bootstrap cannot replace guarded
inference on that horizon.

```python
result = DRLPDID(
    estimation_method="dr-ipt",
    pre_window=5,
    post_window=25,
    horizon_failure_policy="continue",
).fit(
    df,
    outcome="y",
    unit="id",
    time="year",
    first_treat="first_treat",
    covariates=["x1", "x2"],
)

print(result.event_study[["horizon", "estimate", "se", "horizon_status"]])
print(result.metadata["inference_unavailable_horizons"])
```

`cluster` may equal the panel-unit column or name a coarser grouping such as
state for a county panel. Coarser clustering is accepted only when each panel
unit is nested in exactly one cluster. For example, estimate county outcomes
with `unit="county_fips"` and request state inference with
`cluster="state_fips"`; pydrlpdid sums county influence functions within state
and uses the realized number of states for degrees of freedom. Units that move
between clusters and missing cluster labels are rejected.

Version 0.9.2 exposes the joint event-study inference objects directly:

```python
vcov = result.event_study_vcov
unit_if = result.influence_functions
cluster_if = result.cluster_influence_functions
cr1 = result.small_sample_correction_details
```

Rows and columns of `event_study_vcov` are the reported lead and lag horizons,
excluding the normalized reference period. Under analytic cluster inference,
if `Psi` is `cluster_influence_functions`, then
`event_study_vcov = Psi.T @ Psi` on horizons with available inference.
Its diagonal therefore equals the squared
standard errors in `result.event_study`. `influence_functions` has one row per
physical panel unit. Summing those rows by the cluster declared in `.fit()`
reproduces `cluster_influence_functions`. These are finite-sample-scaled
contributions tied to the fitted clustering convention, not independent
observations or a license to change the cluster level after estimation.

With `inference="cluster_bootstrap"`, `event_study_vcov` is instead the sample
covariance of the jointly successful full event paths retained in
`result.bootstrap_draws`. The analytic sandwich remains available separately
as `result.analytic_event_study_vcov`. A draw that does not estimate the whole
reported event path is excluded from this joint covariance, and the joint
success count is recorded in bootstrap metadata. Failed, unsupported and
`point_only` horizons have explicit NaN covariance rows and columns.

`small_sample_correction_details` reports both CR1 conventions. For horizon
`h`, the variance multiplier is
`c_h = G_h/(G_h-1) * (n_h-1)/(n_h-K_h)` and the corresponding influence/SE
multiplier is `sqrt(c_h)`. The table records `n_h`, `G_h`, `K_h`, both factors,
and whether the correction applies to the active covariance. It does not
rescale paired-bootstrap covariance a second time.

For `dr-crossfit`, a coarser cluster must be declared when fitting—not only
constructed afterward—so all observations from the same inference cluster
remain in the same fold. The exposed unit contributions are useful for audits
and valid nested aggregation, but they do not retroactively repair folds that
split a cluster.

Inference options are:

- `cluster`: analytic cluster-robust inference (default);
- `multiplier`: pointwise inference plus simultaneous event-study bands;
- `cluster_bootstrap`: paired cluster resampling with full re-estimation.

Multiplier weights are selected with `bootstrap_weights="rademacher"`,
`"mammen"`, or `"webb"`. Stochastic procedures record their seed, requested
replications, and bootstrap diagnostics. Observation-level HC inference is
not exposed because it ignores within-unit serial dependence in panel data.
In `0.9.2`, `cluster_bootstrap` remains explicitly experimental; use at least
999 replications for reported work and inspect its success diagnostics.

The legacy `horizons=(-5, 10)` syntax and tuple-valued `post_window=(0, 10)`
remain available for replication code. New code should use `pre_window`,
integer `post_window`, and `aggregate_window`.

See `FORMAL_SPEC_0.9.2.md`, `theory/THEORY_DR_AB_IPT_0.9.0.md`,
`theory/THEORY_DR_CROSSFIT_0.9.0.md`, and `RUN_REPLICATION.md`.

## License

MIT License.
