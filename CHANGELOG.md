# Changelog

## 0.12.1

- Add opt-in cohort normalization for DR-CrossFit and conditional inference
  with the observed cohort shares. The default global Chang score is unchanged.
- Add adaptive choice of the propensity basis using common, cluster-grouped
  inner validation samples and expose the choice and losses in fit diagnostics.
- Accept a predeclared, cluster-constant outer fold column for reproducibility.

## 0.12.0

- Expose three parametric propensity designs with cohort-interacted slopes as the default.
- Normalize odds within cohort and aggregate by eligible treated entries by default.
  The parametric augmented methods default to cohort-interacted outcome regressions.
- Expose opt-in entry-date interactions and a pooled propensity feature basis
  for `dr-crossfit`. Keep `propensity_score="cohort_fe"` as its default and use
  the chosen feature basis for every candidate within a nuisance role.
  DR-CrossFit retains the Chang score and grouped nested tuning.
- Document the explicit settings for the 0.11.3 specification.

## 0.11.3

- Refine the target solve when the initial analytic cluster sandwich fails
  its componentwise residual check. The correction uses the same Jacobian
  and keeps the rank, conditioning, and residual criteria.
- Honor `horizon_failure_policy="continue"` when a pooled aggregate fails to
  fit. Keep the event-study results and report the failed aggregate with its
  reason.

## 0.11.2

- Exact and approximate DR tilting use a centered weighted QR regression
  and an analytic, equilibrated sandwich. The outcome-regression basis,
  comparison sample, and balance penalty remain user-controlled.
- Finite tilting estimates with unavailable inference are reported as
  `point_only`. The result records the reason and leaves the corresponding
  interval, influence contributions and covariance entries unavailable.
  A complete fixed-horizon aggregate can keep its point without an interval.
  When any horizon is `point_only`, the full-path multiplier band is
  unavailable. Paired cluster bootstrap respects the original inference
  availability.
- Tilting diagnostics report concentration by independent cluster and
  empirical marginal support by reference date.

## 0.11.1

- Move `EfficientDRLPDID` and `EfficientDRLPDIDResults` to `pyFCDSB` 0.0.2.
  Import both from `pyfcdsb`. See `MIGRATION_0.11.1.md`.
- Add `outcome_regression="wls"` or `"ols"` to the two doubly robust tilting
  methods. WLS is the default for both `dr-ipt` and `dr-ab-ipt` and uses each
  method's own odds. Inference accounts for the dependence of the WLS regression
  on the estimated odds. For both DR-AB-IPT regression choices, the sandwich
  also propagates the empirical covariate variances in the penalty metric.
- For the outcome-regression convention used by `dr-ab-ipt` in 0.11.0, set
  `outcome_regression="ols"`. When comparing exact and approximate balance at
  a common unweighted regression, specify `"ols"` for both.

## 0.11.0

- Move `FCDSB`, its `from_diff_diff` adapter, and the `DRLPDIDCATT` estimator to
  the separate `pyFCDSB` distribution. Import them from `pyfcdsb`.
- Keep `LPDID`, `DRLPDID`, and `EfficientDRLPDID` in the core distribution.
  EfficientDRLPDID continues to expose the cell effects, cluster contributions
  and covariance needed for downstream applications. See `MIGRATION_0.11.0.md`.

## 0.10.1

- Uses covariates in their supplied units for the `EfficientDRLPDID` PT-All
  kernel and its bandwidth, in both absorbing and observed-path designs.
  Supply standardized covariates to reproduce the previous kernel scale.
- Adds opt-in `placebo_window` for absorbing adoption. Reports pre-treatment
  diagnostics and joint event-study covariance with the post-treatment path.
  The post-treatment aggregates and cell surfaces keep their existing scope.

## 0.10.0 — Experimental Post-History and FCDSB

This is a historical development entry. The experimental interfaces below
moved to `pyFCDSB` in 0.11.0 and 0.11.1.

- Adds the experimental estimator-agnostic `FCDSB` post-estimation layer for
  fixed-composition dynamic ATT paths in absorbing staggered-adoption designs.
- Requires explicit fixed cohort weights, a researcher-supplied curvature
  bound, the observed calendar endpoint, and certification that valid support
  closure has been exhausted. There is no hidden or data-selected tail bound.
- Exposes the supported-cell loading matrix `L`, innovation loading matrix
  `B`, conditional identified sets, finite-contrast support values, joint
  influence transformations, and simultaneous outer confidence bands.
- Rejects switch-ins, negative event time, internal gaps, overlap/control or
  numerical failures, and any missing cell not certified as calendar-future.
- Extends `EfficientDRLPDIDResults` with supported-cell influence functions,
  cluster-aggregated cell contributions, and their joint covariance matrix.

- Adds an explicit, backward-compatible pre-entry history route to
  `EfficientDRLPDID(pt_assumption="post")` through
  `time_varying_covariates`, `covariate_lags`, `outcome_lags`,
  `outcome_change_lags`, and `treatment_lags`.
- Interprets every lag as a strictly positive position in the ordered panel,
  so contemporaneous and post-entry variables cannot enter silently.
- Keeps legacy `covariates=` time invariant and rejects time-varying histories
  for `pt_assumption="all"` and the absorbing `first_treat=` interface until
  their separate theory and covariance estimation are certified.
- Adds cell-level history labels, complete-history counts, missingness policy,
  composition-inference metadata, manual DR-score tests, anti-leakage tests,
  and backward-compatibility tests.
- The first implementation uses the full-sample degree-one nuisance basis.
  Flexible/cross-fitted histories remain a documented future extension and
  are not implied by this release candidate.
- Hardens the experimental route by rejecting `switch_in="onset"`, nonzero
  nonabsorbing anticipation, missing clusters, and nonconsecutive calendars.
- Replaces silent nuisance fallbacks with
  `nuisance_failure={"error","constant"}`. History defaults to fail-closed;
  the explicit constant ratio is `n_event/n_control`, never an arbitrary one.
- Allows `ratio_clip=None` for no clipping and reports raw ratio ranges,
  clipping shares, rank, conditioning, nuisance models, and fallback reasons
  by cell. The metadata never equates a clipped ratio with a correct ratio.
- Exposes `result.cell_attempts`, preserving every attempted reference/horizon
  cell with an identified/unsupported status and a machine-readable reason.
- Removes and reports history columns that are constant on a cell's actual
  event/control risk set before nuisance fitting. In particular,
  `treatment_lags=(1,)` is structurally zero for sustained entries versus
  stable-zero controls and no longer causes a rank fallback.
- Adds internal cluster-level nuisance cross-fitting for the same
  `EfficientDRLPDID-Post` estimator through `nuisance_folds` and
  `nuisance_random_state`. The default `nuisance_folds=1` preserves the
  full-sample route exactly; folds of two or more are restricted to sustained
  observed paths and fail closed on training support or rank failure.
- Freezes one seeded cluster split across every cell and horizon, uses
  training-complement preprocessing and nuisance fits, and estimates each
  cell from global out-of-fold score/event totals rather than a mean of fold
  ratios. Intercept-only histories bypass cross-fitting exactly.
- Exposes `fold_assignments`, cell/fold `nuisance_diagnostics`, and conservative
  cross-fit metadata. No learner-object API or `All-History` cross-fitting is
  introduced.
- Treats an explicitly declared intercept-only nuisance exactly as the control
  mean and `n_event/n_control`, including the one-control case, rather than as
  a fallback from a failed richer basis.
- Adds opt-in `cell_failure_policy="drop_design"` for a separately labelled
  supported-composition ATT. Only outcome-free support/design failures may be
  excluded; every exclusion is recorded and outcome-dependent failures remain
  fail-closed. The default full-composition policy remains `"error"`.
- Adds pre-nuisance `min_cell_controls` (integer, default one). Higher values
  define an explicit supported-composition restriction, record every cell
  excluded below the threshold, and leave the algebraically valid one-control
  case available under the default.

## 0.9.2

- Adds the separate public `EfficientDRLPDID` estimator with internal
  `pt_assumption={"post","all"}` choices. `post` is the just-identified
  path-specific DR boundary; `all` combines the declared finite moment
  dictionary within each reference-date/horizon cell before aggregation.
- Reproduces the absorbing `EfficientDiD`/CSX boundary under aligned inputs,
  including the complete PT-All dictionary, degree-one sieve nuisances,
  conditional `Omega*(X)`, signal-preserving ridge GLS, and unit-level EIFs.
- Extends the system to repeated nonabsorbing switch-ins with stable-zero
  controls, event-share aggregation, and inference that sums repeated event
  contributions within the physical panel unit or declared higher cluster.
- Exposes `cell_effects`, `moment_weights`, and `condition_diagnostics` on
  `EfficientDRLPDIDResults`. Continuous-covariate PT-All estimates are labeled
  as efficient within the declared finite primitive span; unrestricted global
  semiparametric efficiency is not claimed.
- Keeps every requested `EfficientDRLPDID` horizon explicit. Unsupported
  horizons and their covariance rows are missing, and scalar post summaries
  require the complete requested window instead of silently changing target.
- Exposes `result.event_study_vcov`, a labeled horizon-by-horizon covariance
  matrix that excludes the normalized reference period. Its diagonal is
  tested against the squared event-study standard errors.
- Exposes finite-sample-scaled `result.influence_functions` at the physical
  panel-unit level and `result.cluster_influence_functions` after aggregation
  to the cluster declared at fit time.
- Retains `result.analytic_event_study_vcov` when paired cluster bootstrap is
  active, so analytic and resampling uncertainty remain distinguishable.
- Makes paired cluster bootstrap store jointly successful full event paths in
  `result.bootstrap_draws` and compute the active event-study covariance from
  those same draws.
- Adds `result.small_sample_correction_details`, reporting horizon-specific
  sample dimensions, cluster counts, parameter counts, CR1 variance and
  standard-error factors, and the covariance source actually used.
- Keeps failed and unsupported horizons explicit as NaN rows and columns in
  every inferential surface rather than silently changing the event path.
- Keeps `only_pooled=True` semantically clean by hiding event-study influence
  and covariance objects together with the event-study table.
- Adds covariance-contract tests for DRLPDID, LPDID, coarser clustering,
  multiplier inference, paired bootstrap, PMD normalization, and defensive
  result copies.

## 0.9.1

- Exposes the application-level switching selectors `switch_in`,
  `control_pool`, and `control_window` in both `LPDID` and `DRLPDID`.
  Their formal defaults remain sustained entry, all stabilized local stayers,
  and horizon-specific control cleanliness.
- Rejects non-default switching selectors outside the effect-stabilization
  design instead of silently ignoring them, and records every selector in
  result metadata.
- Corrects the placebo-history recursion from `max(L,j)` to `L+j-1` periods
  and matches the CCC1/CCC2 democracy specifications in Dube et al. to
  numerical precision.
- Documents the scikit-learn learner contract for `dr-crossfit` and the need
  to perform outcome-informed tuning inside each outer training fold.
- Adds optional public reference learners in `pydrlpdid.learners`: an
  unweighted L2-logit propensity model and a ridge-regularized natural-spline
  outcome model that leaves binary calendar indicators linear.
- Adds a critical equivalence-and-efficiency assessment that separates local
  DR score identities from the complete CSX efficient moment system and
  records the additional theory required for a nonabsorbing path-system
  extension.

## 0.9.0

- Adds `estimation_method="dr-crossfit"` with explicit
  scikit-learn-compatible propensity and untreated-outcome learner templates.
- Freezes one balanced, cluster-cohesive fold allocation and reuses it across
  all horizons; every local row of a unit or coarser inference cluster remains
  in the same fold.
- Implements the cross-fitted Chang panel score, event-row normalization, and
  cluster-summed influence contributions for pointwise and multiplier
  inference.
- Requires any propensity clipping to be declared through `pscore_trim` and
  records raw/clipped overlap, OOF loss, fold sizes, retained nuisance bases,
  learner classes, seeds, and the exact fold allocation.
- Adds an optional `crossfit` dependency group for reference scikit-learn
  learners while retaining a dependency-light learner protocol.
- Allows paired cluster bootstrap when no scalar aggregate was requested and
  preserves the normalized base period as inference-free (`se` and interval
  fields remain missing).

- Adds `ab-ipt` and `dr-ab-ipt` methods with either an explicit fixed
  `balance_penalty` or a deterministic
  `balance_penalty_rate=(constant, exponent)`.
- Regularizes only covariate slopes, preserves exact intercept and calendar
  margins, and scales the ridge metric to be invariant to covariate units.
- Includes the regularized tilting equation in the stacked cluster sandwich
  and reports imbalance, effective-sample-size, overlap, and optimizer
  diagnostics. Inference is conditional on the fixed penalty.
- Documents and proves that fixed-penalty `dr-ab-ipt` is outcome-regression
  robust but does not inherit the propensity route. The certified cluster-rate
  schedule uses `lambda_h=c G_h^{-a}`, with `a>1/2`, to recover that route and
  exact-DR-IPT first-order inference under the stated assumptions.
- Adds complete conditional theory notes for DR-AB-IPT and DR-CrossFit,
  including existence, uniqueness, remainder identities, cluster inference,
  counterexamples, and explicit non-results.
- Adds `horizon_failure_policy={"error","continue"}` to `DRLPDID`.
  The default remains fail-closed. The opt-in continuation policy records
  certified nuisance-estimation and inference failures as explicit NaN event-
  study rows and continues to later horizons.
- Records `horizon_status`, `failure_type`, and `failure_message` on the event
  path and stores structured `failed_horizons` diagnostics in result metadata.
- Excludes failed horizons from multiplier simultaneous bands. Linear scalar
  summaries spanning a failed horizon remain unavailable rather than silently
  changing their horizon set.

## 0.8.1

- Separates supported treated-event dates from auxiliary outcome-regression
  training dates.
- Makes `DRLPDID(estimation_method="ra")` follow the Dube et al. regression-
  adjustment convention by default: the ATT is evaluated on event dates with
  clean controls, while all eligible clean controls may train the common-slope
  counterfactual model.
- Adds `or_training_support={"method_default","event_dates",`
  `"all_clean_controls"}` and `unsupported_event_policy={"drop","error"}`.
- Keeps propensity scores and DR scores on supported event dates; auxiliary OR
  training is not yet certified for DR-IPW or DR-IPT.
- Reports requested, supported, and unsupported treated events separately from
  auxiliary OR rows and includes them in the stacked cluster influence function.
- Makes the RA path retain the Dube/diff-diff placebo-lag convention so RA is
  comparable over both pre- and post-treatment horizons; propensity and doubly
  robust methods retain the stricter overlap-omission diagnostic.

## 0.8.0rc7

- Adds one common pre/post aggregation API to `LPDID` and `DRLPDID`:
  `pooled`, `equal_horizon`, `event_weighted`, and `all`.
- Keeps `pooled` as the diff-diff-compatible default and preserves
  `mean_horizons` as a legacy alias for `equal_horizon`.
- Adds treated-event weighting for comparisons with estimators that report an
  overall ATT over supported treated event-horizon observations.
- Combines cluster influence functions using the declared horizon weights,
  retaining cross-horizon covariance; paired cluster bootstrap refits and
  recomputes the weights.
- Exposes all requested rows through `result.aggregates` and a named selector
  `result.aggregate(window, aggregation)`, while retaining `result.pooled`.
- Records the horizon set, realized weights, weight basis, and primary
  post-treatment aggregation in result metadata.

## 0.8.0rc6

- Aligns the public `DRLPDID` design vocabulary with `LPDID`: window defaults
  `pre_window=2`, `post_window=0`, clean controls, cluster degrees of freedom,
  rank-deficiency policy, and `fit(..., ylags=, dylags=, absorb=)`.
- Keeps the semiparametric distinction explicit: `DRLPDID` has no binary
  `reweight` flag; `estimation_method` selects RA, IPW, IPT, DR-IPW, or DR-IPT
  on the common eligible-entry ATT stack.
- Makes `inference="cluster"` an auditable stacked M-estimation sandwich and
  records Jacobian, score, cluster, and variance diagnostics.
- Corrects CR1 to use the effective parameter count of the method actually
  fitted rather than an artificial common full-DR reference dimension.
- Adds explicit `df_convention="cluster"`, `rank_deficient_action`,
  `only_event`, and `only_pooled` behavior.
- Uses the literature-compatible history boundary convention by default while
  retaining the stricter observed-history policy as an explicit option.
- Extends placebo-overlap protection to generated target-period outcome levels.

## 0.8.0rc5

- Makes `LPDID` the single public literature-benchmark estimator, with the
  constructor and `fit` vocabulary validated against `diff-diff` 3.12.
- Removes the separate public `LPDiD` name and the former estimand-oriented
  public constructor. The computational engine is now private implementation.
- Keeps `DRLPDID` as the only public extension surface for RA, IPW, IPT,
  DR-IPW, and DR-IPT.
- Migrates examples, installation checks, tests, and current replication
  scripts so user-facing code imports only `LPDID` and `DRLPDID`.

## 0.8.0rc4

- Supports analytic, multiplier, and paired-bootstrap inference at a coarser
  cluster level when panel units are strictly nested in clusters (for example,
  counties nested in states).
- Relabels panel units when resampling a coarse cluster more than once.
- Adds deterministic rank reduction for exactly collinear LPDID linear designs;
  the treatment coefficient must remain identified.
- Validates direct state clustering against manual county influence-function
  aggregation in the Cengiz et al. minimum-wage application.
- Adds `LPDiD`, a `diff-diff` 3.12-compatible facade, while retaining `LPDID`
  as the explicit estimand-oriented engine and `DRLPDID` as the semiparametric
  extension.
- Matches `diff-diff` event paths and pooled pre/post estimates for VW, RW,
  and RA under absorbing, first-entry, and effect-stabilization designs.
- Adds compatible `pmd`, `no_composition`, `ylags`, `dylags`, absorbed factors,
  custom pooled windows, output aliases, and rank-deficiency actions.
- Corrects first-entry membership: treated entries must remain treated through
  the target horizon and controls must never have entered treatment through
  that horizon. Pooled outcomes now require every requested target outcome.
- Keeps the `diff-diff` mechanically zero placebo convention when an included
  outcome-change lag is the negative of the placebo outcome only in `LPDiD`;
  native `LPDID` omits and records overlapping controls by default.
- Exposes `rank_deficient_action={"warn","error","silent"}` and records every
  deterministically removed design column.

## 0.8.0rc3

- Makes `small_sample_correction="cr1"` the default for DRLPDID and LPDID;
  the only alternative is the uncorrected cluster sandwich (`"none"`).
- Uses Student `t` reference tails with target-specific `G-1` degrees of
  freedom for analytic event-study and aggregate inference.
- Uses one common full-DR CR1 reference dimension across the five DRLPDID
  estimators, preserving the IPT/DR-IPT identity under a nested OR basis.
- Records cluster counts, degrees of freedom, and critical values in reported
  analytic results; the normalized base period now carries no inference.

## 0.8.0rc2

- Adds a diff-diff-compatible public surface with `pre_window`, integer
  `post_window`, `control_group="clean"`, `cluster`, and binary `treatment`.
- Infers the largest data-supported event-time grid when windows are omitted;
  preserves `horizons=` and tuple-valued `post_window` for legacy replication.
- Exposes pre/post aggregate tables and `att`, `se`, `p_value`, `conf_int`, and
  `to_dataframe()` result aliases.
- Exposes `non_absorbing="first_entry"` alongside effect stabilization.
- Exposes Rademacher, Mammen, and Webb multiplier weights and adds paired
  cluster bootstrap with explicit success diagnostics. Cluster bootstrap is
  marked experimental pending a larger outer coverage experiment.
- Requires an explicit `post_aggregation` whenever a nondefault
  `aggregate_window` is requested.

## 0.8.0rc1

- Separates observed treatment history from the explicit `diff_diff`
  compatibility convention; initial treated levels are never inferred to be
  switch-ins under the default.
- Replaces the ambiguous left-censoring `keep` option with
  `keep_as_control_after_L` and preserves the old spelling only as a deprecated
  alias in the panel utility.
- Makes the common OR slope the default and exposes calendar-interacted slopes
  by name.
- Uses one RA design for point estimation and influence-function inference.
- Applies optional CR1 scaling to the complete cluster influence function.
- Adds multiplier inference for both pooled and mean-of-horizons scalars.
- Enforces the configured Jacobian condition-number limit.
- Reports local propensity, control-odds, effective-sample-size, rank, and
  small-sample diagnostics.
- Exposes optional separate PS and OR covariate bases and a concise
  `outcome_change_lags` option.
- Prevents placebo regressions from conditioning on generated outcome changes
  that are algebraic components of the placebo dependent variable.
- Adds deterministic four-scenario Monte Carlo validation with recorded seeds,
  failures, timing, bias, variance, RMSE, coverage, and interval length.

## 0.7.2

- Separates the literature estimator `LPDID-RA` from the formal common-stack
  estimator `DRLPDID-RA` in result metadata and all replication files.
- Routes the Bacon and Dube-compatible benchmark paths through the native
  Dube et al. regression-adjustment sample instead of the formal
  propensity-supported stack.
- Adds multiplier-bootstrap simultaneous bands to `LPDID` using its own
  cluster influence functions.
- Renames the RA member of the formal Monte Carlo and switching designs to
  `DRLPDID-RA`; its formula and supported stack are unchanged.
- Does not alter the 0.7.1 DRLPDID point estimators, convergence gates,
  treatment-history rules, or covariance formula.

## 0.7.1

- Aligns finite-sample output with the article's cluster influence-function
  formula by removing the representation-dependent CR1 degrees-of-freedom
  factor.
- Makes cluster-robust standard errors invariant to algebraically redundant
  nuisance blocks.
- Requires IPT and DRLPDID-IPT to agree in both point estimates and
  influence-function standard errors when their retained bases are nested.
- Updates the three complete replication notebooks and gives Monte Carlo
  checkpoints a package-and-settings signature with atomic writes.
- Does not change any formal point estimator, target population, supported stack,
  treatment-history rule, or public API.

## 0.7.0

- Aligns the public API with the two formal designs in the article.
- Uses one common supported reference-date stack across the five local ATT
  estimators.
- Adds deterministic rank reduction for all local nuisance designs.
- Tightens IPT acceptance to the solved balancing moments.
- Certifies the IPT–DRLPDID-IPT point-estimate identity under nested retained
  bases.
- Uses the measured retained-basis imbalance and fitted outcome coefficients
  to certify numerical IPT–DRLPDID-IPT discrepancies, avoiding a scale-free
  false failure at floating-point precision.
- Keeps normalized or unsupported horizons outside simultaneous bands.
- Keeps incomplete prespecified post windows out of scalar output.
- Fixes paired cluster bootstrap handling when no scalar term is requested.
- Adds a dedicated absorbing-adoption Monte Carlo driver for `N=500`.
- Adds complete Bacon and formal switching replication notebooks.

Version 0.7.0 does not add alternative treatment-history estimands or public
nuisance-model options.
