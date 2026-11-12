# Controlled validation report: `dr-crossfit`

Date: 2026-11-11  
Package line: `pydrlpdid` 0.9.0 working tree  
Status: implementation and conditional theory complete; Bacon pilot complete

## Implemented target and score

`estimation_method="dr-crossfit"` evaluates the cross-fitted Chang (2020)
panel score on the same supported local-horizon stack as the established
`DRLPDID` methods. The numerator is divided by the number of eligible local
event rows, so the target is the event-row-weighted supported ATT at each
horizon. It does not redefine the target through the fold allocation.

For every held-out local row, the propensity is learned from all training
risk-set rows and the untreated-outcome regression is learned from training
clean controls only. The point estimate uses only out-of-fold nuisance
predictions. The finite-dimensional treated-share correction is included in
the influence contribution.

## Leakage controls

- A single fold allocation is frozen before horizon estimation.
- The fold member is the physical unit, or the declared coarser inference
  cluster when `cluster=` is supplied.
- Every local row of that member, across reference dates and horizons, stays
  in one fold.
- Learner templates are deep-copied independently inside every fold; failure
  to isolate a template is an error.
- Formula construction, rank reduction, fitting, and learner tuning use the
  training complement. An unseen held-out design level is a support failure.
- An explicit integer `cross_fit_seed` is required.

## Inference

The local-row score contributions are summed within the declared inference
cluster before covariance estimation. Pointwise inference, linear horizon
aggregates, and multiplier simultaneous bands therefore retain cross-horizon
dependence. `small_sample_correction="cr1"` counts the one target moment, not
an undefined number of flexible-learner parameters.

Propensity clipping is not hidden. `pscore_trim=None` leaves predictions
unchanged and fails if a prediction reaches one; a positive trim in `(0,0.5)`
is an explicit fixed sensitivity choice and its clipping count is reported.

The point functional is doubly robust. Root-cluster DML inference additionally
requires nuisance consistency and the documented product-rate condition. The
implementation does not claim that cross-fitting alone yields valid inference
when one nuisance converges to an arbitrary misspecified limit.

## Recorded audit trail

Results retain the exact cluster-to-fold mapping, fold counts, fold seed,
learner classes and available shallow hyperparameters, active-fold training
counts, out-of-fold propensity log loss, control-only outcome MSE, raw and
clipped propensity ranges, clipping count, and fold-specific retained and
dropped nuisance columns.

## Oracles and regression tests

The added tests verify:

1. the point estimate and cluster influence payload against a direct manual
   calculation on repeated local rows;
2. exact two-period equality with `diff-diff`'s `chang_panel_score` and
   `chang_panel_score_augmented` for identical out-of-fold predictions;
3. one common fold allocation at a coarser cluster level;
4. finite point estimates and standard errors over an absorbing event path;
5. equality of analytic and Webb-multiplier point estimates/standard errors;
6. explicit learner, seed, fold, and clipping validation;
7. paired cluster bootstrap without an artificial scalar aggregate;
8. preservation of missing inference for the normalized base period.

Full local suite after the 0.9.0 closure: **118 passed**. Existing warnings are the
previously documented smoke-test/bootstrap and rank/support warnings; no test
failed.

## Scope not certified

- No claim is made yet for a preferred learner library or tuning rule.
- No repeated-split aggregation has been implemented; one prespecified split
  is used and fully recorded.
- No automatic overlap trim or data-dependent trim selection is implemented.
- Generic two-period score parity and the Bacon pilot against parametric
  DR-IPW/DR-IPT are complete. The pilot found no DR-CrossFit efficiency gain
  in that small/sparse application and exposed learner sensitivity.
- The implementation does not establish empirical superiority, uniform
  validity with a growing horizon set, or double-robust inference under global
  misspecification of one nuisance.

## Completed empirical gate

The Bacon pilot used a prespecified small learner library, fixed support,
fixed folds, and identical horizon/aggregation targets. It compared RA,
DR-IPW, DR-IPT, DR-AB-IPT, and DR-CrossFit using overlap, OOF loss, point
estimates, cluster standard errors, simultaneous bands, failures, and runtime.
No learner or trim was selected according to significance. Its application
report is stored outside the package under
`06_applications/bacon_dr_crossfit_pilot_2026-11-11/PILOT_REPORT.md`.
