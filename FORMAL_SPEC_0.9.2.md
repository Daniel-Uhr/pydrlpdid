# Formal implementation contract — pydrlpdid 0.9.2

This document supplements `FORMAL_SPEC_0.9.1.md`. The estimands, treatment-path
rules, nuisance models, moment equations, and aggregation definitions of 0.9.1
remain unchanged. Version 0.9.2 changes the public inferential outputs and
their audit contract; it does not introduce a new causal estimator.

## Horizon set and normalization

Let \(\mathcal H\) be the requested event-time grid and \(b\) the displayed
normalization. Public influence and covariance objects are indexed by
\(\mathcal H\setminus\{b\}\). For PMD baselines, the internal comparison may
use several pre-treatment periods, while \(h=-1\) remains the displayed
normalization and is excluded. Unsupported or failed non-reference horizons
remain present as all-missing columns and covariance rows; they are never
silently removed from the requested grid.

## Unit and cluster influence contributions

For an identified horizon \(h\), let \(\widehat\psi_{ih}\) denote the
normalized contribution of physical panel unit \(i\), after the selected
finite-sample scaling. If inference cluster \(g\) contains a nested set of
panel units \(\mathcal I_g\), the exposed cluster contribution is

\[
\widehat\Psi_{gh}=\sum_{i\in\mathcal I_g}\widehat\psi_{ih}.
\]

`result.influence_functions` stores \(\widehat\psi_{ih}\), and
`result.cluster_influence_functions` stores \(\widehat\Psi_{gh}\). Thus, for
analytic cluster and multiplier inference,

\[
\widehat V_{h\ell}=\sum_{g=1}^{G}
\widehat\Psi_{gh}\widehat\Psi_{g\ell}.
\]

`result.event_study_vcov` stores this labeled matrix, and
\(\widehat V_{hh}=\widehat{se}(\widehat\theta_h)^2\) is a tested invariant.
The contributions use the cluster and correction declared at fit time. They
are not iid observations and do not justify arbitrary post-estimation
reclustering.

## CR1 convention

For local horizon sample size \(n_h\), cluster count \(G_h\), and effective
parameter count \(K_h\), the CR1 variance factor is

\[
c_h=\frac{G_h}{G_h-1}\frac{n_h-1}{n_h-K_h}.
\]

Influence contributions and standard errors are multiplied by
\(\sqrt{c_h}\). `result.small_sample_correction_details` reports both
`variance_factor = c_h` and `se_factor = sqrt(c_h)`, together with
\(n_h,G_h,K_h\) and the active covariance source. With correction `none`, both
factors are one whenever the horizon is identified.

## Paired cluster bootstrap covariance

Let \(\widehat\theta_h^{*(r)}\) be the full-reestimation estimate in paired
cluster draw \(r\). The public joint covariance uses only the set
\(\mathcal R_J\) of draws in which every estimable public horizon succeeds:

\[
\widehat V^*_{h\ell}=\frac{1}{|\mathcal R_J|-1}
\sum_{r\in\mathcal R_J}
(\widehat\theta_h^{*(r)}-\bar\theta_h^*)
(\widehat\theta_\ell^{*(r)}-\bar\theta_\ell^*).
\]

The retained paths are available as `result.bootstrap_draws`, and this matrix
is `result.event_study_vcov` when `inference="cluster_bootstrap"`. The original
sample analytic sandwich remains in `result.analytic_event_study_vcov`.
Bootstrap covariance is not multiplied by CR1 a second time. Marginal scalar
bootstrap summaries continue to use their documented successful-draw sets;
the stricter joint set is specific to the event-path covariance.

## Cross-fitting and coarser clusters

For `dr-crossfit`, the declared inference cluster determines the outer-fold
grouping. All rows from a cluster are assigned to the same fold. Exposed
physical-unit contributions sum to the declared cluster contribution, but a
post-hoc aggregation cannot make a fit valid when the original folds split
dependent units. Researchers needing state-level inference from county data
must therefore set `cluster="state"` at fit time.

## Runtime invariants

The 0.9.2 validation suite checks that:

1. the reference horizon is absent from every public inferential surface;
2. unit contributions aggregate exactly to declared-cluster contributions;
3. analytic covariance equals the cluster contribution cross-product;
4. covariance diagonals equal the event-study squared standard errors;
5. paired-bootstrap covariance equals the covariance of stored joint draws;
6. CR1 variance factors equal squared SE factors;
7. result properties return defensive copies; and
8. failed or unsupported horizons remain explicit missing rows and columns;
   and
9. `only_pooled=True` hides inferential event surfaces together with the
   event-study table.

