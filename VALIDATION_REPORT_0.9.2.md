# pydrlpdid 0.9.2 validation report

**Validation date:** 2026-11-15  
**Release state:** locally validated version 0.9.2; not published by this validation

## Scope

Version 0.9.2 exposes the joint inferential objects needed to audit event-study
uncertainty and construct valid linear combinations of horizon estimates:

- horizon-by-horizon active covariance;
- analytic cluster-sandwich covariance retained separately;
- physical-unit and declared-cluster influence contributions;
- joint paired-cluster-bootstrap event paths and their covariance; and
- horizon-specific CR1 dimensions and variance/standard-error factors.

The release does not alter the causal estimands, treatment-path rules, nuisance
models, or identifying assumptions certified in version 0.9.1.

## Automated validation

The complete local test suite was run from the package root with the source
tree on `PYTHONPATH`:

```text
97 passed, 2 skipped, 24 warnings in 63.61s
```

The warnings were expected contract warnings for deliberately short bootstrap
smoke tests, left-censored treatment examples, unsupported long horizons, and
deterministic rank-reduction tests. No test failed.

The ten new covariance-contract tests verify:

1. covariance labels and exclusion of the normalized reference horizon;
2. equality between analytic covariance and the cross-product of declared-
   cluster influence contributions;
3. equality between covariance diagonals and squared event-study standard
   errors for both `DRLPDID` and `LPDID`;
4. exact aggregation of physical-unit contributions to a coarser declared
   cluster;
5. paired-bootstrap covariance reconstructed from stored jointly successful
   event paths for both `DRLPDID` and `LPDID`;
6. explicit missing rows and columns for unsupported horizons; and
7. PMD normalization and defensive result copies; and
8. absence of hidden event-study surfaces under `only_pooled=True` for both
   public estimator classes.

## Installation and wheel validation

`verify_install.py` reported version 0.9.2 and the expected public estimator
classes. A wheel was built without downloading dependencies, installed into a
clean temporary target, and imported from that target successfully.

Artifact:

```text
dist/pydrlpdid-0.9.2-py3-none-any.whl
size: 96,563 bytes
sha256: ee9f263dfe62e83a7e35b652a7136a1cb3c950763b8c0ebcbb4a8332e79ed83f
```

## Inferential contract

For analytic inference, the active event covariance is the cross-product of
the cluster-summed, finite-sample-scaled influence matrix. Its diagonal is
therefore exactly the event-study variance. The physical-unit contributions
sum to this matrix under the cluster declared during fitting.

For paired cluster bootstrap, the active covariance is computed from draws in
which the complete estimable event path succeeds. The original analytic
sandwich remains separately available. CR1 is not applied again to the
bootstrap covariance.

## Scientific boundary

Passing these tests validates the implemented covariance and exposure
contracts. It does not establish new identification, semiparametric
efficiency, universal bootstrap validity, or empirical superiority of any
estimator. Those claims require their own theory, Monte Carlo design, and
external replication evidence.

