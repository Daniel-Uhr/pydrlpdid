# pydrlpdid 0.9.1 validation report

**Validation date:** 2026-11-12
**Release state:** local release candidate for version 0.9.1; not published by this validation

## Scope of 0.9.1

Version 0.9.1 registers:

- public switching selectors for sustained versus onset entry, control pools,
  and entry- versus horizon-clean control windows;
- corrected placebo-history recursion;
- CCC1/CCC2-compatible application conventions;
- optional reference learners for cross-fitted DRLPDID;
- documentation of the boundary between horizon-specific DRLPDID and the
  complete CSX efficient moment system.

The release does not implement or claim a CSX-efficient system estimator.

## Automated validation

The complete local test suite was run from the package root with the source
tree on `PYTHONPATH`.

Result:

```text
87 passed, 2 skipped, 19 warnings
```

The warnings were expected contract warnings for deliberately small bootstrap
smoke tests, left-censored treatment examples, and deterministic rank
reduction tests. No test failed.

## Installation smoke test

`verify_install.py` reported:

```text
pydrlpdid version: 0.9.1
DRLPDID: pydrlpdid.drlpdid.DRLPDID
LPDID: pydrlpdid._lpdid_api.LPDID
Installation check passed.
```

## Scientific boundary

Passing the software tests validates the implemented API and numerical
contracts covered by those tests. It does not independently validate every
theoretical claim in the manuscript, establish semiparametric efficiency, or
replace the planned Monte Carlo and external-oracle comparisons.
