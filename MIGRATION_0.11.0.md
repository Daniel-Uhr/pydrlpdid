# Migrating to pydrlpdid 0.11.0

This guide documents the 0.11.0 imports. See the
[0.11.1 migration guide](MIGRATION_0.11.1.md) for `EfficientDRLPDID`.

The LP-DiD estimators stay in `pydrlpdid`:

```python
from pydrlpdid import DRLPDID, EfficientDRLPDID, LPDID
```

Install the separate `pyFCDSB` distribution for the bounds engine, its
first-stage adapter or conditional effects. Change the corresponding imports:

```python
from pyfcdsb import FCDSB, DRLPDIDCATT, from_diff_diff
```

Use `pyFCDSB[catt]` for conditional effects. The extra uses `pydrlpdid` 0.11.x
for nuisance estimation. FCDSB can consume explicit supported-cell estimates
without the LP-DiD package. The public cell effects, influence contributions
and covariance on `EfficientDRLPDID` results remain available for downstream
work. The old import paths were removed in 0.11.0.

Archived scripts that import from the old namespace need their original
package version to reproduce their environment. Old serialized result
objects also refer to the original namespace. Recompute them under the
migrated imports when moving an existing workflow to the new releases.
