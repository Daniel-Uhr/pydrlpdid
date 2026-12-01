# Migrating to pydrlpdid 0.11.1

The core LP-DiD estimators keep their imports.

```python
from pydrlpdid import DRLPDID, LPDID
```

`EfficientDRLPDID` and `EfficientDRLPDIDResults` are available from
`pyFCDSB` 0.0.2 with its `efficient` extra and a compatible local
`pydrlpdid` distribution.

```python
from pyfcdsb import EfficientDRLPDID, EfficientDRLPDIDResults
```

The estimator retains its `post` and `all` options and its cell-effect,
influence, and covariance results. For a local wheel installation, replace the
paths in this command with the two wheel locations.

```powershell
python -m pip install "C:/path/to/pydrlpdid-0.11.1-py3-none-any.whl" "C:/path/to/pyfcdsb-0.0.2-py3-none-any.whl[efficient]"
```

Scripts that load a serialized result saved by an earlier distribution should
use that distribution to read it and recompute it under the new import for
future use. The earlier FCDSB and CATT moves are documented in the
[0.11.0 migration guide](MIGRATION_0.11.0.md).
