"""Minimal post-installation check for pydrlpdid 0.12.1."""

from __future__ import annotations

import sys

import pydrlpdid
from pydrlpdid import DRLPDID, LPDID

EXPECTED_VERSION = "0.12.1"


def main() -> int:
    version = getattr(pydrlpdid, "__version__", "unknown")
    print(f"pydrlpdid version: {version}")
    print(f"loaded from: {pydrlpdid.__file__}")
    print(f"DRLPDID: {DRLPDID.__module__}.{DRLPDID.__name__}")
    print(f"LPDID: {LPDID.__module__}.{LPDID.__name__}")
    if version != EXPECTED_VERSION:
        print(f"ERROR: expected version {EXPECTED_VERSION}", file=sys.stderr)
        return 1
    if any(hasattr(pydrlpdid, name) for name in ("EfficientDRLPDID", "EfficientDRLPDIDResults")):
        print("ERROR: efficient path-system classes belong to pyfcdsb.", file=sys.stderr)
        return 1
    print("Installation check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
