import numpy as np
import pandas as pd
import pytest

from pydrlpdid import LPDID


def _staggered_support_panel() -> pd.DataFrame:
    paths = {
        "a": [0, 1, 1, 1, 1],
        "b": [0, 0, 1, 1, 1],
        "c": [0, 0, 0, 1, 1],
        "d": [0, 0, 0, 0, 0],
    }
    effects = {"a": 1.0, "b": 2.0, "c": 10.0, "d": 0.0}
    rows = []
    for unit, path in paths.items():
        for period, treated in enumerate(path):
            rows.append(
                {
                    "id": unit,
                    "t": period,
                    "D": treated,
                    "y": float(period) + effects[unit] * treated,
                }
            )
    return pd.DataFrame(rows)


def _fit(data: pd.DataFrame, minimum: int):
    return LPDID(
        pre_window=2,
        post_window=0,
        control_group="clean",
        reweight=True,
        min_cell_controls=minimum,
        post_aggregation=("pooled", "event_weighted"),
    ).fit(
        data,
        outcome="y",
        unit="id",
        time="t",
        treatment="D",
    )


def test_min_cell_controls_drops_only_under_supported_subset_rule():
    data = _staggered_support_panel()
    default = _fit(data, 1)
    supported = _fit(data, 2)

    default_h0 = default.event_study.loc[
        default.event_study["horizon"].eq(0)
    ].iloc[0]
    supported_h0 = supported.event_study.loc[
        supported.event_study["horizon"].eq(0)
    ].iloc[0]

    assert default_h0["n_event_rows"] == 3
    assert supported_h0["n_event_rows"] == 2
    assert default_h0["estimate"] == pytest.approx(13.0 / 3.0)
    assert supported_h0["estimate"] == pytest.approx(1.5)

    diagnostics = supported.metadata["support_diagnostics"][0]
    assert supported.metadata["min_cell_controls"] == 2
    assert diagnostics["n_event_dates_excluded"] == 1
    assert diagnostics["excluded_event_dates"] == (3,)
    assert diagnostics["n_event_rows_excluded"] == 1
    assert diagnostics["n_control_rows_excluded"] == 1

    pooled = supported.scalars.loc[
        supported.scalars["aggregation"].eq("pooled")
    ].iloc[0]
    event_weighted = supported.scalars.loc[
        supported.scalars["aggregation"].eq("event_weighted")
    ].iloc[0]
    assert np.isfinite(pooled["estimate"])
    assert event_weighted["estimate"] == pytest.approx(1.5)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_min_cell_controls_requires_a_positive_integer(value):
    with pytest.raises(ValueError, match="min_cell_controls"):
        LPDID(min_cell_controls=value)
