"""A polars-gpu filter keeps columns cuDF-Polars cannot hold off the GPU."""
from typing import Any, List

import pytest


@pytest.mark.parametrize("kind", ["categorical", "enum", "null"])
def test_gpu_predicate_sends_only_its_own_columns(monkeypatch: Any, kind: str) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    dtype = {"categorical": pl.Categorical, "enum": pl.Enum(["a", "b"]), "null": pl.Null}[kind]
    values: List[Any] = [None, None, None] if kind == "null" else ["a", None, "b"]
    frame = pl.DataFrame({"id": [7, 8, 7], "value": pl.Series(values, dtype=dtype)})
    sent: List[List[Any]] = []

    def collect(plan: Any, **kwargs: Any) -> Any:
        sent.append(list(plan.collect_schema().dtypes()))
        return plan.collect()

    monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
    monkeypatch.setattr(lazy, "collect_active", collect)
    monkeypatch.setattr(predicates, "_filter_small_equalities", lambda *a: None)
    monkeypatch.setattr(predicates, "_filter_eager_equalities", lambda *a: None)
    out = predicates.filter_by_dict_polars(frame, {"id": 7})
    assert out.equals(frame.filter(pl.col("id") == 7)) and out.schema == frame.schema
    assert sent == [[pl.Boolean]]


def test_gpu_filter_of_an_empty_frame_sends_no_plan(monkeypatch: Any) -> None:
    """An empty wavefront may compare a Boolean column with text, which cudf-polars cannot cast; there is nothing to compute."""
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    frame = pl.DataFrame(schema={"id": pl.Int64, "type": pl.String, "r": pl.Boolean})

    def collect(plan: Any, **kwargs: Any) -> Any:
        raise AssertionError("a plan was sent to the GPU")

    monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
    monkeypatch.setattr(lazy, "collect_active", collect)
    out = predicates.filter_by_dict_polars(frame, {"type": "X", "r": "edge-value"})
    assert out.equals(frame) and out.schema == frame.schema


@pytest.mark.parametrize("kind", ["categorical", "enum"])
def test_gpu_filter_on_a_column_cudf_polars_cannot_hold_runs_on_the_host(monkeypatch: Any, kind: str) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    dtype = pl.Categorical if kind == "categorical" else pl.Enum(["a", "b"])
    frame = pl.DataFrame({"id": [1, 2, 3], "value": pl.Series(["a", "b", "a"], dtype=dtype)})

    def collect(plan: Any, **kwargs: Any) -> Any:
        raise AssertionError("a plan reading the column was sent to the GPU")

    monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
    monkeypatch.setattr(lazy, "collect_active", collect)
    monkeypatch.setattr(predicates, "_filter_small_equalities", lambda *a: None)
    monkeypatch.setattr(predicates, "_filter_eager_equalities", lambda *a: None)
    out = predicates.filter_by_dict_polars(frame, {"value": "a"})
    assert out["id"].to_list() == [1, 3] and out.schema == frame.schema
