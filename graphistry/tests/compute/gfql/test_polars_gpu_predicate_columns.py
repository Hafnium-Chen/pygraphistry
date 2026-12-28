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
