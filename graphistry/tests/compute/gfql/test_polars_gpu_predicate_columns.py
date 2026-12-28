"""A polars-gpu filter keeps columns cuDF-Polars cannot hold off the GPU."""
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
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


HOLDABLE = ["bool", "int8", "int16", "uint64", "float32", "string", "date", "datetime", "duration", "decimal", "list", "struct"]
UNHOLDABLE = ["categorical", "enum", "null", "binary", "object", "array", "time", "int128", "list-of-categorical", "struct-with-categorical",
              "list-of-struct", "list-of-list", "list-of-string", "struct-of-struct", "struct-of-decimal",
              "struct-of-list-of-struct", "list-of-list-of-struct", "list-of-struct-of-list"]


def column(pl: Any, kind: str) -> Any:
    texts = ["a", "b", "a"]
    dtype, values = {
        "bool": (pl.Boolean, [True, False, True]), "int8": (pl.Int8, [1, 2, 1]), "int16": (pl.Int16, [1, 2, 1]),
        "uint64": (pl.UInt64, [1, 2, 1]), "float32": (pl.Float32, [1.0, 2.0, 1.0]), "string": (pl.String, texts),
        "date": (pl.Date, [date(2026, 1, 1)] * 3), "datetime": (pl.Datetime("us", "UTC"), [datetime(2026, 1, 1, tzinfo=timezone.utc)] * 3),
        "duration": (pl.Duration("us"), [timedelta(seconds=1)] * 3), "decimal": (pl.Decimal(10, 2), [Decimal("1.25")] * 3),
        "list": (pl.List(pl.Int64), [[1], [2], [1]]), "struct": (pl.Struct({"c": pl.String}), [{"c": v} for v in texts]),
        "categorical": (pl.Categorical, texts), "enum": (pl.Enum(["a", "b"]), texts), "null": (pl.Null, [None] * 3),
        "binary": (pl.Binary, [b"a", b"b", b"a"]), "object": (pl.Object, [object(), object(), object()]),
        "array": (pl.Array(pl.Int64, 2), [[1, 2], [3, 4], [5, 6]]), "time": (pl.Time, [time(1), time(2), time(1)]),
        "int128": (pl.Int128, [1, 2, 1]), "list-of-categorical": (pl.List(pl.Categorical), [[v] for v in texts]),
        "struct-with-categorical": (pl.Struct({"c": pl.Categorical}), [{"c": v} for v in texts]),
        "list-of-struct": (pl.List(pl.Struct({"k": pl.Int64})), [[{"k": 1}], [], None]),
        "list-of-list": (pl.List(pl.List(pl.Int64)), [[[1]], [], None]), "list-of-string": (pl.List(pl.String), [[v] for v in texts]),
        "struct-of-struct": (pl.Struct({"c": pl.Struct({"k": pl.Int64})}), [{"c": {"k": 1}}, {"c": None}, None]),
        "struct-of-decimal": (pl.Struct({"c": pl.Decimal(10, 2)}), [{"c": Decimal("1.25")}, {"c": None}, None]),
        "struct-of-list-of-struct": (pl.Struct({"c": pl.List(pl.Struct({"k": pl.Int64}))}), [{"c": [{"k": 1}]}, {"c": []}, None]),
        "list-of-list-of-struct": (pl.List(pl.List(pl.Struct({"k": pl.Int64}))), [[[{"k": 1}]], [], None]),
        "list-of-struct-of-list": (pl.List(pl.Struct({"c": pl.List(pl.Int64)})), [[{"c": [1]}], [], None]),
    }[kind]
    return pl.Series("v", values, dtype=dtype)


def gpu_target(monkeypatch: Any) -> List[List[Any]]:
    """Run the GPU branch on the CPU; return the dtypes of every plan it would have sent to the device."""
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    sent: List[List[Any]] = []

    def collect(plan: Any, **kwargs: Any) -> Any:
        sent.append(list(plan.collect_schema().dtypes()))
        return plan.collect()

    monkeypatch.setattr(lazy, "active_target", lambda: lazy.ExecutionTarget.GPU)
    monkeypatch.setattr(lazy, "collect_active", collect)
    monkeypatch.setattr(predicates, "_filter_small_equalities", lambda *a: None)
    monkeypatch.setattr(predicates, "_filter_eager_equalities", lambda *a: None)
    return sent


@pytest.mark.parametrize("kind", HOLDABLE + UNHOLDABLE)
def test_an_unread_column_of_each_dtype(monkeypatch: Any, kind: str) -> None:
    """A dtype cudf-polars holds goes up with the frame; any other stays on the host and only the mask is computed on the device."""
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    frame = pl.DataFrame([pl.Series("id", [1, 2, 3]), column(pl, kind)])
    sent = gpu_target(monkeypatch)
    out = predicates.filter_by_dict_polars(frame, {"id": 2})
    assert out["id"].to_list() == [2] and out.schema == frame.schema
    assert sent == [[pl.Int64, frame.schema["v"]] if kind in HOLDABLE else [pl.Boolean]]


@pytest.mark.parametrize("kind, value", [("categorical", "a"), ("enum", "a"), ("time", time(1)), ("binary", b"a"), ("int128", 1)])
def test_a_read_column_cudf_polars_cannot_hold_sends_no_plan(monkeypatch: Any, kind: str, value: Any) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    frame = pl.DataFrame([pl.Series("id", [1, 2, 3]), column(pl, kind)])
    expected = predicates.filter_by_dict_polars(frame, {"v": value})
    sent = gpu_target(monkeypatch)
    out = predicates.filter_by_dict_polars(frame, {"v": value})
    assert out.to_dicts() == expected.to_dicts() and sent == []


@pytest.mark.parametrize("dtype, value", [("Int64", "x"), ("Boolean", "x"), ("String", 1)])
def test_an_empty_frame_behaves_as_on_the_cpu_engine(monkeypatch: Any, dtype: str, value: Any) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    frame = pl.DataFrame(schema={"v": getattr(pl, dtype)})

    def outcome() -> Any:
        try:
            return "answers", predicates.filter_by_dict_polars(frame, {"v": value}).schema
        except Exception as error:  # noqa: BLE001 - the same refusal is what is compared
            return "raises", type(error)

    on_cpu = outcome()
    sent = gpu_target(monkeypatch)
    assert outcome() == on_cpu and sent == []


@pytest.mark.parametrize("where", [{"nope": 1}, {"id": 2**70}, {"nope": 1, "keep": 1}], ids=["absent-column", "beyond-int64", "absent-and-keep"])
def test_a_predicate_that_reads_no_column_sends_no_plan(monkeypatch: Any, where: Any) -> None:
    """Such a filter lowers to a constant; on Polars < 1.36 its plan would keep every column of the frame."""
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql.lazy.engine.polars import predicates
    from graphistry.compute.gfql.strictness import strictness_scope

    frame = pl.DataFrame([pl.Series("id", [1, 2, 3]), pl.Series("keep", [1, 1, 0]), column(pl, "binary")])
    with strictness_scope("quiet"):  # as in a query, where an absent column is null
        expected = predicates.filter_by_dict_polars(frame, where)
        sent = gpu_target(monkeypatch)
        out = predicates.filter_by_dict_polars(frame, where)
    assert out.height == expected.height == 0 and out.schema == frame.schema and sent == []


@pytest.mark.parametrize("kind", ["binary", "object", "categorical"])
def test_the_mask_plan_holds_only_the_predicate_columns(monkeypatch: Any, kind: str) -> None:
    pl = pytest.importorskip("polars")
    from graphistry.compute.gfql import lazy
    from graphistry.compute.gfql.lazy.engine.polars import predicates

    frame = pl.DataFrame([pl.Series("id", [1, 2, 3]), pl.Series("keep", [1, 1, 0]), column(pl, kind)])
    plans: List[str] = []
    gpu_target(monkeypatch)

    def collect(plan: Any, **kwargs: Any) -> Any:
        plans.append(plan.explain(optimized=False))
        return plan.collect()

    monkeypatch.setattr(lazy, "collect_active", collect)
    out = predicates.filter_by_dict_polars(frame, {"id": 2, "keep": 1})
    assert out["id"].to_list() == [2] and out.schema == frame.schema
    assert len(plans) == 1 and '"v"' not in plans[0] and '"keep"' in plans[0]
