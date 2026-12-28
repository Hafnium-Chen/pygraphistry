"""The polars-gpu target needs cuDF-Polars, not the cudf package."""
import sys
import types
from typing import Any

from graphistry.compute.gfql import cudf_compat


def test_the_version_gate_works_without_the_cudf_package(monkeypatch: Any) -> None:
    fake = types.ModuleType("cudf_polars")
    fake.__version__ = "26.10.00"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf_polars", fake)
    monkeypatch.setitem(sys.modules, "cudf", None)  # ``import cudf`` raises
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == (26, 10)
    finally:
        cudf_compat.cudf_version.cache_clear()
