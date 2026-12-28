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


def test_the_version_gate_reads_a_cudf_that_offers_only_a_version(monkeypatch: Any) -> None:
    """The version is all the gate asks of cuDF, so a stub without ``DataFrame`` must not send it to cuDF-Polars."""
    stub = types.ModuleType("cudf")
    stub.__version__ = "25.02.00"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf", stub)
    monkeypatch.setitem(sys.modules, "cudf_polars", None)  # ``import cudf_polars`` raises
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == (25, 2)
    finally:
        cudf_compat.cudf_version.cache_clear()


def test_the_version_gate_survives_a_cudf_import_that_fails_otherwise(monkeypatch: Any) -> None:
    """A broken CUDA install can fail the import with something other than ImportError."""

    class BrokenCudf:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> None:
            if name == "cudf":
                raise RuntimeError("CUDA driver initialization failed")
            return None

    fake = types.ModuleType("cudf_polars")
    fake.__version__ = "26.02.01"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cudf_polars", fake)
    monkeypatch.delitem(sys.modules, "cudf", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenCudf(), *sys.meta_path])
    cudf_compat.cudf_version.cache_clear()
    try:
        assert cudf_compat.cudf_version() == (26, 2)
    finally:
        cudf_compat.cudf_version.cache_clear()
