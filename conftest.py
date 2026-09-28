"""Repo-root pytest configuration.

Makes ``make test`` pass on a *clean checkout*: the schema/validation tests in
``state_builder`` require ``examples/sample_state.nc``, a large regenerable
artifact that is git-ignored (never committed). This session-scoped fixture
rebuilds a small, schema-valid sample fully OFFLINE from synthetic mock inputs
(``state_builder.mock_generator``) whenever it is absent, so no external data or
prior build step is needed.
"""
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent
# state_builder is imported as a top-level package from Code/.
if str(_REPO / "Code") not in sys.path:
    sys.path.insert(0, str(_REPO / "Code"))


@pytest.fixture(scope="session", autouse=True)
def _ensure_sample_state():
    """Guarantee examples/sample_state.nc exists before schema tests run."""
    sample = _REPO / "examples" / "sample_state.nc"
    alt = _REPO / "Code" / "state_builder" / "examples" / "sample_state.nc"
    if sample.exists() or alt.exists():
        return
    # Build a tiny (2-day) sample from synthetic mock data — no network, no data/.
    from state_builder.build_state import CanonicalStatePipeline  # noqa: F401
    from state_builder.mock_generator import generate_mock_raw_datasets

    raw = _REPO / "artifacts" / "tmp" / "mock_raw"
    raw.mkdir(parents=True, exist_ok=True)
    generate_mock_raw_datasets(raw, days=2)
    ds, _ = CanonicalStatePipeline().build(
        input_dir=raw, output_path=_REPO / "artifacts" / "tmp" / "state.nc",
        start_date="2023-01-01", end_date="2023-01-02",
    )
    sample.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(sample)
