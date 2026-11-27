"""Pytest path setup + shared fixtures.

Makes ``schemas`` (repo root) and ``traficops`` (src) importable, and provides a
synthetic TSF writer reused across data and training tests.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture
def write_tsf(tmp_path):
    """Return a factory that writes a synthetic Monash TSF file.

    Usage: ``path = write_tsf({"T1": [...], "T2": [...]}, name="x.tsf")``.
    Series use the real dash-separated timestamp format.
    """

    def _write(
        series: dict,
        name: str = "data.tsf",
        start: str = "2015-01-01 00-00-01",
        frequency: str = "hourly",
        equallength: bool = True,
    ) -> Path:
        lines = [
            "# synthetic test dataset",
            "@relation Synthetic",
            "@attribute series_name string",
            "@attribute start_timestamp date",
            f"@frequency {frequency}",
            "@missing false",
            f"@equallength {'true' if equallength else 'false'}",
            "@data",
        ]
        for series_name, values in series.items():
            body = ",".join(repr(float(v)) for v in values)
            lines.append(f"{series_name}:{start}:{body}")
        path = tmp_path / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    return _write