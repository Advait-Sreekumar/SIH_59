"""In-memory loader for the compact demo bundle.

Reads `demo_bundle/` (JSON only) once at startup so every request is served from
RAM with no disk I/O, no network, and no `data/` folder. Grids stay base64-encoded
strings here and are decoded by the browser — the API never rasterises anything.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLE = REPO / "demo_bundle"
LEADS = [0, 1, 2, 3, 5, 7]


class Bundle:
    """Parsed demo bundle. Raises FileNotFoundError if the bundle is missing."""

    def __init__(self, root: Path):
        self.root = Path(root)
        if not (self.root / "manifest.json").exists():
            raise FileNotFoundError(
                f"no demo bundle at {self.root} — run `python -m ps59.demo.build_bundle`")
        self.manifest = self._load("manifest.json")
        self.scenarios_doc = self._load("scenarios.json")
        self.routes_geo = self._load("routes_geojson.json")
        self.bergs = self._load("forecast_bergs.json")
        self.route_recs = self._load("route_recs.json")
        self.coastline = self._load("coastline.json")
        self.provenance = self._load("provenance.json")
        self._risk = {L: self._load(f"risk/lead_{L}.json") for L in self.leads}
        self._scen_by_id = {s["id"]: s for s in self.scenarios_doc["scenarios"]}

    def _load(self, rel: str):
        return json.loads((self.root / rel).read_text(encoding="utf-8"))

    @property
    def leads(self) -> list[int]:
        return list(self.manifest.get("leads_days", LEADS))

    def scenario(self, scenario_id: str) -> Optional[dict]:
        return self._scen_by_id.get(scenario_id)

    def risk(self, lead: int) -> Optional[dict]:
        return self._risk.get(lead)


@lru_cache(maxsize=4)
def load_bundle(root: Optional[str] = None) -> Bundle:
    return Bundle(Path(root) if root else DEFAULT_BUNDLE)
