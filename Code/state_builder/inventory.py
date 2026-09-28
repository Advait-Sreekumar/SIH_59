"""
Dataset Inventory and Audit Engine for PS59 State Builder.
Audits available local files against expected dataset specifications,
extracts real dataset attributes, detects pending downloads, and generates inventory reports.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import yaml
import xarray as xr
import pandas as pd


class DatasetInventory:
    """Manages raw dataset audit, file scanning, and metadata verification."""

    def __init__(self, inventory_yaml_path: Optional[Path | str] = None):
        if inventory_yaml_path is None:
            pkg_root = Path(__file__).resolve().parent
            inventory_yaml_path = pkg_root / "configs" / "dataset_inventory.yaml"
        self.inventory_yaml_path = Path(inventory_yaml_path)
        with open(self.inventory_yaml_path, "r", encoding="utf-8") as f:
            self.spec = yaml.safe_load(f)
        self.datasets = self.spec.get("datasets", {})

    def audit_directory(self, target_dir: Path | str) -> Dict[str, Any]:
        """
        Scan target directory for dataset files and audit against specifications.
        Returns detailed report containing detected status, coordinates, dimensions, and missing status.
        """
        target_path = Path(target_dir)
        report: Dict[str, Any] = {
            "target_directory": str(target_path),
            "directory_exists": target_path.exists(),
            "datasets": {},
            "summary": {
                "total_expected": len(self.datasets),
                "available": 0,
                "pending_download": 0,
                "mock_available": 0,
            },
        }

        if not target_path.exists():
            for ds_key, ds_info in self.datasets.items():
                report["datasets"][ds_key] = {
                    "name": ds_info.get("name"),
                    "status": "pending_download",
                    "file_found": None,
                    "type": ds_info.get("type"),
                    "expected_format": ds_info.get("file_format"),
                    "notes": "Target directory does not exist.",
                }
                report["summary"]["pending_download"] += 1
            return report

        for ds_key, ds_info in self.datasets.items():
            pattern = ds_info.get("file_pattern", "*")
            matched_files = list(target_path.glob(pattern))

            # Also check for mock variations (e.g., prefix mock_)
            if not matched_files:
                mock_pattern = f"mock_{pattern}" if not pattern.startswith("mock_") else pattern
                matched_files = list(target_path.glob(mock_pattern))

            if matched_files:
                first_file = matched_files[0]
                is_mock = "mock" in str(first_file).lower()
                status = "mock_available" if is_mock else "available"
                if is_mock:
                    report["summary"]["mock_available"] += 1
                else:
                    report["summary"]["available"] += 1

                file_audit = self._inspect_file(first_file, ds_info)
                file_audit["status"] = status
                file_audit["matched_files_count"] = len(matched_files)
                report["datasets"][ds_key] = file_audit
            else:
                report["summary"]["pending_download"] += 1
                report["datasets"][ds_key] = {
                    "name": ds_info.get("name"),
                    "status": "pending_download",
                    "file_found": None,
                    "type": ds_info.get("type"),
                    "expected_format": ds_info.get("file_format"),
                    "expected_pattern": pattern,
                    "variables": ds_info.get("variables"),
                    "spatial": ds_info.get("spatial"),
                    "temporal": ds_info.get("temporal"),
                    "coverage": ds_info.get("coverage"),
                    "notes": "Raw file not currently present in target directory. Marked as pending download.",
                }

        return report

    def _inspect_file(self, file_path: Path, spec_info: Dict[str, Any]) -> Dict[str, Any]:
        """Inspect actual file contents (NetCDF, CSV, etc.) without altering them."""
        audit: Dict[str, Any] = {
            "name": spec_info.get("name"),
            "file_found": str(file_path),
            "file_size_bytes": file_path.stat().st_size,
            "type": spec_info.get("type"),
            "file_format": file_path.suffix,
        }

        # NetCDF inspection
        if file_path.suffix.lower() in [".nc", ".nc4", ".netcdf"]:
            try:
                with xr.open_dataset(file_path) as ds:
                    audit["dimensions"] = {dim: int(size) for dim, size in ds.sizes.items()}
                    audit["data_variables"] = list(ds.data_vars.keys())
                    audit["coordinates"] = list(ds.coords.keys())
                    audit["attributes"] = {k: str(v) for k, v in ds.attrs.items()}

                    var_metadata = {}
                    for var_name in ds.data_vars:
                        v = ds[var_name]
                        var_metadata[var_name] = {
                            "dims": list(v.dims),
                            "shape": list(v.shape),
                            "dtype": str(v.dtype),
                            "units": v.attrs.get("units", "unknown"),
                            "standard_name": v.attrs.get("standard_name", ""),
                            "long_name": v.attrs.get("long_name", ""),
                            "has_nan": bool(v.isnull().any().item()) if v.size < 1_000_000 else "not_checked_size",
                        }
                    audit["variables_inspected"] = var_metadata
            except Exception as e:
                audit["inspection_error"] = str(e)

        # CSV inspection (Icebergs)
        elif file_path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(file_path, nrows=5)
                audit["columns"] = list(df.columns)
                audit["preview_rows"] = df.to_dict(orient="records")
            except Exception as e:
                audit["inspection_error"] = str(e)

        return audit

    def generate_markdown_report(self, audit_report: Dict[str, Any]) -> str:
        """Format the audit report as a clean GitHub-style Markdown table."""
        lines = [
            "# PS59 State Builder — Raw Dataset Audit Report",
            "",
            f"**Audited Directory:** `{audit_report['target_directory']}`",
            f"**Total Expected Datasets:** {audit_report['summary']['total_expected']}",
            f"**Available Locally:** {audit_report['summary']['available']}",
            f"**Mock Datasets Available:** {audit_report['summary']['mock_available']}",
            f"**Pending Download:** {audit_report['summary']['pending_download']}",
            "",
            "## Dataset Specifications & Status",
            "",
            "| Key | Dataset Name | Type | Coverage | Native Resolution | Status | File Matched |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]

        for k, v in audit_report["datasets"].items():
            spec = self.datasets.get(k, {})
            name = v.get("name", spec.get("name", k))
            dtype = v.get("type", spec.get("type", "unknown"))
            cov = spec.get("coverage", {}).get("spatial", "Antarctica")
            res = spec.get("spatial", {}).get("grid_resolution", "N/A")
            status = v.get("status", "pending_download")
            file_match = Path(v["file_found"]).name if v.get("file_found") else "None (Pending)"
            lines.append(f"| `{k}` | {name} | {dtype} | {cov} | {res} | **{status}** | `{file_match}` |")

        lines.extend([
            "",
            "## Physical Variable Metadata Mapping",
            "",
            "| Output Variable | Source Dataset | Source Variable | Physical Units | Target Range | Regridding Method | Coverage Caveat |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            "| `sic` | NSIDC G02202 V6 | `cdr_sea_ice_conc` | fraction [0, 1] | 0.0 to 1.0 | Bilinear from Polar Stereo | Polar stereo south of ~40°S |",
            "| `sst` | Copernicus OSTIA | `analysed_sst` | Kelvin (K) | 270.0 to 315.0 | Bilinear | Global (masked over land) |",
            "| `ocean_u` | Copernicus GLORYS12V1 | `uo` | m/s | -3.0 to 3.0 | Bilinear | Limited to ~80°S. South of 80°S is NaN. |",
            "| `ocean_v` | Copernicus GLORYS12V1 | `vo` | m/s | -3.0 to 3.0 | Bilinear | Limited to ~80°S. South of 80°S is NaN. |",
            "| `wind_u` | ERA5 Single Levels | `u10` | m/s | -50.0 to 50.0 | Bilinear | Global |",
            "| `wind_v` | ERA5 Single Levels | `v10` | m/s | -50.0 to 50.0 | Bilinear | Global |",
            "| `bathymetry` | BEDMAP3 | `bed` | meters (m) | -9000 to 5000 | Nearest / Bilinear | South of 60°S |",
            "| `land_mask` | SCAR ADD v7.12 | `land` | binary {0, 1} | 0 or 1 | Nearest Neighbor | South of 60°S (1=grounded rock/ice) |",
            "| `ice_shelf_mask` | SCAR ADD v7.12 | `ice_shelf` | binary {0, 1} | 0 or 1 | Nearest Neighbor | South of 60°S (1=floating shelf) |",
            "| `ocean_current_valid_mask` | State Builder | `glorys_domain` | binary {0, 1} | 0 or 1 | Exact domain mask | 1=GLORYS defined (>80°S ocean), 0=unobserved |",
            "",
            "## Iceberg Tracks Protocol",
            "Iceberg tracks from **BYU/NIC Antarctic Iceberg Database v8** are discrete Lagrangian point observations.",
            "In strict adherence to the project design, iceberg tracks are **NOT** forced into the 3D Eulerian gridded state tensor.",
            "They are ingested and validated separately as trajectories for Task 2 consumption.",
        ])

        return "\n".join(lines)
