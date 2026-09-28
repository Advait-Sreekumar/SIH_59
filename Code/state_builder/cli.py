"""
Command Line Interface (CLI) for PS59 State Builder.
Exposes CLI commands:
- inventory: Audit available vs pending raw/mock datasets
- generate-mock: Create deterministic synthetic mock datasets for all 7 sources
- build: Execute the end-to-end State Builder pipeline
- validate: Run automated quality control checks on state.nc
- validate-output: Validate the configured output state.nc
"""
import argparse
import json
import sys
from pathlib import Path
import xarray as xr

from state_builder.config import load_config
from state_builder.inventory import DatasetInventory
from state_builder.mock_generator import generate_mock_raw_datasets
from state_builder.builder import StateBuilder
from state_builder.validation import StateValidator


def cmd_inventory(args):
    """Run raw dataset audit and print summary."""
    inv = DatasetInventory()
    target_dir = args.dir if args.dir else "data/raw"
    # Fallback to mock directory if raw doesn't exist yet
    if not Path(target_dir).exists() and Path("data/mock/raw").exists():
        print(f"Target directory '{target_dir}' not found. Auditing 'data/mock/raw' instead.")
        target_dir = "data/mock/raw"

    report = inv.audit_directory(target_dir)
    md = inv.generate_markdown_report(report)
    print(md)

    if args.json:
        print("\n--- JSON RAW REPORT ---")
        print(json.dumps(report, indent=2))


def cmd_generate_mock(args):
    """Generate deterministic mock datasets."""
    out_dir = args.dir or "data/mock/raw"
    days = int(args.days) if args.days else 7
    print(f"Generating deterministic mock datasets for {days} days in '{out_dir}'...")
    p = generate_mock_raw_datasets(output_dir=out_dir, days=days)
    print(f"[SUCCESS] Mock datasets generated in: {p.resolve()}")


def cmd_build(args):
    """Run State Builder pipeline."""
    cfg = load_config(args.config)
    input_dir = args.input_dir or cfg.paths.get("raw_data_dir", "data/raw")
    output_file = args.output or (cfg.paths.get("output_dir", Path("outputs")) / cfg.paths.get("output_filename", "state.nc"))

    print("==================================================")
    print("PS59 STATE BUILDER — Spatio-Temporal Standardization")
    print("==================================================")
    print(f"Schema Version:     {cfg.schema_version}")
    print(f"Model/Builder Ver:  {cfg.model_version}")
    print(f"Target Lat Grid:    [{cfg.grid.lat_min}°S, {cfg.grid.lat_max}°S] (step: {cfg.grid.lat_step}°)")
    print(f"Target Lon Grid:    [{cfg.grid.lon_min}°, {cfg.grid.lon_max}°] (step: {cfg.grid.lon_step}°)")
    print(f"Grid Shape (Y, X):  {cfg.grid.shape}")
    print(f"Temporal Frequency: {cfg.temporal.resolution} ({cfg.temporal.frequency})")
    print(f"Input Directory:    {input_dir}")
    print(f"Output Target:      {output_file}")
    print("--------------------------------------------------")

    builder = StateBuilder(cfg)
    ds, val_res = builder.build_state(
        input_dir=input_dir,
        output_file=output_file,
    )

    print("\n--- DATASET SUMMARY ---")
    print(ds)
    print("\n--- VALIDATION RESULTS ---")
    if val_res.passed:
        print(f"[PASS] All {len(val_res.checks_performed)} QC checks passed successfully.")
    else:
        print(f"[FAIL] Quality Control checks failed with {len(val_res.errors)} error(s):")
        for err in val_res.errors:
            print(f"  - {err}")
        sys.exit(1)

    print(f"\n[DONE] Standardized state successfully written to: {Path(output_file).resolve()}")


def cmd_validate(args):
    """Validate a NetCDF state file."""
    cfg = load_config(args.config)
    target_file = args.file
    if not target_file:
        if Path("outputs/state.nc").exists():
            target_file = Path("outputs/state.nc")
        else:
            target_file = cfg.paths.get("output_dir", Path("outputs")) / cfg.paths.get("output_filename", "state.nc")
    target_path = Path(target_file)

    if not target_path.exists():
        print(f"[ERROR] State file not found: {target_path}")
        sys.exit(1)

    print(f"Validating state file: {target_path}...")
    with xr.open_dataset(target_path) as ds:
        validator = StateValidator(cfg)
        res = validator.validate(ds)

    print(f"Checks Performed: {res.to_dict()['total_checks']}")
    for c in res.checks_performed:
        print(f"  {c}")

    if res.passed:
        print("\n[VALIDATION PASSED] State matches all PS59 schema and physical validity contracts.")
    else:
        print("\n[VALIDATION FAILED]")
        for err in res.errors:
            print(f"  - {err}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="PS59 State Builder CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # inventory
    inv_parser = subparsers.add_parser("inventory", help="Audit raw dataset files")
    inv_parser.add_argument("--dir", help="Directory to audit (default: data/raw)")
    inv_parser.add_argument("--json", action="store_true", help="Print JSON report")

    # generate-mock
    mock_parser = subparsers.add_parser("generate-mock", help="Generate synthetic mock raw datasets")
    mock_parser.add_argument("--dir", default="data/mock/raw", help="Target directory for mock data")
    mock_parser.add_argument("--days", default=7, type=int, help="Number of days to simulate")

    # build
    build_parser = subparsers.add_parser("build", help="Build standardized Antarctic state")
    build_parser.add_argument("--config", help="Path to state_builder.yaml")
    build_parser.add_argument("--input-dir", help="Directory containing raw/mock data")
    build_parser.add_argument("--output", help="Path to output state.nc")

    # validate
    val_parser = subparsers.add_parser("validate", help="Validate state NetCDF file")
    val_parser.add_argument("--file", help="Path to state.nc to validate")
    val_parser.add_argument("--config", help="Path to state_builder.yaml")

    # validate-output
    val_out_parser = subparsers.add_parser("validate-output", help="Validate default output state.nc")
    val_out_parser.add_argument("--file", help="Path to state.nc")
    val_out_parser.add_argument("--config", help="Path to state_builder.yaml")

    args = parser.parse_args()

    if args.command == "inventory":
        cmd_inventory(args)
    elif args.command == "generate-mock":
        cmd_generate_mock(args)
    elif args.command == "build":
        cmd_build(args)
    elif args.command in ["validate", "validate-output"]:
        cmd_validate(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
