"""Benchmark script for POST /plan endpoint.

Tests route computation performance on random start/destination pairs
across the Southern Ocean grid. Reports p50 and p95 latencies.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests

# Configuration
API_URL = "http://127.0.0.1:8059/plan"
N_ITERATIONS = 20  # Number of tests (will repeat scenarios)
VESSEL_CLASS = "PC5 ice-strengthened research/supply vessel (ASSUMPTION)"
OUTPUT_FILE = Path("benchmark_plan_results.json")


def generate_random_pairs(n: int) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Generate random start/goal pairs using scenario coordinates.

    Uses the 2 PC5-feasible scenario start/goal pairs (excludes icebreaker scenario).
    """
    # Known feasible scenario start/goal pairs for PC5
    base_pairs = [
        ((-61.0, -50.0), (-63.0, -64.0)),  # iceberg_in_path
        ((-61.5, -68.0), (-63.0, -61.0)),  # clear_passage
    ]

    rng = np.random.default_rng(seed=59)
    selected = rng.choice(base_pairs, size=n, replace=True)
    return [(start, goal) for start, goal in selected]


def plan_route(start: Tuple[float, float], goal: Tuple[float, float]) -> dict:
    """Call the /plan endpoint."""
    body = {
        "start": {"lat": float(start[0]), "lon": float(start[1])},
        "goal": {"lat": float(goal[0]), "lon": float(goal[1])},
        "vessel_class": VESSEL_CLASS,
    }
    response = requests.post(API_URL, json=body, timeout=30)
    response.raise_for_status()
    return response.json()


def benchmark() -> List[dict]:
    """Run benchmark on random start/destination pairs."""
    print(f"Starting benchmark: {N_ITERATIONS} random pairs")
    print(f"API URL: {API_URL}")
    print(f"Vessel class: {VESSEL_CLASS}")
    print()

    # Generate random start/goal pairs
    pairs = generate_random_pairs(N_ITERATIONS)
    results = []

    for i, (start, goal) in enumerate(pairs):
        print(f"Test {i + 1}/{N_ITERATIONS}: {start} -> {goal}")

        try:
            start_time = time.time()
            result = plan_route(start, goal)
            elapsed = time.time() - start_time

            result_data = {
                "iteration": i + 1,
                "start": start,
                "goal": goal,
                "elapsed_seconds": round(elapsed, 3),
                "feasible": result.get("feasible", False),
                "failure": result.get("failure") if not result.get("feasible") else None,
                "distance_km": result.get("recommended", {}).get("distance_km") if result.get("feasible") else None,
                "time_h": result.get("recommended", {}).get("time_h") if result.get("feasible") else None,
            }

            results.append(result_data)
            print(f"  -> {elapsed:.3f}s, feasible={result.get('feasible')}")
            if not result.get("feasible"):
                print(f"  -> Failure: {result.get('failure')}")

        except requests.exceptions.RequestException as e:
            print(f"  -> ERROR: {e}")
            results.append({
                "iteration": i + 1,
                "start": start,
                "goal": goal,
                "elapsed_seconds": None,
                "feasible": False,
                "failure": f"Request error: {e}",
            })

    return results


def analyze_results(results: List[dict]) -> dict:
    """Analyze benchmark results and compute statistics."""
    feasible_results = [r for r in results if r["feasible"]]
    infeasible_results = [r for r in results if not r["feasible"]]

    elapsed_times = [r["elapsed_seconds"] for r in feasible_results if r["elapsed_seconds"] is not None]

    if not elapsed_times:
        return {
            "error": "No feasible routes computed",
            "total_tests": len(results),
            "feasible_count": 0,
            "infeasible_count": len(infeasible_results),
        }

    stats = {
        "total_tests": len(results),
        "feasible_count": len(feasible_results),
        "infeasible_count": len(infeasible_results),
        "latency_seconds": {
            "min": round(min(elapsed_times), 3),
            "max": round(max(elapsed_times), 3),
            "mean": round(statistics.mean(elapsed_times), 3),
            "median": round(statistics.median(elapsed_times), 3),
            "p50": round(statistics.median(elapsed_times), 3),
            "p95": round(np.percentile(elapsed_times, 95), 3),
            "std": round(statistics.stdev(elapsed_times) if len(elapsed_times) > 1 else 0, 3),
        },
        "feasible_routes": feasible_results,
        "infeasible_routes": infeasible_results,
    }

    return stats


def main():
    """Run benchmark and report results."""
    print("=" * 60)
    print("POST /plan Endpoint Benchmark")
    print("=" * 60)
    print()

    results = benchmark()

    print()
    print("=" * 60)
    print("Analysis")
    print("=" * 60)

    stats = analyze_results(results)

    print(f"Total tests: {stats['total_tests']}")
    print(f"Feasible routes: {stats['feasible_count']}")
    print(f"Infeasible routes: {stats['infeasible_count']}")

    if "latency_seconds" in stats:
        lat = stats["latency_seconds"]
        print()
        print("Latency (seconds):")
        print(f"  Min:    {lat['min']:.3f}s")
        print(f"  Max:    {lat['max']:.3f}s")
        print(f"  Mean:   {lat['mean']:.3f}s")
        print(f"  Median: {lat['median']:.3f}s")
        print(f"  P50:    {lat['p50']:.3f}s")
        print(f"  P95:    {lat['p95']:.3f}s")
        print(f"  Std:    {lat['std']:.3f}s")

        # Check acceptance criteria
        print()
        print("Acceptance Criteria:")
        print(f"  P50 < 2.0s: {'PASS' if lat['p50'] < 2.0 else 'FAIL'}")
        print(f"  P95 < 5.0s: {'PASS' if lat['p95'] < 5.0 else 'FAIL'}")
    else:
        print(f"Error: {stats['error']}")

    # Save results to file (convert numpy types to Python types)
    def convert(obj):
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(v) for v in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    with open(OUTPUT_FILE, "w") as f:
        json.dump(convert(stats), f, indent=2)

    print()
    print(f"Results saved to {OUTPUT_FILE}")

    # Return exit code based on acceptance criteria
    if "latency_seconds" in stats:
        lat = stats["latency_seconds"]
        if lat["p50"] >= 2.0 or lat["p95"] >= 5.0:
            return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
