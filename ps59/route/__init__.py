"""M5 route package — uncertainty-aware, risk-weighted route planning over the
M4 navigation risk maps.

Modules:
  speed       - documented vessel speed-vs-SIC model (stated ASSUMPTION).
  risk_field  - lead-indexed, time-dependent risk/SIC lookup + explain().
  graph       - 16-connected geodesic grid graph with impassable land/ice-shelf.
  planner     - time-dependent A*/Dijkstra; shortest / fastest / risk-aware.
  pareto      - lambda sweep + the stated recommended-lambda rule.
  evaluate    - Monte-Carlo sampled iceberg-world encounter evaluation.
  explain     - data-generated "why" for a recommended route (no hard-coded text).
  demo_scenarios / report - the `make route` driver and its markdown report.
"""
