"""PS59 M4 — traceable, explainable navigation risk map.

Three independent hazard layers (iceberg encounter, sea-ice, static grounding)
combined by a transparent, YAML-configured weighted sum. No black-box fusion:
every cell's total risk is exactly the sum of its per-layer weighted contributions,
recoverable via ``RiskMap.explain()``.
"""
