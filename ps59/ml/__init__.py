"""M3 — ML residual on top of the constant-velocity baseline.

The learned quantity is a *displacement correction* to the strongest M2 baseline:
    final_position = constant_velocity_forecast (+) learned_residual (dE, dN in km)
so "beating" persistence or physics is not enough — the model must beat
constant-velocity. Uncertainty is calibrated by split-conformal on a
berg-disjoint calibration set (see ps59.ml.conformal).
"""
