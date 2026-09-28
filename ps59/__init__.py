"""PS59 — Antarctic Iceberg Trajectory & Navigation Decision-Support System.

Top-level package. Modules communicate ONLY through the typed contracts in
``ps59.contracts`` and the on-disk State artifact — never by importing each
other's internals (the "golden rule" from the work handoff).
"""

__version__ = "0.1.0"

# Fixed global seed for every stochastic component (ensembles, ML init, sampling).
RANDOM_SEED = 59
