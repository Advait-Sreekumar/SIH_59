"""PS59 M6 — offline FastAPI backend + vendored front end.

The backend reads ONLY cached artifacts (via a compact demo bundle); it never
touches the network, the raw ``data/`` folder, or any training/inference at
request time. Every value it serves was produced by an earlier ``make`` target
and is regenerable. See ``ps59.demo`` for the bundle builder and offline server.
"""
from __future__ import annotations

__all__ = ["create_app"]


def create_app(*args, **kwargs):
    # Lazy import so importing the package never forces FastAPI to load.
    from ps59.api.app import create_app as _create_app

    return _create_app(*args, **kwargs)
