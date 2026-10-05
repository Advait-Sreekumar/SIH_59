"""Vercel entrypoint — exposes the PS59 FastAPI app.

Vercel's Python runtime looks for a callable named ``app`` (or ``handler``) in
the module pointed to by ``vercel.json`` ``src``.  This file lives at the repo
root so it can be imported with a simple ``app.py`` path.

The ``WEB`` and ``DEFAULT_BUNDLE`` paths inside ``ps59/api/app.py`` and
``ps59/api/bundle.py`` are computed relative to *their own* ``__file__``, so
they always point at the right places regardless of where uvicorn / Vercel
imports from.  No path patching is needed here.
"""
from __future__ import annotations

from ps59.api.app import create_app

app = create_app()
