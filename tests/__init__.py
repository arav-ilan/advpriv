"""Test suite for the advpriv package."""

import os
import sys

# Ensure the src/ layout is importable when running pytest from the repo root.
_SRC = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
