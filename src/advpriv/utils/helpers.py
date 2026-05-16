"""
advpriv.utils.helpers
=====================

Small, dependency-light utilities shared across the package:

* deterministic seeding for reproducibility,
* robust JSON extraction from free-form LLM responses,
* a tiny on-disk response cache keyed by prompt hash,
* a context-manager timer.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from advpriv.utils.logging import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: int) -> None:
    """Seed Python's ``random`` and (if available) NumPy for reproducibility."""
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed % (2**32 - 1))
    except Exception:  # pragma: no cover
        pass


def stable_hash(*parts: str) -> str:
    """Return a stable SHA-256 hex digest for the concatenated parts."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON object from an LLM response.

    LLMs frequently wrap JSON in Markdown fences or prepend commentary.
    This helper strips common fences and, failing a direct parse, falls
    back to the first ``{...}`` span found in the text.
    """

    if not text:
        return None

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    match = _JSON_BLOCK_RE.search(cleaned)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            logger.debug("Failed to parse extracted JSON span.")
    return None


class ResponseCache:
    """A minimal file-backed cache for (prompt -> completion) pairs.

    Caching makes repeated experiment runs cheap and deterministic, which
    matters because LLM calls are the dominant cost (Section 6.1,
    "Cost and scalability").
    """

    def __init__(self, directory: str) -> None:
        self.directory = directory
        os.makedirs(self.directory, exist_ok=True)

    def _path(self, key: str) -> str:
        return os.path.join(self.directory, f"{key}.json")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        path = self._path(key)
        if not os.path.exists(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                return json.load(handle)
        except Exception:  # pragma: no cover
            return None

    def set(self, key: str, value: Dict[str, Any]) -> None:
        try:
            with open(self._path(key), "w", encoding="utf-8") as handle:
                json.dump(value, handle, ensure_ascii=False, indent=2)
        except Exception:  # pragma: no cover
            logger.warning("Failed to write cache entry %s", key)


@contextmanager
def timer(label: str) -> Iterator[None]:
    """Context manager that logs the wall-clock duration of a block."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        logger.info("[timing] %s took %.2fs", label, elapsed)


def ensure_dir(path: str) -> str:
    """Create ``path`` (and parents) if needed; return it for chaining."""
    os.makedirs(path, exist_ok=True)
    return path


__all__ = [
    "set_global_seed",
    "stable_hash",
    "extract_json",
    "ResponseCache",
    "timer",
    "ensure_dir",
]
