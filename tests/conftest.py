"""Shared pytest configuration for ai-medical-assistant."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pytest

from utils import rate_limit


@pytest.fixture(autouse=True)
def fresh_rate_limiter(monkeypatch):
    """Every AppTest has the same session id, so tests must not share one limiter."""
    monkeypatch.setattr(rate_limit, "_limiter", None)
