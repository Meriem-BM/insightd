from __future__ import annotations

import os

import pytest

# Ensure tests don't accidentally hit external APIs by default.
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("VOYAGE_API_KEY", "")
os.environ.setdefault("EXA_API_KEY", "")


@pytest.fixture
def sample_query() -> str:
    return "What were the primary causes of the 2022 Terra Luna collapse?"
