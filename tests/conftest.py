"""Allow live solver regression checks without repeating archived production meshes."""

import os
from dataclasses import replace

import pytest

from thinfilm_ale.palpebral2d import cases


@pytest.fixture
def blink_cases():
    runs = cases()
    if os.environ.get("ALE_DISTINCT_TEST_GRIDS") == "1":
        # The same 2:1 refinement and all physical parameters are retained.
        return {
            k: replace(b, nx=28 if k != "fine" else 56, ny=20 if k != "fine" else 40)
            for k, b in runs.items()
        }
    return runs
