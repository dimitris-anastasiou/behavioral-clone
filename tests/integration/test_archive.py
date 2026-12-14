"""Check numeric archive loading and CLI defaults."""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.integration


def test_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Exercise both the installation fixture and an external archive.

    Args:
        tmp_path: Test archive directory.
        monkeypatch: Temporary arguments for each run.
    """
    # Run the self-contained example.
    monkeypatch.setattr(sys, 'argv', ['maze_imitation'])
    runpy.run_module('maze_imitation', run_name='__main__')

    # Train from a caller-supplied numeric archive.
    path = tmp_path / 'demo.npz'
    np.savez(path, obs=np.arange(80).reshape(20, 4), actions=np.arange(20) % 4, groups=np.arange(20))
    monkeypatch.setattr(sys, 'argv', ['maze_imitation', '--data', str(path)])
    runpy.run_module('maze_imitation', run_name='__main__')
