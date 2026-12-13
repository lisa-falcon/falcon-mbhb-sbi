"""Shared set-up of the tests: CPU only (the GPU may be busy with a run), src/ importable, the repository root as CWD.

    python -m pytest tests            # all tests (~3 min on a laptop CPU)
    python -m pytest tests -m "not slow"
"""
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["_FALCON_MBHB_DATA_ENV"] = "1"          # src/data.py: already on the CPU, do not re-exec

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: simulates waveforms (tens of seconds)")
