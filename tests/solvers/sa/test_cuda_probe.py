import json
import os
from pathlib import Path
import subprocess
import sys


def test_cuda_simulator_never_counts_as_hardware_evidence():
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / "tools/sa_cuda_probe.py")],
        env={**os.environ, "NUMBA_ENABLE_CUDASIM": "1"}, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 2, result.stderr
    report = json.loads(result.stdout)
    assert report["simulator"] and not report["kernel_verified"]
    assert not report["iris_v100_cuda12_compatible"]
