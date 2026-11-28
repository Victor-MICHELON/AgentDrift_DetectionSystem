"""PyTorch must never be loaded by the harness or the tree models (JOURNAL 27/11, AI_AUDIT): its wheel ships its own
OpenMP runtime, and LightGBM's threads crash (SIGSEGV, exit 139) when both runtimes are in one process. Checked in a
fresh interpreter, since this test session may already have imported torch."""

import subprocess
import sys

CODE = """
import sys
from agentdrift.utils.seed import set_seed, torch_device
from agentdrift.models import experiment, boosting, baselines, automl, sota
from agentdrift.pipelines import run_boosting, run_sota
set_seed(42)
info = experiment.run_info(0.0)
assert "torch" not in sys.modules, "torch was imported"
assert info["torch_device"] == "not loaded" and info["libraries"]["sklearn"], info
print("ok")
"""


def test_harness_and_tree_models_never_import_torch():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-2000:]
