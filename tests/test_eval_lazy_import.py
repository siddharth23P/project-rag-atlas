"""Lazy rag.eval exports must not pull harness/Qdrant on loader import."""

from __future__ import annotations

import subprocess
import sys


def test_load_eval_set_import_does_not_load_harness() -> None:
    # Subprocess so we do not poison sys.modules for the rest of the suite.
    code = """
import sys
import rag.eval as eval_pkg
assert "rag.eval.harness" not in sys.modules, sorted(sys.modules)
assert callable(eval_pkg.load_eval_set)
assert callable(eval_pkg.filter_eval_cases)
_ = eval_pkg.run_eval
assert "rag.eval.harness" in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
