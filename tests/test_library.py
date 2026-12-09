"""M8 library call and CLI entry (2026-12-09)."""
import subprocess
import sys

import aspo


def test_optimize_short_prompt_passes_through():
    r = aspo.optimize("What is the capital of France?", "gpt-4o-mini")
    assert r.output == "What is the capital of France?"
    assert not r.optimized and r.stop_reason


def test_cli_optimize_subcommand():
    p = subprocess.run([sys.executable, "-m", "aspo", "optimize", "--help"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "Optimize a prompt" in p.stdout
