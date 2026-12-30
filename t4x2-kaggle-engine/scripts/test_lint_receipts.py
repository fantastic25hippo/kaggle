#!/usr/bin/env python3
"""unittest suite for scripts/lint_receipts.py (0-GPU)."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("lint_receipts.py")
BENCH = SCRIPT.parents[1] / "bench"
BASE = BENCH / "run1a_phase05b_spike_receipt.json"


def run_lint(path: Path, strict_all: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPT)]
    if strict_all:
        cmd.append("--strict-v1")
    cmd.append(str(path))
    return subprocess.run(cmd, capture_output=True, text=True)


class ReceiptLintTests(unittest.TestCase):
    def test_repo_receipts_pass(self):
        proc = run_lint(BENCH)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_negative_fixtures(self):
        base = json.loads(BASE.read_text(encoding="utf-8"))
        cases = {
            "tmp_path": {**base, "note": "artifact /tmp/spike.nsys-rep"},
            "secret_token": {**base, "note": "token=deadbeefdeadbeef"},
            "oversize": {**base, "padding": "x" * (32768 + 100)},
            "argv_bloat": {**base, "argv": ["--flag=" + "x" * 600]},
            "bad_teardown": {**base, "teardown_vram_mib": [105, 3]},
            "missing_schema": {k: v for k, v in base.items() if k != "schema"},
        }
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            fixture = tmp / "run_test_receipt.json"
            shutil.copyfile(BASE, fixture)
            self.assertEqual(run_lint(tmp).returncode, 0)
            for label, data in cases.items():
                with self.subTest(case=label):
                    fixture.write_text(json.dumps(data), encoding="utf-8")
                    proc = run_lint(tmp)
                    self.assertNotEqual(proc.returncode, 0, f"accepted {label}")
            shutil.copyfile(BASE, fixture)
            self.assertEqual(run_lint(tmp).returncode, 0)


if __name__ == "__main__":
    unittest.main()
