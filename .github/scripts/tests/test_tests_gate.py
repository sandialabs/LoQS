"""Tests for tests-gate.sh: the pass rule of the all-tests-passed gate."""

from pathlib import Path

import pytest
from gitrepo import run_script

SCRIPT = Path(__file__).resolve().parents[1] / "tests-gate.sh"


@pytest.mark.parametrize(
    "args, code",
    [
        (("minimal", "success", "skipped", "success"), 0),
        (("minimal", "failure", "skipped", "success"), 1),
        (("minimal", "skipped", "skipped", "success"), 1),
        (("minimal", "cancelled", "skipped", "success"), 1),
        (("minimal", "success", "skipped", "failure"), 1),
        (("minimal", "success", "skipped", "skipped"), 1),
        (("minimal", "success", "success", "success"), 1),
        (("full", "success", "success", "success"), 0),
        (("full", "success", "failure", "success"), 1),
        (("full", "success", "skipped", "success"), 1),
        (("full", "failure", "success", "success"), 1),
        (("full", "success", "success", "failure"), 1),
        (("bogus", "success", "success", "success"), 2),
        (("full", "success", "success"), 2),
        (("full", "success", "success", "success", "success"), 2),
    ],
)
def test_pass_rule(tmp_path, args, code):
    result = run_script(SCRIPT, tmp_path, *args)
    assert result.returncode == code
    if code == 2:
        assert result.stdout == ""
        assert result.stderr.startswith("::error::")
