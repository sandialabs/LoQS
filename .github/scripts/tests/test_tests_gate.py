"""Tests for tests-gate.sh: the pass rule of the all-tests-passed gate."""

from pathlib import Path

import pytest
from gitrepo import run_script

SCRIPT = Path(__file__).resolve().parents[1] / "tests-gate.sh"


@pytest.mark.parametrize(
    "args, code",
    [
        (("success", "minimal", "success", "skipped"), 0),
        (("success", "minimal", "failure", "skipped"), 1),
        (("success", "minimal", "skipped", "skipped"), 1),
        (("success", "minimal", "cancelled", "skipped"), 1),
        (("success", "minimal", "success", "success"), 1),
        (("success", "full", "success", "success"), 0),
        (("success", "full", "success", "failure"), 1),
        (("success", "full", "success", "skipped"), 1),
        (("success", "full", "failure", "success"), 1),
        (("success", "pr", "success", "success"), 0),
        (("success", "pr", "success", "skipped"), 1),
        (("success", "pr", "success", "failure"), 1),
        (("failure", "", "skipped", "skipped"), 1),
        (("cancelled", "", "skipped", "skipped"), 1),
        (("failure", "minimal", "success", "skipped"), 1),
        (("success", "", "skipped", "skipped"), 2),
        (("success", "bogus", "success", "success"), 2),
        (("success", "full", "success"), 2),
        (("success", "full", "success", "success", "success"), 2),
    ],
)
def test_pass_rule(tmp_path, args, code):
    result = run_script(SCRIPT, tmp_path, *args)
    assert result.returncode == code
    if code == 2:
        assert result.stdout == ""
        assert result.stderr.startswith("::error::")
