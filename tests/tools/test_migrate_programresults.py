"""Tester for loqs.tools.migrate.programresults"""

import pytest

from loqs.tools.migrate import migrate_source
from loqs.tools.migrate.programresults import (
    rewrite_programresults_construction,
)

_PREFIX = "# LOQS-MIGRATE (pre-1.4 API): "


class TestRewriteConstruction:
    @pytest.mark.parametrize(
        "source, expected",
        [
            (
                "from loqs.core import ProgramResults\n"
                "r = ProgramResults(name='x')\n",
                "from loqs.core import HistoryResults\n"
                "r = HistoryResults(name='x')\n",
            ),
            (
                "from loqs.core.programresults import ProgramResults\n"
                "r = ProgramResults()\n",
                "from loqs.core.historyresults import HistoryResults\n"
                "r = HistoryResults()\n",
            ),
            (
                "import loqs.core\nr = loqs.core.ProgramResults()\n",
                "import loqs.core\nr = loqs.core.HistoryResults()\n",
            ),
        ],
        ids=["bare-core", "module-path", "attribute"],
    )
    def test_construction_rewritten(self, source, expected):
        result = rewrite_programresults_construction(source)
        # Compared without blank lines: dropping the old import can leave
        # an extra one behind, as with the other import rewrites.
        assert result.source.replace("\n\n", "\n") == expected
        assert result.changed
        assert len(result.rewrites) == 1
        assert not result.manual_review

    def test_type_uses_untouched(self):
        source = (
            "from loqs.core import ProgramResults\n"
            "\n"
            "\n"
            "def f(r: ProgramResults) -> bool:\n"
            "    return isinstance(r, ProgramResults)\n"
            "\n"
            "\n"
            "class Sub(ProgramResults):\n"
            "    pass\n"
            "\n"
            "\n"
            "loaded = ProgramResults.read('x.json')\n"
        )
        for result in (
            rewrite_programresults_construction(source),
            migrate_source(source),
        ):
            assert result.source == source
            assert not result.changed
            assert not result.manual_review
            assert not result.rewrites


class TestTypeUsesBesideACall:
    def test_type_uses_flagged_beside_a_call(self):
        source = (
            "from loqs.core import ProgramResults\n"
            "\n"
            "r = ProgramResults()\n"
            "ok = isinstance(r, ProgramResults)\n"
            "\n"
            "\n"
            "def f(r: ProgramResults) -> None:\n"
            "    pass\n"
            "\n"
            "\n"
            "class Sub(ProgramResults):\n"
            "    pass\n"
            "\n"
            "\n"
            "both = (ProgramResults, ProgramResults)\n"
            "loaded = ProgramResults.read('x.json')\n"
        )
        result = migrate_source(source)
        lines = result.source.splitlines()

        assert "r = HistoryResults()" in lines
        assert "ok = isinstance(r, ProgramResults)" in lines
        assert "def f(r: ProgramResults) -> None:" in lines
        assert "class Sub(ProgramResults):" in lines
        assert "both = (ProgramResults, ProgramResults)" in lines
        assert "loaded = ProgramResults.read('x.json')" in lines
        assert len(result.rewrites) == 1

        flagged = ["ok = ", "def f(", "class Sub(", "both = "]
        assert len(result.manual_review) == len(flagged)
        for start in flagged:
            index = next(
                i for i, line in enumerate(lines) if line.startswith(start)
            )
            assert lines[index - 1].startswith(_PREFIX)
        read_index = lines.index("loaded = ProgramResults.read('x.json')")
        assert not lines[read_index - 1].startswith(_PREFIX)
        for item in result.manual_review:
            assert lines[item.line - 2].startswith(_PREFIX)
