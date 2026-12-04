"""Tester for `BaseProgramResults` and the deprecated old name.

The old name is reached by lookup inside `pytest.warns`, so importing this
file never warns.
"""

import importlib
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.random import SeedSequence

from loqs.core import (
    BaseProgramResults,
    Frame,
    History,
    HistoryResults,
    OutputResults,
)
from loqs.core.historydatacollector import HistoryDataCollector

FIXTURES = Path(__file__).parent / "fixtures"


def _history():
    return HistoryResults(name="kept", num_shots=5, root_seed=7)


def _output():
    return OutputResults({"x": np.arange(3)}, name="kept", root_seed=7)


class TestProgramResults:

    @pytest.mark.parametrize("source", ["json", "checkpoint"])
    def test_old_files_read_as_history_results(self, source, tmp_path):
        if source == "json":
            path = tmp_path / "results.json.gz"
            shutil.copyfile(FIXTURES / "results_v1.3.1.json.gz", path)
        else:
            shutil.copytree(FIXTURES / "checkpoint_v1.3.1", tmp_path / "cp")
            path = tmp_path / "cp" / "results.h5"

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = BaseProgramResults.read(path)
            data = results.collect_shot_data("counter", -1)

        assert type(results) is HistoryResults
        assert results.name == "Results for results-family fixture"
        assert results.num_shots == 4
        assert sorted(results.shot_histories) == [0, 1, 2, 3]
        assert results.root_seed is None
        assert data == [0, 0, 0, 0]

    @pytest.mark.parametrize(
        "module",
        ["loqs.core", "loqs.core.programresults"],
        ids=["core", "module"],
    )
    def test_old_name_is_history_results(self, module, tmp_path):
        mod = importlib.import_module(module)
        with pytest.warns(DeprecationWarning, match="HistoryResults"):
            old = getattr(mod, "ProgramResults")
        assert old is HistoryResults
        assert not isinstance(_output(), old)
        with pytest.raises(AttributeError):
            getattr(mod, "NotAName")

        # The old recovery recipe on a checkpoint written by 1.3.1
        folder = tmp_path / "checkpoint"
        shutil.copytree(FIXTURES / "checkpoint_v1.3.1", folder)
        with pytest.warns(DeprecationWarning, match="HistoryResults"):
            recovered = getattr(mod, "ProgramResults")()
        recovered.load_checkpoint(folder)
        assert sorted(recovered.shot_histories) == [0, 1, 2, 3]
        assert recovered.name == "Results for results-family fixture"

    @pytest.mark.parametrize(
        "make, num_shots",
        [(_history, 5), (_output, 3)],
        ids=["history", "output"],
    )
    def test_kinds_share_the_umbrella(self, make, num_shots):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = make()
        assert isinstance(results, BaseProgramResults)
        assert results.name == "kept"
        assert results.num_shots == num_shots
        assert isinstance(results.root_seed, SeedSequence)
        assert results.root_seed.entropy == 7

    @pytest.mark.parametrize(
        "frames, output, kwargs",
        [
            (
                [[{"v": 3}], [{"v": 1}], [{"v": 3}]],
                np.array([3, 1, 3]),
                {"indices": -1},
            ),
            (
                [
                    [{"v": 1, "p": "a"}, {"v": 2, "p": "b"}],
                    [{"v": 3, "p": "a"}, {"v": 4, "p": "b"}],
                    [{"v": 5, "p": "b"}, {"v": 6, "p": "b"}],
                ],
                [[2], [4], [5, 6]],
                {"indices": "all", "frame_filter": {"p": "b"}},
            ),
            (
                [
                    [{"v": [1, 2]}, {"v": [3]}],
                    [{"v": []}],
                    [{"v": [4]}, {"x": 0}, {"v": [5, 6]}],
                ],
                [[[1, 2], [3]], [[]], [[4], [5, 6]]],
                {"indices": "all", "strip_none_entries": True},
            ),
        ],
        ids=["scalar", "per-frame", "ragged-nested"],
    )
    def test_kinds_agree_on_collect(self, frames, output, kwargs):
        history = HistoryResults()
        for i, shot in enumerate(frames):
            history.add_shot(i, History(history=[Frame(f) for f in shot]))
        collector = HistoryDataCollector("v", **kwargs)
        outputs = OutputResults({"v": output}, collectors=[collector])

        args = {
            "strip_none_entries": kwargs.get("strip_none_entries", False),
            "frame_filter": kwargs.get("frame_filter"),
        }
        expected = history.collect_shot_data("v", kwargs["indices"], **args)
        assert collector.collect(history) == expected
        assert collector.collect(outputs) == expected
        assert (
            outputs.collect_shot_data("v", kwargs["indices"], **args)
            == expected
        )
        if kwargs["indices"] == -1:
            counts = {"indices": -1, "return_counter": True}
            assert outputs.collect_shot_data("v", **counts) == (
                history.collect_shot_data("v", **counts)
            )
