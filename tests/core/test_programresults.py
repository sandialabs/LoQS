"""Tester for the `loqs.core.ProgramResults` umbrella.

This file builds `ProgramResults` directly on purpose, to test the
deprecated call.
"""

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from numpy.random import SeedSequence

from loqs.core import HistoryResults, OutputResults, ProgramResults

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
            results = ProgramResults.read(path)
            data = results.collect_shot_data("counter", -1)

        assert type(results) is HistoryResults
        assert results.name == "Results for results-family fixture"
        assert results.num_shots == 4
        assert sorted(results.shot_histories) == [0, 1, 2, 3]
        assert results.root_seed is None
        assert data == [0, 0, 0, 0]

    def test_direct_construction_is_deprecated(self, tmp_path):
        with pytest.warns(DeprecationWarning, match="HistoryResults"):
            plain = ProgramResults()
        assert type(plain) is HistoryResults

        with pytest.warns(DeprecationWarning, match="HistoryResults"):
            built = ProgramResults(name="given", num_shots=3, root_seed=11)
        assert type(built) is HistoryResults
        assert built.name == "given"
        assert built.num_shots == 3
        assert built.root_seed is not None and built.root_seed.entropy == 11

        # The old recovery recipe on a checkpoint written by 1.3.1
        folder = tmp_path / "checkpoint"
        shutil.copytree(FIXTURES / "checkpoint_v1.3.1", folder)
        with pytest.warns(DeprecationWarning, match="HistoryResults"):
            recovered = ProgramResults()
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
        assert isinstance(results, ProgramResults)
        assert results.name == "kept"
        assert results.num_shots == num_shots
        assert isinstance(results.root_seed, SeedSequence)
        assert results.root_seed.entropy == 7
