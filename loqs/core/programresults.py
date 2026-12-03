#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3.1                                                                         #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

"""[](api:ProgramResults) definition."""

from __future__ import annotations

import abc
import warnings
from collections import Counter
from collections.abc import Mapping
from typing import Any

from numpy.random import SeedSequence

from loqs.core.history import HistoryCollectDataIndexTypes

from loqs.internal import Displayable
from loqs.internal.seeding import (
    seed_sequence_from_dict,
    seed_sequence_to_dict,
)


def _seed_from_stored(value: Any) -> "SeedSequence | None":
    """A stored root (its dict form, or None) as a `SeedSequence` or None."""
    return None if value is None else seed_sequence_from_dict(value)


class ProgramResults(Displayable, abc.ABC):
    """The results of a program run, whichever kind it keeps.

    This is the type that runners and `isinstance` checks name when they
    accept any run's results. There are two kinds: [](api:HistoryResults)
    keeps every shot's full [](api:History) and is what
    [](api:QuantumProgram.run) returns, and [](api:OutputResults) keeps only
    a run's declared outputs. Every kind has a `name`, a `num_shots`, a
    `root_seed` (the root the run was seeded from, or None) and
    [](api:ProgramResults.collect_shot_data), the read of one output for
    every shot. `num_shots` is the shots the run made on an
    [](api:OutputResults); on a [](api:HistoryResults) it is the shots
    asked for, or None when built by hand, so code that wants the shots
    held uses `len(results.collect_shot_data(...))`. Reading a file
    with `ProgramResults.read` returns the kind that was stored.

    Building a `ProgramResults` directly is deprecated and will stop working
    in a later release: it warns and builds a [](api:HistoryResults), which
    is what to build instead.
    """

    name: str
    """Name for logging."""

    root_seed: SeedSequence | None
    """The root the run's shots were seeded from, or None if not recorded."""

    def __new__(cls, *args: Any, **kwargs: Any):
        if cls is ProgramResults:
            from loqs.core.historyresults import HistoryResults

            warnings.warn(
                "Building a ProgramResults directly is deprecated and will "
                "stop working in a later release; build a HistoryResults "
                "instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            cls = HistoryResults
        return super().__new__(cls)

    @property
    @abc.abstractmethod
    def num_shots(self) -> int | None:
        """The number of shots of the run."""

    @abc.abstractmethod
    def collect_shot_data(
        self,
        key: str,
        indices: HistoryCollectDataIndexTypes,
        strip_none_entries: bool = False,
        return_counter: bool = False,
        frame_filter: Mapping[str, object] | None = None,
    ) -> list | Counter:
        """Output `key` for every shot held, the read both kinds share.

        The list has one entry per held shot, in shot order, shaped as
        [](api:History.collect_data) shapes one shot: a value for an int
        `indices`, else a list with one entry per selected frame. A
        [](api:HistoryResults) reads its histories and returns the frames'
        values as stored. An [](api:OutputResults) reads its stored output
        and returns plain Python values (lists, ints, floats, bools), so a
        1-D value is always a `list`, whatever sequence the frame held (a
        [](api:StimEngine) run refuses a tuple, so one never reads back
        as a list).

        Parameters
        ----------
        key:
            See `key` in [](api:History.collect_data)

        indices:
            See `indices` in [](api:History.collect_data)

        strip_none_entries:
            See `strip_none_entries` in [](api:History.collect_data)

        return_counter:
            Whether to return using a collections.Counter or not (default).

        frame_filter:
            See `frame_filter` in [](api:History.collect_data)

        Returns
        -------
        list | Counter
            One [](api:History.collect_data) output per shot.

        Raises
        ------
        KeyError
            If an [](api:OutputResults) holds no output named `key`.
        ValueError
            If an [](api:OutputResults) kept the output under a collector
            other than the one these arguments make, or under none (read
            it by name with `results[key]` or `records` then).
        """

    def _get_encoding_attr(self, attr, ignore_no_serialize_flags=False):
        """The dict form of `root_seed`, or None; other attributes as usual."""
        if attr == "root_seed":
            seq = self.root_seed
            return None if seq is None else seed_sequence_to_dict(seq)
        return super()._get_encoding_attr(attr, ignore_no_serialize_flags)
