#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3                                                                           #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

"""[](api:OutputResults) definition."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from numpy.random import SeedSequence

from loqs.core.history import HistoryCollectDataIndexTypes
from loqs.core.historydatacollector import (
    HistoryDataCollector,
    HistoryDataCollectorLike,
)
from loqs.core.baseprogramresults import BaseProgramResults, _seed_from_stored
from loqs.internal.seeding import as_seed_sequence


class OutputResults(BaseProgramResults):
    """The declared outputs of a run, one entry per shot, and nothing else.

    It keeps only a run's declared outputs, with no per-shot
    [](api:History), so it is the outputs-only kind of
    [](api:BaseProgramResults). Each output has a depth, the nesting of one
    shot's record: 0 is a scalar, 1 a 1-D array, and 2 a list of 1-D
    arrays (such as one per frame). Outputs are given either as dense
    arrays of shape `(shots,)`, `(shots, n)` or `(shots, f, n)`, or as a
    sequence of per-shot records, which may be ragged. Storage is flat:
    one 1-D array of values plus `int64` offsets, with a second level of
    offsets for depth 2. Nothing in the class is tied to a backend.

    An output can be kept under a [](api:HistoryDataCollector), the recipe
    it was collected with. Outputs are read in two ways: by name
    (`results[key]`, `records`), which gives numpy data for any output, and
    by collector ([](api:OutputResults.collect_shot_data)), which gives
    plain Python values and only for an output kept under that collector.
    """

    _SERIALIZE_ATTRS = [
        "name",
        "root_seed",
        "_values",
        "_offsets",
        "_inner_offsets",
        "_depths",
        "_collectors",
    ]

    @classmethod
    def _from_decoded_attrs(cls, attr_dict) -> "OutputResults":
        # Stored arrays were validated when first built, so skip `outputs`
        obj = cls.__new__(cls)
        obj.name = attr_dict["name"]
        obj.root_seed = _seed_from_stored(attr_dict.get("root_seed"))
        obj._values = attr_dict["_values"]
        obj._offsets = attr_dict["_offsets"]
        obj._inner_offsets = attr_dict["_inner_offsets"]
        obj._depths = attr_dict["_depths"]
        obj._collectors = attr_dict.get("_collectors") or {}
        return obj

    def __init__(
        self,
        outputs: Mapping[str, Any],
        name: str = "(Unnamed output results)",
        root_seed: int | SeedSequence | None = None,
        collectors: Sequence[HistoryDataCollectorLike] | None = None,
    ) -> None:
        """
        Parameters
        ----------
        outputs:
            Maps an output name to either a dense `np.ndarray` of shape
            `(shots,)` (depth 0, scalars), `(shots, n)` (depth 1) or
            `(shots, f, n)` (depth 2), or a sequence of per-shot records.
            A record that is a `list` or `tuple` whose items are all
            arrays, lists or tuples is depth 2, each item a 1-D array;
            any other record is a 1-D array (depth 1). Records may have
            different lengths, and an empty record takes the depth of the
            output's other records.

        name:
            Name for logging.

        root_seed:
            The root the run's seeds were drawn from: an integer or a
            `SeedSequence`, stored as a `SeedSequence`. None when none was
            recorded. Passing it back as the program's `default_base_seed`
            replays the run.

        collectors:
            The collector each output was kept under, as anything
            [](api:HistoryDataCollector.from_raw) casts. Each is stored
            under its `key`, which must be one of `outputs`.

        Raises
        ------
        ValueError
            If the outputs don't all have the same number of shots, an
            output's records differ in depth, an output has any other
            shape, or the collectors have a key not in `outputs` or two
            with one key.
        """
        self.name = name
        self.root_seed: SeedSequence | None = (
            None if root_seed is None else as_seed_sequence(root_seed)
        )
        self._values: dict[str, NDArray] = {}
        self._offsets: dict[str, NDArray] = {}
        self._inner_offsets: dict[str, NDArray] = {}
        self._depths: dict[str, int] = {}
        for key, out in outputs.items():
            if isinstance(out, np.ndarray):
                depth, values, offsets, inner = self._from_dense(key, out)
            else:
                depth, values, offsets, inner = self._from_records(key, out)
            self._values[key] = values
            self._offsets[key] = offsets
            self._depths[key] = depth
            if inner is not None:
                self._inner_offsets[key] = inner

        counts = {k: len(o) - 1 for k, o in self._offsets.items()}
        if len(set(counts.values())) > 1:
            raise ValueError(f"Outputs have different shot counts: {counts}")

        self._collectors: dict[str, HistoryDataCollector] = {}
        for raw in collectors or ():
            collector = HistoryDataCollector.from_raw(raw)
            if collector.key not in self._values:
                raise ValueError(
                    f"Collector key {collector.key!r} is not among the "
                    f"outputs {self.keys()}"
                )
            if collector.key in self._collectors:
                raise ValueError(
                    f"Two collectors have the key {collector.key!r}"
                )
            self._collectors[collector.key] = collector

    @staticmethod
    def _from_dense(key: str, out: NDArray):
        if out.ndim not in (1, 2, 3):
            raise ValueError(
                f"Output {key!r} must have 1 to 3 dimensions, "
                f"not {out.ndim}"
            )
        shots = out.shape[0]
        values = out.reshape(-1)
        if out.ndim < 3:
            width = 1 if out.ndim == 1 else out.shape[1]
            offsets = np.arange(shots + 1, dtype=np.int64) * width
            return out.ndim - 1, values, offsets, None
        f, n = out.shape[1:]
        offsets = np.arange(shots + 1, dtype=np.int64) * f
        inner = np.arange(shots * f + 1, dtype=np.int64) * n
        return 2, values, offsets, inner

    @staticmethod
    def _from_records(key: str, out: Any):
        records = list(out)
        nested = (list, tuple)
        depths = set()
        for r in records:
            if isinstance(r, (np.ndarray, *nested)) and len(r) == 0:
                continue
            is_two = isinstance(r, nested) and all(
                isinstance(i, (np.ndarray, *nested)) for i in r
            )
            depths.add(2 if is_two else 1)
        if len(depths) > 1:
            raise ValueError(f"Output {key!r} has records of different depths")
        depth = depths.pop() if depths else 1

        if depth == 1:
            arrays = [np.asarray(r) for r in records]
            if any(a.ndim != 1 for a in arrays):
                raise ValueError(
                    f"Output {key!r} must be a dense array or a sequence "
                    "of 1-D arrays or lists of 1-D arrays"
                )
            inner = None
            lengths = [len(a) for a in arrays]
        else:
            arrays = []
            lengths = []
            for r in records:
                items = [np.asarray(i) for i in r]
                if any(a.ndim != 1 for a in items):
                    raise ValueError(
                        f"Output {key!r} must be a dense array or a "
                        "sequence of 1-D arrays or lists of 1-D arrays"
                    )
                arrays.extend(items)
                lengths.append(len(items))
            inner = np.zeros(len(arrays) + 1, dtype=np.int64)
            np.cumsum([len(a) for a in arrays], out=inner[1:])

        offsets = np.zeros(len(records) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        # An empty record is float64 and must not decide the dtype
        filled = [a for a in arrays if len(a)]
        values = (
            np.concatenate(filled or arrays)
            if arrays
            else np.zeros(0, dtype=np.float64)
        )
        return depth, values, offsets, inner

    @property
    def num_shots(self) -> int:
        """The number of shots, shared by every output (0 if none)."""
        for offsets in self._offsets.values():
            return len(offsets) - 1
        return 0

    def keys(self) -> list[str]:
        """The output names."""
        return list(self._values)

    def __contains__(self, name: object) -> bool:
        return name in self._values

    def records(self, name: str) -> list:
        """Output `name` as a list of per-shot records at its depth.

        Each record is a numpy scalar (depth 0), a 1-D array (depth 1) or
        a list of 1-D arrays (depth 2).
        """
        values, offsets = self._values[name], self._offsets[name]
        depth = self._depths[name]
        spans = zip(offsets[:-1], offsets[1:])
        if depth == 0:
            return [values[a] for a, _ in spans]
        if depth == 1:
            return [values[a:b] for a, b in spans]
        inner = self._inner_offsets[name]
        return [
            [values[inner[i] : inner[i + 1]] for i in range(a, b)]
            for a, b in spans
        ]

    def _plain(self, name: str) -> list:
        """Output `name` as per-shot records of plain Python values."""
        values = self._values[name].tolist()
        depth = self._depths[name]
        if depth == 0:
            return values
        offsets = self._offsets[name].tolist()
        if depth == 1:
            return [values[a:b] for a, b in zip(offsets[:-1], offsets[1:])]
        inner = self._inner_offsets[name].tolist()
        rows = [values[a:b] for a, b in zip(inner[:-1], inner[1:])]
        return [rows[a:b] for a, b in zip(offsets[:-1], offsets[1:])]

    def collect_shot_data(
        self,
        key: str,
        indices: HistoryCollectDataIndexTypes,
        strip_none_entries: bool = False,
        return_counter: bool = False,
        frame_filter: Mapping[str, object] | None = None,
    ) -> list | Counter:
        """The stored output `key` for every shot, as plain Python values.

        See [](api:BaseProgramResults.collect_shot_data). The output must have
        been kept under the collector these arguments make.

        Raises
        ------
        KeyError
            If there is no output named `key`.
        ValueError
            If the output was kept under no collector, or under another.
        """
        if key not in self._values:
            raise KeyError(key)
        asked = HistoryDataCollector(
            key,
            indices,
            frame_filter=frame_filter,
            strip_none_entries=strip_none_entries,
        )
        kept = self._collectors.get(key)
        if kept is None:
            raise ValueError(
                f"Output {key!r} was kept under no collector, so asking for "
                f"{asked!r} can't be checked; read it with results[{key!r}] "
                "or records()"
            )
        if kept != asked:
            raise ValueError(
                f"Output {key!r} was kept under {kept!r}, not the asked "
                f"{asked!r}"
            )
        data = self._plain(key)
        return Counter(data) if return_counter else data

    def __getitem__(self, name: str) -> NDArray:
        """Output `name` as a dense array, without a copy.

        The shape is `(shots,)`, `(shots, n)` or `(shots, f, n)` by depth.

        Raises
        ------
        ValueError
            If the shots, or a shot's inner arrays, don't all have the
            same length; use [](api:OutputResults.records) then.
        """
        values, offsets = self._values[name], self._offsets[name]
        depth = self._depths[name]
        widths = np.diff(offsets)
        shots = len(widths)
        if shots and not (widths == widths[0]).all():
            raise ValueError(
                f"Output {name!r} has shots of different lengths; "
                "use records() instead"
            )
        width = int(widths[0]) if shots else 0
        if depth == 0:
            return values.reshape(shots)
        if depth == 1:
            return values.reshape(shots, width)
        lengths = np.diff(self._inner_offsets[name])
        if len(lengths) and not (lengths == lengths[0]).all():
            raise ValueError(
                f"Output {name!r} has inner arrays of different lengths; "
                "use records() instead"
            )
        n = int(lengths[0]) if len(lengths) else 0
        return values.reshape(shots, width, n)
