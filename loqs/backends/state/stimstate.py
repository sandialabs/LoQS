#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3.2                                                                         #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################


from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import singledispatchmethod
import numpy as np
from numpy.random import SeedSequence
from typing import ClassVar, TypeAlias, TypeVar, TYPE_CHECKING, Any

from loqs.backends import is_backend_available
from loqs.backends.circuit.stimcircuit import (
    _STIM_LINE,
    _joint_measurement_refusal,
    _reindex_stim_circuit_lines,
    _separate_stimcircuit_instruction,
)
from loqs.backends.reps import (
    GateRep,
    InstrumentRep,
    ProbabilisticStimGateRep,
    StimCircuitGateRep,
    StimCircuitInstrumentRep,
    ZBasisPrePostInstrumentRep,
    ZBasisProjectionInstrumentRep,
    is_rep_compatible,
)
from loqs.backends.state import BaseQuantumState, OutcomeDict
from loqs.internal.seeding import child_seed_sequence, seed_word

# Conditional imports for STIM
if TYPE_CHECKING:
    # Type checking imports - these won't be executed at runtime
    from stim import Circuit as _Circuit
    from stim import Tableau as _Tableau
    from stim import TableauSimulator as _TableauSimulator
else:
    # Runtime imports - these will be attempted only when needed
    try:
        from stim import Circuit as _Circuit
        from stim import Tableau as _Tableau
        from stim import TableauSimulator as _TableauSimulator
    except ImportError:
        _Circuit = Any  # type: ignore
        _Tableau = Any  # type: ignore
        _TableauSimulator = Any  # type: ignore


T = TypeVar("T", bound="STIMQuantumState")

# Type aliases for static type checking
STIMStateLike: TypeAlias = (
    "STIMQuantumState | _TableauSimulator | _Tableau | int | Sequence[int]"
)
"""Types that this backend can cast to an underlying state object."""

QubitTypes: TypeAlias = str | int
"""Types this backend can use for qubit labels.

Note that this is technically not a true restriction of SparseDM,
but keeping it simple as other types are unlikely.
"""


class STIMQuantumState(BaseQuantumState):
    """Base class for an object that holds a STIM Tableau.

    Pauli gates controlled by a record bit (`CX rec[-1] 2`) run per shot.
    `rec[-k]` counts the bits this state's own simulator recorded, so a
    state built by a shot's `Init State` starts with none. `MPP` and the
    other joint measurements are refused here; `MPP` runs on
    [](api:StimEngine)'s batched path.

    `latest_applied_circuit`, and so a frame's `applied_stim_circuit_str`,
    uses qubit indices into `qubit_labels`, whatever the labels are, so it
    runs as it is against a simulator of this register.
    """

    name: ClassVar[str] = "STIM Tableau"

    # Instructions whose record bits are filed under a qubit label, and
    # the ones that write bits this state can't file (it refuses them).
    _recorded_measurements: ClassVar[frozenset[str]] = frozenset(
        {"M", "MX", "MY", "MZ", "MR", "MRX", "MRY", "MRZ"}
    )
    _unrecorded_measurements: ClassVar[frozenset[str]] = frozenset(
        {
            "MXX",
            "MYY",
            "MZZ",
            "MPP",
            "MPAD",
            "HERALDED_ERASE",
            "HERALDED_PAULI_CHANNEL_1",
        }
    )

    _SERIALIZE_ATTRS = ["qubit_labels", "_stim_state_vector"]
    _INSTANCE_ATTRS = BaseQuantumState._INSTANCE_ATTRS + ["_tableau_restores"]

    _PICKLE_VIA_ENCODING_ATTRS = True
    """The underlying TableauSimulator can't be pickled directly."""

    _state: _TableauSimulator
    """Underlying state object."""

    qubit_labels: list[QubitTypes]
    """Qubit labels.

    These are used to map local ints
    to global ints in
    [](api:StimCircuitGateRep) reps.
    """

    @property
    def state(self) -> _TableauSimulator:
        """Get the underlying STIM TableauSimulator state object.

        Returns
        -------
        _TableauSimulator
            The internal STIM TableauSimulator object that represents the quantum state.
        """
        return self._state

    @property
    def input_reps(self) -> list[type[GateRep | InstrumentRep]]:
        return [
            StimCircuitGateRep,
            ProbabilisticStimGateRep,
            ZBasisProjectionInstrumentRep,
            ZBasisPrePostInstrumentRep,
            StimCircuitInstrumentRep,
        ]

    def __init__(
        self,
        state: STIMStateLike,
        qubit_labels: Sequence[QubitTypes] | None = None,
        seed: int | SeedSequence | None = None,
    ) -> None:
        """
        Parameters
        ----------
        state:
            A representation of the underlying state. If an integer is passed,
            an all-0 state with that number of qubits is passed

        qubit_labels:
            Optional qubit labels. If not provided, the default range of ints
            is used.

        seed:
            Optional RNG seed: an integer or a NumPy `SeedSequence`. If None,
            fresh entropy is used. The sequence is kept in `seed_sequence`.

        Notes
        -----
        STIM's [](api:stim.TableauSimulator) has its own generator. It is
        seeded from a child of the state's `seed_sequence`, so it shares no
        seed bits with the NumPy generator. An in-memory copy continues both
        streams. A state read back or unpickled continues its NumPy generator
        exactly, but starts its tableau simulator on a new stream derived
        from the seed sequence and the restore count, so reading one file
        twice gives the same draws, and they aren't the draws an
        uninterrupted run would have made.

        A caller who hands the same `SeedSequence` to a state and also spawns
        from it gets a child that collides with the tableau's, so each state
        should get its own sequence.
        """
        if not is_backend_available("stim_state"):
            raise ImportError(
                "STIM backend is not available. "
                "Please install stim: pip install loqs[stim]"
            )
        self.qubit_labels = []
        if isinstance(state, STIMQuantumState):
            # Continue the source's tableau stream; a seed reseeds it below
            self._state = state._state.copy(copy_rng=True)
            self.qubit_labels = state.qubit_labels
        elif isinstance(state, _TableauSimulator):
            self._state = state.copy(copy_rng=True)
        elif isinstance(state, _Tableau):
            self._state = _TableauSimulator()
            self._state.set_inverse_tableau(state)
        elif isinstance(state, int):
            self._state = _TableauSimulator()
            self._state.set_num_qubits(state)
        elif isinstance(state, Sequence) and all(
            [el in [0, 1] for el in state]
        ):
            self._state = _TableauSimulator()
            self._state.set_num_qubits(len(state))
            # Flip specified bits
            for bit, val in enumerate(state):
                if val:
                    self.state.x(bit)
        else:
            raise ValueError(
                f"Cannot initialize TableauSimulator from {state}"
            )

        if qubit_labels is not None:
            self.qubit_labels = list(qubit_labels)
        if (
            len(self.qubit_labels) == 0
        ):  # We haven't set it yet, default to ints
            self.qubit_labels = list(range(self.state.num_qubits))
        assert (
            len(self.qubit_labels) == self.state.num_qubits
        ), "Must specify a qubit label for every qubit"

        if seed is None and isinstance(
            state, (STIMQuantumState, _TableauSimulator)
        ):
            # Keep the copied tableau stream; only the NumPy side is new
            super().reset_seed(None)
        else:
            self.reset_seed(seed)

        self.latest_applied_circuit = _Circuit()
        """What the last `apply_reps_inplace` ran, as qubit indices into
        `qubit_labels` (not the labels themselves)."""
        self.latest_measurement_labels: list[QubitTypes] = []

    def __str__(self) -> str:
        s = f"Physical {self.name} state:\n"
        s += f"  STIM state on {self.state.num_qubits} qubits"
        s += f" ([{self.qubit_labels[0]},...,{self.qubit_labels[-1]}])\n"
        return s

    def apply_reps_inplace(
        self, reps: Sequence, reset_latest_circ: bool = True
    ) -> OutcomeDict:
        outcomes: OutcomeDict = defaultdict(list)

        if reset_latest_circ:
            self.latest_applied_circuit = _Circuit()

        for rep in reps:
            if isinstance(rep, GateRep):
                self._apply_gate_rep(rep)
            elif isinstance(rep, InstrumentRep):
                rep_outcomes = self._apply_instrument_rep(rep)

                # Merge outcomes with already observed outcomes
                for k, v in rep_outcomes.items():
                    outcomes[k].extend(v)
            else:
                raise NotImplementedError(
                    f"Cannot apply unknown rep type {type(rep).__name__}"
                )

        return outcomes

    def apply_reps(
        self, reps: Sequence
    ) -> tuple[STIMQuantumState, OutcomeDict]:
        return super().apply_reps(reps)

    def copy(self) -> STIMQuantumState:
        # No seed, so the tableau stream is carried over
        new_state = type(self)(self.state, self.qubit_labels)
        new_state.seed_sequence = self.seed_sequence
        new_state.seeded = self.seeded
        new_state._rng = deepcopy(self._rng)
        new_state._tableau_restores = self._tableau_restores
        return new_state

    _tableau_restores: int = 0
    """Times this state's lineage has been restored from disk or a pickle."""

    def _tableau_seed(self) -> int:
        """Integer seed for the tableau simulator, from a child sequence
        keyed by the restore count (just `0` for a never-restored state)."""
        if self._tableau_restores == 0:
            child = child_seed_sequence(self.seed_sequence, 0)
        else:
            child = child_seed_sequence(
                self.seed_sequence, 0, self._tableau_restores
            )
        return seed_word(child)

    def _restore_instance_attrs(self, attrs: Mapping[str, Any]) -> None:
        super()._restore_instance_attrs(attrs)
        self._tableau_restores = attrs["_tableau_restores"] + 1
        self._state = self._state.copy(
            copy_rng=False, seed=self._tableau_seed()
        )

    def reset_seed(self, new_seed: int | SeedSequence | None) -> None:
        """Reset the random seed for the quantum state.

        Seeds the NumPy generator as the base class does, and also forces a
        fresh generator in the underlying [](api:stim.TableauSimulator),
        seeded from a child of the state's `seed_sequence`.

        Parameters
        ----------
        new_seed : int | SeedSequence | None
            The new random seed to use. If None, fresh entropy is used.
        """
        super().reset_seed(new_seed)
        self._tableau_restores = 0
        # We explicitly don't want to copy RNG here, force a new RNG seed
        self._state = self._state.copy(
            copy_rng=False, seed=self._tableau_seed()
        )

    @singledispatchmethod
    def _apply_gate_rep(self, rep: GateRep) -> None:
        raise NotImplementedError(
            f"Cannot apply {type(rep).__name__} to {self.name}"
        )

    @_apply_gate_rep.register
    def _(self, rep: StimCircuitGateRep) -> None:
        qubits = rep.qubit_labels
        circuit_str = rep.circuit_str

        if len(qubits) == 0:
            # This is a STIM annotation or comment, pass it on to applied circuit directly
            self.latest_applied_circuit += _Circuit(circuit_str)
            return

        # We have two types of indices here
        # Local: The placeholder/template qubit used in the rep
        # Internal: The qubit label index
        local_to_internal = {}
        for i, q in enumerate(qubits):
            # Only a string can be negated; other labels are looked up as is
            negated = isinstance(q, str) and q.startswith("!")
            global_label = q[1:] if isinstance(q, str) and negated else q
            try:
                index = self.qubit_labels.index(global_label)
            except ValueError:
                index = self.qubit_labels.index(int(global_label))
            local_to_internal[str(i)] = f"{'!' if negated else ''}{index}"

        # Split string for easy processing
        internal_lines = []
        for line in circuit_str.split("\n"):
            # Parse the line rather than splitting it on whitespace, since
            # its arguments may hold spaces, e.g. PAULI_CHANNEL_1(0.1, 0.2, 0.3)
            instruction = _separate_stimcircuit_instruction(line)[0]
            if len(instruction) == 0:
                # Skip empty line or comment
                continue

            match = _STIM_LINE.match(instruction)
            assert match is not None, f"Not a STIM instruction: {line!r}"
            name, tag, args, rest = match.groups("")
            command = name + tag
            targets = rest.split()

            # Refuse before mapping targets or running anything
            has_rec = any(t.startswith("rec[") for t in targets)
            if command in ("MPP", "MXX", "MYY", "MZZ") and (
                command in self._unrecorded_measurements
            ):
                raise _joint_measurement_refusal(command)
            if command in self._unrecorded_measurements:
                raise NotImplementedError(
                    f"STIMQuantumState can't record the outcomes of {command}"
                )

            if command == "MPP" or has_rec:
                # The line's own qubit indices are the local ones
                text = "\n".join(
                    _reindex_stim_circuit_lines(
                        _Circuit(instruction),
                        {
                            int(k): int(v.strip("!"))
                            for k, v in local_to_internal.items()
                        },
                    )
                )
                internal_lines.append(text)
                continue

            # Pull measurement labels, if they exist
            if command in self._recorded_measurements:
                self.latest_measurement_labels.extend(
                    self.qubit_labels[int(local_to_internal[t].strip("!"))]
                    for t in targets
                )

            # Instruction and arguments are unchanged
            internal_lines.append(
                " ".join(
                    [command + args, *(local_to_internal[t] for t in targets)]
                )
            )

        internal_circuit = _Circuit("\n".join(internal_lines))
        self.state.do_circuit(internal_circuit)

        self._record_applied(internal_circuit)

    def _record_applied(self, internal_circuit: _Circuit) -> None:
        """Append what was run to the applied circuit, for decoding.

        The text holds qubit indices into `qubit_labels`.
        """
        self.latest_applied_circuit += internal_circuit

    @_apply_gate_rep.register
    def _(self, rep: ProbabilisticStimGateRep) -> None:
        qubits = rep.qubit_labels
        operations = rep.operations
        probs = [r[1] for r in operations]

        # Pick an op to apply
        idx_to_apply = self._rng.choice(
            list(range(len(operations))), p=np.asarray(probs)
        )

        rep_to_apply = StimCircuitGateRep(operations[idx_to_apply][0], qubits)

        # Apply chosen op
        self.apply_reps_inplace([rep_to_apply], reset_latest_circ=False)

    @singledispatchmethod
    def _apply_instrument_rep(self, rep: InstrumentRep) -> OutcomeDict:
        raise NotImplementedError(
            f"Cannot apply {type(rep).__name__} to {self.name}"
        )

    @_apply_instrument_rep.register
    def _(self, rep: ZBasisProjectionInstrumentRep) -> OutcomeDict:
        qubits = rep.qubit_labels
        assert len(qubits) > 0

        outcomes: OutcomeDict = defaultdict(list)
        reset = rep.reset
        include_outcomes = rep.include_outcome
        self._check_projection_has_stim_form(reset, include_outcomes)

        for qbit in qubits:
            cbit = self._measure_and_reset(qbit, reset, include_outcomes)
            if cbit is not None:
                outcomes[qbit].append(cbit)
        return outcomes

    @staticmethod
    def _check_projection_has_stim_form(
        reset: int | None, include_outcome: bool
    ) -> None:
        if reset is None and not include_outcome:
            raise NotImplementedError(
                "A projection that neither resets nor reports its outcome "
                "has no STIM form, so the STIM state doesn't run it"
            )

    @_apply_instrument_rep.register
    def _(self, rep: ZBasisPrePostInstrumentRep) -> OutcomeDict:
        qubits = rep.qubit_labels
        assert len(qubits) > 0

        outcomes: OutcomeDict = defaultdict(list)
        reset = rep.reset
        include_outcomes = rep.include_outcome
        self._check_projection_has_stim_form(reset, include_outcomes)

        # is_rep_compatible is backend-specific, so still checked here.
        preop = rep.pre_op
        postop = rep.post_op
        assert is_rep_compatible(type(preop), self.input_reps)
        assert is_rep_compatible(type(postop), self.input_reps)

        # Apply the pre-op
        self.apply_reps_inplace([preop], reset_latest_circ=False)

        # Do perfect measurement
        for qbit in qubits:
            cbit = self._measure_and_reset(qbit, reset, include_outcomes)
            if cbit is not None:
                outcomes[qbit].append(cbit)

        # Apply the post-op
        self.apply_reps_inplace([postop], reset_latest_circ=False)
        return outcomes

    @_apply_instrument_rep.register
    def _(self, rep: StimCircuitInstrumentRep) -> OutcomeDict:
        qubits = rep.qubit_labels
        assert len(qubits) > 0

        outcomes: OutcomeDict = defaultdict(list)
        circuit_str = rep.circuit_str

        self.latest_measurement_labels = []
        start = len(self.state.current_measurement_record())

        # We'll reuse the gate apply code...
        self.apply_reps_inplace(
            [StimCircuitGateRep(circuit_str, qubits)],
            reset_latest_circ=False,
        )

        # but then read only the bits this circuit wrote, which must match
        # the recorded labels one to one (a tagged M, say, breaks the match)
        mr_entries = self.state.current_measurement_record()[start:]
        if len(mr_entries) != len(self.latest_measurement_labels):
            raise NotImplementedError(
                f"{circuit_str!r} wrote {len(mr_entries)} record bits for "
                f"{len(self.latest_measurement_labels)} recorded labels; "
                "STIMQuantumState can't match them"
            )

        for qbit, cbit in zip(self.latest_measurement_labels, mr_entries):
            outcomes[qbit].append(int(cbit))

        return outcomes

    def _measure_and_reset(
        self, qubit: QubitTypes, reset: int | None, reported: bool
    ) -> int | None:
        """Measure and reset one qubit; returns the bit, or None when the
        outcome isn't reported (then nothing is measured, so no record bit
        is written)."""
        qidx = self.qubit_labels.index(qubit)
        if reported:
            cbit: int | None = int(self.state.measure(qidx))
            commands = ["M" if reset is None else "MR"]
        else:
            # Only a reset has a STIM form without an outcome (`R`)
            assert reset is not None
            cbit = None
            commands = ["R"]

        if reset is not None:
            # Reset to 0
            self.state.reset(qidx)

            # Reset to 1, if needed
            if reset == 1:
                self.state.x(qidx)
                commands.append("X")

        self._record_applied(
            _Circuit("\n".join(f"{c} {qidx}" for c in commands))
        )
        return cbit

    def _get_encoding_attr(self, attr, ignore_no_serialize_flags=False):
        if attr == "_stim_state_vector":
            # The tableau itself (six small bit-packed arrays, O(n^2) bits)
            # rather than its exponentially-sized dense state vector -- the
            # same information `state_vector()` would derive, at a fraction
            # of the size and with no exponential reconstruction cost.
            return self.state.current_inverse_tableau().to_numpy(
                bit_packed=True
            )

        # Otherwise fallback
        return super()._get_encoding_attr(attr, ignore_no_serialize_flags)

    @classmethod
    def _from_decoded_attrs(cls: type[T], attr_dict: Mapping) -> T:
        qubit_labels = attr_dict["qubit_labels"]
        # "seed" is no longer written, but an older file may still have
        # it -- restoring it there is harmless (if not genuinely
        # meaningful; see _SERIALIZE_ATTRS's own note on why it's dropped).
        seed = attr_dict.get("seed")
        encoded_tableau = attr_dict["_stim_state_vector"]

        if isinstance(encoded_tableau, np.ndarray):
            # A dense state vector, from a file written before this class
            # stored the tableau's own compact bit-packed form directly.
            tableau = _Tableau.from_state_vector(
                encoded_tableau, endian="little"
            )
        else:
            x2x, x2z, z2x, z2z, x_signs, z_signs = encoded_tableau
            tableau = _Tableau.from_numpy(
                x2x=x2x,
                x2z=x2z,
                z2x=z2x,
                z2z=z2z,
                x_signs=x_signs,
                z_signs=z_signs,
            )

        obj = cls(tableau, qubit_labels=qubit_labels)
        obj.reset_seed(seed)
        return obj
