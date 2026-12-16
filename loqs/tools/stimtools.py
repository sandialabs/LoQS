#####################################################################################################################
# Logical Qubit Simulator (LoQS) v. 1.3                                                                           #
# Copyright 2026 National Technology & Engineering Solutions of Sandia, LLC (NTESS).                                #
# Under the terms of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software. #
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except                  #
# in compliance with the License.  You may obtain a copy of the License at                                          #
# http://www.apache.org/licenses/LICENSE-2.0 or in the LICENSE file in the root LoQS directory.                     #
#####################################################################################################################

"""Helpers for running STIM circuits in LoQS.

[](api:build_stim_model) builds the ideal model for a STIM circuit's gates,
[](api:stim_record_from_outcomes) rebuilds STIM's measurement record,
detector events and observable flips from the outcomes of a LoQS run, and
[](api:build_stim_decoder_instruction) decodes them with PyMatching.
[](api:build_stim_memory_code) turns a STIM memory circuit into a
[](api:QECCode) whose decoder follows the program's round count, and
[](api:build_stimflow_code) turns named stimflow chunks into a
[](api:QECCode) with one instruction per chunk.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import functools
import itertools
import json
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray
import stim

from loqs.backends.circuit.stimcircuit import (
    STIMPhysicalCircuit,
    _is_pauli_target,
    _joint_measurement_refusal,
)
from loqs.backends.model.dictmodel import DictNoiseModel
from loqs.backends.reps import (
    GateRep,
    KrausGateRep,
    StimCircuitGateRep,
    StimCircuitInstrumentRep,
    UnitaryGateRep,
    ZBasisPrePostInstrumentRep,
    ZBasisProjectionInstrumentRep,
    convert as convert_rep,
)
from loqs.backends.state.stimstate import STIMQuantumState
from loqs.core import Frame, HistoryResults, Instruction, QECCode
from loqs.core.instructions.builders import build_physical_circuit_instruction
from loqs.core.baseprogramresults import BaseProgramResults

if TYPE_CHECKING:
    # stimflow is an optional extra, imported at runtime only where used
    import stimflow

    StimflowNoise: TypeAlias = (
        stimflow.NoiseModel
        | DictNoiseModel
        | Callable[[stim.Circuit], stim.Circuit]
    )

# Per instrument name: (basis, measures, resets)
_INSTRUMENTS = {
    "R": ("Z", False, True),
    "RX": ("X", False, True),
    "RY": ("Y", False, True),
    "M": ("Z", True, False),
    "MX": ("X", True, False),
    "MY": ("Y", True, False),
    "MR": ("Z", True, True),
    "MRX": ("X", True, True),
    "MRY": ("Y", True, True),
}


class StimRecord(NamedTuple):
    """STIM's view of a set of runs, each array shaped `(shots, n)`."""

    measurements: NDArray
    detectors: NDArray
    observables: NDArray


def _unitary(name: str) -> NDArray:
    # STIM returns single precision; the polar factor restores unitarity
    tableau = stim.Tableau.from_named_gate(name)
    matrix = tableau.to_unitary_matrix(endian="big").astype(complex)
    u, _, vh = np.linalg.svd(matrix)
    return u @ vh


def _paulis(n: int) -> list[NDArray]:
    singles = [np.eye(2)] + [_unitary(p) for p in "XYZ"]
    return [
        functools.reduce(np.kron, ps)
        for ps in itertools.product(singles, repeat=n)
    ]


def _channel(
    unitary: NDArray,
    errors: list[tuple[NDArray, float]],
    after: bool,
    qubits: tuple,
) -> GateRep:
    """A unitary with a Pauli error channel applied after (or before) it."""
    errors = [(e, w) for e, w in errors if w > 0]
    if all(np.allclose(e, np.eye(len(e))) for e, _ in errors):
        return UnitaryGateRep(unitary, qubits)
    kraus = [
        (np.sqrt(w) * (e @ unitary if after else unitary @ e), float(w))
        for e, w in errors
    ]
    return KrausGateRep(kraus, qubits)


def _flip(basis: str, p: float) -> list[tuple[NDArray, float]]:
    flip = _unitary("Z" if basis == "X" else "X")
    return [(np.eye(2), 1 - p), (flip, p)]


def _stim_circuit_of(
    circuit: STIMPhysicalCircuit | stim.Circuit | QECCode,
) -> stim.Circuit:
    """The `stim.Circuit` of a circuit, or of all a code's STIM circuits."""
    if isinstance(circuit, QECCode):
        parts = [
            inst.data["circuit"].circuit
            for inst in circuit.instructions.values()
            if isinstance(inst.data.get("circuit"), STIMPhysicalCircuit)
        ]
        if not parts:
            raise ValueError(
                f"QECCode {circuit.name!r} has no STIMPhysicalCircuit "
                "instruction to build a model from"
            )
        return sum(parts, stim.Circuit())
    if isinstance(circuit, STIMPhysicalCircuit):
        return circuit.circuit
    return circuit


def build_stim_model(
    circuit: STIMPhysicalCircuit | stim.Circuit | QECCode,
    gaterep: type[GateRep] = StimCircuitGateRep,
    after_clifford_depolarization: float = 0.0,
    after_reset_flip_probability: float = 0.0,
    before_measure_flip_probability: float = 0.0,
) -> DictNoiseModel:
    """Build the model for the gates a STIM circuit uses.

    The model has a generic entry for each unitary gate, reset and
    measurement in the circuit, plus `X`, `Y` and `Z` so error injection
    works. The three probabilities place Pauli noise as
    `stim.Circuit.generated` does: depolarizing noise after each gate
    except `I`, a flip after each reset, and a flip before each measurement
    (and after the reset in `MR`-type measurements). The flip is X-type for
    the Z and Y bases and Z-type for the X basis.

    Parameters
    ----------
    circuit:
        The circuit whose gate set the model covers. For a
        [](api:QECCode), the circuits of all its
        [](api:STIMPhysicalCircuit) instructions (such as those of
        [](api:build_stim_memory_code) or [](api:build_stimflow_code)).

    gaterep:
        [](api:StimCircuitGateRep) (default) builds STIM text for the STIM
        state. Any other [](api:GateRep) class builds dense reps for a dense
        state; with noise, use [](api:KrausGateRep) or
        [](api:QSimSuperopGateRep), since [](api:UnitaryGateRep) can't
        hold it.

    after_clifford_depolarization:
        Depolarizing strength after each gate except `I`.

    after_reset_flip_probability:
        Flip probability after each reset.

    before_measure_flip_probability:
        Flip probability before each measurement.

    A pass-through line (`MPP`, or a gate controlled by a `rec` bit) gets
    no model entry and no model noise: its own arguments and the circuit's
    noise lines pass through as written.

    Returns
    -------
    DictNoiseModel
        The model.

    Raises
    ------
    ValueError
        If a probability is outside `[0, 1]`, or `circuit` is a
        [](api:QECCode) with no [](api:STIMPhysicalCircuit) instruction.

    NotImplementedError
        If the circuit has an instruction other than a unitary gate, reset,
        measurement, annotation, noise channel or `MPP`, or a gate with
        Pauli targets; or if `before_measure_flip_probability` is positive
        and the circuit has an `MPP`.
    """
    pd = after_clifford_depolarization
    pr = after_reset_flip_probability
    pm = before_measure_flip_probability
    if any(not 0 <= p <= 1 for p in (pd, pr, pm)):
        raise ValueError(
            f"Probabilities must be in [0, 1], got {(pd, pr, pm)}"
        )
    circuit = _stim_circuit_of(circuit)

    gates, instruments = ["X", "Y", "Z"], []
    for name in dict.fromkeys(i.name for i in circuit.flattened()):
        data = stim.gate_data(name)
        if name == "MPP":
            if pm > 0:
                raise NotImplementedError(
                    "build_stim_model can't place measurement noise on MPP"
                )
        elif name in _INSTRUMENTS:
            instruments.append(name)
        elif data.is_unitary and not data.takes_pauli_targets:
            gates.append(name)
        elif name in ("MXX", "MYY", "MZZ"):
            raise _joint_measurement_refusal(name)
        elif data.is_unitary or data.produces_measurements or data.is_reset:
            raise NotImplementedError(
                f"STIM instruction {name} can't be built into a model"
            )

    stim_text = gaterep is StimCircuitGateRep
    gate_dict: dict = {}
    for name in dict.fromkeys(gates):
        unitary = _unitary(name)
        n = int(np.log2(unitary.shape[0]))
        qubits = (0, 1)[:n]
        noisy = pd > 0 and name != "I"
        if stim_text:
            targets = " ".join(map(str, qubits))
            text = f"{name} {targets}"
            if noisy:
                text += f"\nDEPOLARIZE{n}({pd}) {targets}"
            gate_dict[name] = StimCircuitGateRep(text, ())
        else:
            errors = [(e, pd / (4**n - 1)) for e in _paulis(n)[1:]]
            errors += [(np.eye(2**n), 1 - pd)]
            rep = _channel(unitary, errors if noisy else [], True, qubits)
            gate_dict[name] = convert_rep(rep, gaterep, qubits)

    inst_dict: dict = {}
    for name in instruments:
        basis, measures, resets = _INSTRUMENTS[name]
        p_before = pm if measures else 0.0
        p_after = pr if resets else 0.0
        if stim_text:
            err = "Z_ERROR" if basis == "X" else "X_ERROR"
            lines = [f"{err}({p_before}) 0"] * bool(p_before)
            lines.append(f"{name} 0")
            lines += [f"{err}({p_after}) 0"] * bool(p_after)
            inst_dict[name] = StimCircuitInstrumentRep("\n".join(lines), ())
            continue
        reset: Literal[0, None] = 0 if resets else None
        if basis == "Z" and not (p_before or p_after):
            inst_dict[name] = ZBasisProjectionInstrumentRep(
                reset, measures, (0,)
            )
            continue
        to_z = {
            "Z": np.eye(2),
            "X": _unitary("H"),
            "Y": _unitary("H") @ _unitary("S_DAG"),
        }[basis]
        pre = _channel(to_z, _flip(basis, p_before), False, (0,))
        post = _channel(to_z.conj().T, _flip(basis, p_after), True, (0,))
        inst_dict[name] = ZBasisPrePostInstrumentRep(
            reset,
            measures,
            convert_rep(pre, gaterep, (0,)),
            convert_rep(post, gaterep, (0,)),
            (0,),
        )

    if stim_text:
        gatereps: list = [StimCircuitGateRep]
        instreps: list = [StimCircuitInstrumentRep]
    else:
        gatereps = [gaterep]
        instreps = [ZBasisProjectionInstrumentRep, ZBasisPrePostInstrumentRep]
    return DictNoiseModel(
        gate_dict, inst_dict, gatereps=gatereps, instreps=instreps
    )


@functools.lru_cache(maxsize=32)
def _label_order(
    circuit_str: str, labels: tuple, unlabeled: bool = False
) -> tuple:
    """The qubit label behind each bit of the measurement record.

    With `unlabeled`, each bit an `MPP` writes has label `None`; any other
    instruction that writes bits without a qubit still raises.
    """
    order: list = []
    for inst in stim.Circuit(circuit_str).flattened():
        # The instructions the STIM state files under a qubit label
        if inst.name in STIMQuantumState._recorded_measurements:
            order += [labels[t.value] for t in inst.targets_copy()]
        elif unlabeled and inst.name == "MPP":
            order += [None] * inst.num_measurements
        elif stim.gate_data(inst.name).produces_measurements:
            raise NotImplementedError(
                f"{inst.name} writes measurement record bits that LoQS "
                "can't attribute to qubits"
            )
    return tuple(order)


@functools.lru_cache(maxsize=32)
def _m2d_converter(circuit_str: str) -> Any:
    circuit = stim.Circuit(circuit_str)
    for inst in circuit.flattened():
        if inst.name == "OBSERVABLE_INCLUDE" and any(
            _is_pauli_target(t) for t in inst.targets_copy()
        ):
            raise NotImplementedError(
                "LoQS rebuilds observables from the measurement record, "
                "which can't hold a Pauli-target OBSERVABLE_INCLUDE term. "
                "Write the observable with rec targets (with stimflow, use "
                "the transversal init and measure chunks, not the magic "
                "ones)."
            )
    return circuit.compile_m2d_converter()


def _shot_record(shot: Any, order: tuple) -> NDArray:
    """One shot's measurement record, from its per-label outcomes."""
    if isinstance(shot, Mapping):
        shot = [shot]
    outcomes: dict = {}
    for frame in shot:
        for label, vals in (frame or {}).items():
            outcomes.setdefault(label, []).extend(np.atleast_1d(vals))

    expected = {lbl: order.count(lbl) for lbl in dict.fromkeys(order)}
    got = {lbl: len(v) for lbl, v in outcomes.items()}
    if got != expected:
        raise ValueError(
            f"Outcome counts per qubit {got} don't match the circuit's "
            f"measurements {expected}"
        )
    seen = dict.fromkeys(outcomes, 0)
    record = []
    for label in order:
        record.append(outcomes[label][seen[label]])
        seen[label] += 1
    return np.array(record, dtype=bool)


def stim_record_from_outcomes(
    circuit: STIMPhysicalCircuit | stim.Circuit,
    outcomes: BaseProgramResults | Sequence[Any],
) -> StimRecord:
    """Rebuild STIM's measurement record, detectors and observables.

    Parameters
    ----------
    circuit:
        The circuit that was run. A `stim.Circuit` is wrapped in a
        [](api:STIMPhysicalCircuit) so its qubit labels match the run's.

    outcomes:
        A [](api:HistoryResults), or a sequence of shots. Each shot is a
        mapping from qubit label to outcomes, or a sequence of such mappings
        (or `None`) with one per frame; the outcomes are joined in frame
        order.

    Returns
    -------
    StimRecord
        Boolean arrays of shape `(shots, n)`.

    Raises
    ------
    TypeError
        If `outcomes` is a [](api:BaseProgramResults) that keeps only outputs.

    ValueError
        If a qubit's number of outcomes differs from the circuit's, or a
        qubit the circuit never measures has outcomes.

    NotImplementedError
        If the circuit writes record bits that LoQS can't attribute to a
        qubit, such as `MPP` or `MPAD`, or has an `OBSERVABLE_INCLUDE` with a
        Pauli target.
    """
    if not isinstance(circuit, STIMPhysicalCircuit):
        circuit = STIMPhysicalCircuit(circuit, suppress_tick_warning=True)
    if isinstance(outcomes, BaseProgramResults) and not isinstance(
        outcomes, HistoryResults
    ):
        raise TypeError(
            "Rebuilding a record needs full histories (a HistoryResults), "
            f"got an outputs-only {type(outcomes).__name__}"
        )
    if isinstance(outcomes, HistoryResults):
        all_shots: Any = outcomes.collect_shot_data(
            "measurement_outcomes", "all"
        )
    else:
        all_shots = outcomes

    text = str(circuit.circuit)
    order = _label_order(text, tuple(circuit.qubit_labels))
    shots = [_shot_record(shot, order) for shot in all_shots]
    measurements = np.array(shots, dtype=bool).reshape(len(shots), len(order))
    detectors, observables = _m2d_converter(text).convert(
        measurements=measurements, separate_observables=True
    )
    return StimRecord(measurements, detectors, observables)


@functools.lru_cache(maxsize=32)
def _matching(dem_str: str) -> Any:
    import pymatching

    return pymatching.Matching.from_detector_error_model(
        stim.DetectorErrorModel(dem_str)
    )


def _stim_decoder_apply_fn(
    circuit_str: str,
    qubit_labels: list,
    dem_str: str,
    measurement_outcomes: Any,
) -> Frame:
    """Decode one shot's outcomes with the DEM's PyMatching decoder.

    The bits of an `MPP` are read from the label `None`, in record order.
    """
    order = _label_order(circuit_str, tuple(qubit_labels), unlabeled=True)
    record = _shot_record(measurement_outcomes, order)
    detectors, observables = _m2d_converter(circuit_str).convert(
        measurements=record.reshape(1, -1), separate_observables=True
    )
    predicted = _matching(dem_str).decode(detectors[0])
    observed = observables[0]
    return Frame(
        {
            "detectors": [int(d) for d in detectors[0]],
            "observables": [int(o) for o in observed],
            "predicted_observables": [int(o) for o in predicted],
            "logical_error": bool(np.any(predicted != observed)),
        }
    )


def _stim_decoder_batch(
    measurements: NDArray,
    record_labels: Sequence,
    circuit_str: str,
    qubit_labels: Sequence,
    dem_str: str,
) -> dict | None:
    """Decode many shots' records at once, as `_stim_decoder_apply_fn` does.

    `measurements` is `(shots, n)` and `record_labels` the qubit label
    behind each column. Returns `None` when the labels aren't the
    circuit's record order, so the caller falls back to decoding per shot.
    The bits of an `MPP` have label `None`.
    """
    order = _label_order(circuit_str, tuple(qubit_labels), unlabeled=True)
    if tuple(record_labels) != order:
        return None
    detectors, observables = _m2d_converter(circuit_str).convert(
        measurements=measurements, separate_observables=True
    )
    predicted = _matching(dem_str).decode_batch(detectors)
    observed = observables.astype(np.uint8)
    return {
        "detectors": detectors.astype(np.uint8),
        "observables": observed,
        "predicted_observables": predicted.astype(np.uint8),
        "logical_error": np.any(predicted != observed, axis=1),
    }


def _decoder_dem(
    circuit: stim.Circuit, dem: stim.DetectorErrorModel | None
) -> str:
    """The DEM text a decoder for `circuit` uses, checked at build time."""
    try:
        import pymatching  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "PyMatching is not installed, cannot use pymatching decoder. "
            "Please install pymatching: pip install loqs[pymatching]"
        ) from e

    if dem is None:
        dem = circuit.detector_error_model(decompose_errors=True)
    if not any(inst.type == "error" for inst in dem.flattened()):
        raise ValueError(
            "The detector error model has no error mechanisms, so the "
            "decoder would never correct anything. Pass `dem=` (decoder), "
            "`dem_circuit=` (memory code) or `dem_noise_model=` "
            "(stimflow code) so the DEM comes from a noisy copy of the "
            "circuit."
        )
    if dem.num_detectors != circuit.num_detectors:
        raise ValueError(
            f"The DEM has {dem.num_detectors} detectors but the circuit "
            f"has {circuit.num_detectors}"
        )
    dem_str = str(dem)
    _matching(dem_str)  # fail early
    _m2d_converter(str(circuit))  # refuses what it can't convert
    return dem_str


def build_stim_decoder_instruction(
    circuit: STIMPhysicalCircuit | stim.Circuit,
    dem: stim.DetectorErrorModel | None = None,
    name: str = "STIM DEM decoder",
) -> Instruction:
    """Build an instruction that decodes a STIM circuit's run with PyMatching.

    It rebuilds the measurement record from the program's measurement
    outcomes, and adds the frame keys `detectors`, `observables`,
    `predicted_observables` (lists of 0/1) and `logical_error` (whether any
    prediction differs from the observed flip). It applies no correction.
    An `MPP`'s bits are read from the label `None`, which only
    [](api:StimEngine)'s batched path fills. Its data is plain text and
    lists, so the instruction survives saving and loading a program.

    Parameters
    ----------
    circuit:
        The circuit the program runs. A `stim.Circuit` is wrapped in a
        [](api:STIMPhysicalCircuit) so its qubit labels match the run's.

    dem:
        The detector error model to decode with. Defaults to
        `circuit.detector_error_model(decompose_errors=True)`, which is
        empty when the noise comes from a LoQS model rather than the circuit;
        pass the DEM of a noisy copy of the circuit then.

    name:
        Instruction name.

    Raises
    ------
    ValueError
        If the DEM has no error mechanisms, or its detector count differs
        from the circuit's.

    NotImplementedError
        If the circuit has an `OBSERVABLE_INCLUDE` with a Pauli target,
        which LoQS can't rebuild from the measurement record.
    """
    if not isinstance(circuit, STIMPhysicalCircuit):
        circuit = STIMPhysicalCircuit(circuit, suppress_tick_warning=True)
    text = str(circuit.circuit)
    dem_str = _decoder_dem(circuit.circuit, dem)

    return Instruction(
        _stim_decoder_apply_fn,
        data={
            "circuit_str": text,
            "qubit_labels": list(circuit.qubit_labels),
            "dem_str": dem_str,
        },
        param_priorities={"measurement_outcomes": ["history[all]"]},
        name=name,
        type="STIM DEM decoder",
    )


def _split_memory(
    circuit: stim.Circuit,
) -> tuple[stim.Circuit, stim.Circuit, stim.Circuit]:
    """Split a memory circuit at its last top-level `REPEAT` block.

    Returns the operations before the block, the block's body and the
    operations after it.
    """
    blocks = [
        i
        for i, op in enumerate(circuit)
        if isinstance(op, stim.CircuitRepeatBlock)
    ]
    if not blocks:
        raise ValueError(
            "The circuit has no top-level REPEAT block to split rounds at "
            "(stim.Circuit.generated needs rounds >= 3 to emit one)"
        )
    i = blocks[-1]
    block = circuit[i]
    assert isinstance(block, stim.CircuitRepeatBlock)
    return circuit[:i], block.body_copy(), circuit[i + 1 :]


@functools.lru_cache(maxsize=32)
def _memory_counts(circuit_str: str) -> tuple[int, int]:
    """Measurements outside the repeat block, and in one body."""
    prefix, body, suffix = _split_memory(stim.Circuit(circuit_str))
    return prefix.num_measurements + suffix.num_measurements, (
        body.num_measurements
    )


@functools.lru_cache(maxsize=32)
def _memory_at(
    circuit_str: str, dem_circuit_str: str, rounds: int
) -> tuple[str, str]:
    """The circuit text and DEM text with the body run `rounds` times."""
    texts = []
    for text in (circuit_str, dem_circuit_str):
        prefix, body, suffix = _split_memory(stim.Circuit(text))
        texts.append(prefix + body * rounds + suffix)
    dem = texts[1].detector_error_model(decompose_errors=True)
    return str(texts[0]), str(dem)


def _memory_rounds(total: int, circuit_str: str) -> int:
    outside, per_round = _memory_counts(circuit_str)
    return max(0, (total - outside) // per_round)


def _stim_memory_decoder_apply_fn(
    circuit_str: str,
    dem_circuit_str: str,
    qubit_labels: list,
    measurement_outcomes: Any,
) -> Frame:
    """Decode one shot at the round count its outcomes imply."""
    shot = (
        [measurement_outcomes]
        if isinstance(measurement_outcomes, Mapping)
        else measurement_outcomes
    )
    total = sum(
        np.size(vals) for frame in shot for vals in (frame or {}).values()
    )
    text, dem = _memory_at(
        circuit_str, dem_circuit_str, _memory_rounds(total, circuit_str)
    )
    return _stim_decoder_apply_fn(
        text, qubit_labels, dem, measurement_outcomes
    )


def _stim_memory_decoder_batch(
    measurements: NDArray,
    record_labels: Sequence,
    circuit_str: str,
    dem_circuit_str: str,
    qubit_labels: Sequence,
) -> dict | None:
    """Decode many shots as `_stim_memory_decoder_apply_fn` does."""
    text, dem = _memory_at(
        circuit_str,
        dem_circuit_str,
        _memory_rounds(measurements.shape[1], circuit_str),
    )
    return _stim_decoder_batch(
        measurements, record_labels, text, qubit_labels, dem
    )


def _memory_map_qubits_fn(
    qubit_mapping: Mapping[str | int, str | int],
    qubit_labels: list,
    **kwargs,
) -> dict:
    new_kwargs = kwargs.copy()
    new_kwargs["qubit_labels"] = [
        qubit_mapping.get(lbl, lbl) for lbl in qubit_labels
    ]
    return new_kwargs


def build_stim_memory_code(
    circuit: STIMPhysicalCircuit | stim.Circuit,
    dem_circuit: STIMPhysicalCircuit | stim.Circuit | None = None,
    name: str = "STIM memory code",
) -> QECCode:
    """Turn a STIM memory circuit into a [](api:QECCode).

    The circuit is split at its last top-level `REPEAT` block: the
    operations before it are `Prep`, the block's body is
    `Syndrome Extraction` and the operations after it are `Final Measure`.
    `Decoder` decodes the whole run with PyMatching and adds the frame
    keys of [](api:build_stim_decoder_instruction). The program picks the
    round count by how many times it runs `Syndrome Extraction`, and the
    decoder works out that count from the outcomes it reads, so it needs no
    count of its own. It rebuilds the circuit and its DEM at that count.
    The code's patch qubits are the circuit's compacted qubit labels, and
    the data qubits are those measured only after the block. The program
    runs batched on [](api:StimEngine), decoder included.

    The decoder reads every outcome in the history, so the program must
    measure only this code's qubits, in one memory experiment. Circuits
    whose structure repeats with a period (`color_code:memory_xyz`, period
    3) only take round counts that keep the period's phase; other counts
    raise at decode.

    Parameters
    ----------
    circuit:
        The memory circuit. A `stim.Circuit` is wrapped in a
        [](api:STIMPhysicalCircuit), which compacts its qubit indices.

    dem_circuit:
        A noisy copy of the circuit to take the DEM from. Defaults to the
        circuit, which only has error mechanisms when it carries noise
        itself. Pass one when the noise comes from a LoQS model. It must
        equal `circuit` without noise, part by part, apart from repeat
        counts.

    name:
        The code's name; each instruction is named after it.

    Raises
    ------
    ValueError
        If the circuit has no top-level `REPEAT` block (for
        `stim.Circuit.generated`, `rounds >= 3` emits one) or its body
        measures nothing, if `dem_circuit` differs from `circuit` beyond
        noise and repeat counts, or if the DEM has no error mechanisms.

    NotImplementedError
        If the circuit has an `OBSERVABLE_INCLUDE` with a Pauli target,
        which LoQS can't rebuild from the measurement record.
    """
    if not isinstance(circuit, STIMPhysicalCircuit):
        circuit = STIMPhysicalCircuit(circuit, suppress_tick_warning=True)
    labels = list(circuit.qubit_labels)
    compact = circuit.circuit
    parts = _split_memory(compact)
    if not parts[1].num_measurements:
        raise ValueError("The circuit's REPEAT body has no measurements")

    if dem_circuit is None:
        dem_compact = compact
    else:
        if not isinstance(dem_circuit, STIMPhysicalCircuit):
            dem_circuit = STIMPhysicalCircuit(
                dem_circuit, suppress_tick_warning=True
            )
        dem_compact = dem_circuit.circuit
        dem_parts = _split_memory(dem_compact)
        if any(
            str(a.without_noise()) != str(b.without_noise())
            for a, b in zip(parts, dem_parts)
        ):
            raise ValueError(
                "`dem_circuit` doesn't match `circuit` once noise is "
                "removed (its repeat counts may differ)"
            )
    # Decoder checks at build, on the DEM at the input's own round count
    _decoder_dem(dem_compact, None)

    instructions = {}
    for key, part in zip(
        ("Prep", "Syndrome Extraction", "Final Measure"), parts
    ):
        instructions[key] = build_physical_circuit_instruction(
            STIMPhysicalCircuit(
                part, qubit_labels=labels, suppress_tick_warning=True
            ),
            name=f"{name} {key}",
        )
    instructions["Decoder"] = Instruction(
        _stim_memory_decoder_apply_fn,
        data={
            "circuit_str": str(compact),
            "dem_circuit_str": str(dem_compact),
            "qubit_labels": labels,
        },
        map_qubits_fn=_memory_map_qubits_fn,
        param_priorities={"measurement_outcomes": ["history[all]"]},
        name=f"{name} Decoder",
        type="STIM memory decoder",
    )

    def measured(part: stim.Circuit) -> list[int]:
        return [
            t.value
            for op in part.flattened()
            if op.name in STIMQuantumState._recorded_measurements
            for t in op.targets_copy()
        ]

    in_body = set(measured(parts[1]))
    data = list(
        dict.fromkeys(
            labels[q] for q in measured(parts[2]) if q not in in_body
        )
    )
    return QECCode(instructions, labels, data, name=name)


def _as_hashable(value: Any) -> Any:
    """Turn the lists JSON makes of tuples back into (nested) tuples."""
    if isinstance(value, list):
        return tuple(_as_hashable(v) for v in value)
    return value


def _encode_pm(pm: Any) -> dict | None:
    """A stimflow `PauliMap` as plain JSON data."""
    if pm is None:
        return None
    return {
        "terms": sorted([q.real, q.imag, p] for q, p in pm.items()),
        "obs_name": pm.obs_name,
    }


def _decode_pm(data: dict | None) -> Any:
    import stimflow as sf

    if data is None:
        return None
    return sf.PauliMap(
        {complex(re, im): p for re, im, p in data["terms"]},
        obs_name=_as_hashable(data["obs_name"]),
    )


def _encode_flow(flow: Any) -> dict:
    """A stimflow `Flow` as plain JSON data."""
    return {
        "start": _encode_pm(flow.start),
        "end": _encode_pm(flow.end),
        "obs_name": flow.obs_name,
        "measurement_indices": list(flow.measurement_indices),
        "flags": sorted(
            flow.flags, key=lambda x: json.dumps(x, sort_keys=True)
        ),
        "center": (
            None
            if flow.center is None
            else [flow.center.real, flow.center.imag]
        ),
        "sign": flow.sign,
    }


def _decode_flow(data: dict) -> Any:
    import stimflow as sf

    return sf.Flow(
        start=_decode_pm(data["start"]),
        end=_decode_pm(data["end"]),
        measurement_indices=data["measurement_indices"],
        flags=[_as_hashable(f) for f in data["flags"]],
        center=None if data["center"] is None else complex(*data["center"]),
        sign=data["sign"],
    )


def _apply_stimflow_noise(
    circuit: stim.Circuit, noise: StimflowNoise | None, labels: list
) -> stim.Circuit:
    """Apply a noise model to a chunk's circuit, or pass `None` through."""
    import stimflow as sf

    if noise is None:
        return circuit
    if isinstance(noise, sf.NoiseModel):
        return noise.noisy_circuit(circuit)
    if isinstance(noise, DictNoiseModel):
        # Imported here: the engine module imports this one
        from loqs.engines.stim import _TracingSTIMState

        phys = STIMPhysicalCircuit(
            circuit, qubit_labels=labels, suppress_tick_warning=True
        )
        reps = noise.get_reps(
            phys, [StimCircuitGateRep], [StimCircuitInstrumentRep]
        )
        state = _TracingSTIMState(len(labels), labels)
        state.apply_reps_inplace(reps)
        return state.latest_applied_circuit
    if callable(noise):
        return noise(circuit)
    raise TypeError(
        "A stimflow noise model must be a stimflow NoiseModel, a LoQS "
        "DictNoiseModel or a callable taking and returning a "
        f"stim.Circuit, got {type(noise).__name__}"
    )


@functools.lru_cache(maxsize=32)
def _compile_stimflow_sequence(
    seq_names: tuple[str, ...], chunks_json: str
) -> tuple[str, str]:
    """Compile a sequence of named chunks into (circuit, DEM) text.

    The circuit is the executed one (with its own noise) and the DEM comes
    from the noisy copy for the decoder. Both rebuild the chunks with
    `wants_to_merge_*` off, so each chunk keeps its own ticks, as the
    separate LoQS instructions run them.
    """
    import stimflow as sf

    if not seq_names:
        raise ValueError(
            "The stimflow decoder found no chunk instruction in the "
            "program's history"
        )
    payload = json.loads(chunks_json)
    global_q2i = {
        complex(re, im): i for i, (re, im) in enumerate(payload["coords"])
    }
    exec_comp, dem_comp = sf.ChunkCompiler(), sf.ChunkCompiler()
    for comp in (exec_comp, dem_comp):
        comp.ensure_qubits_included(global_q2i.keys())
    for cname in seq_names:
        spec = payload["chunks"][cname]
        if spec["kind"] == "reflow":
            reflow = sf.ChunkReflow(
                out2in={
                    _decode_pm(o): [_decode_pm(x) for x in ins]
                    for o, ins in spec["out2in"]
                },
                discard_in=[_decode_pm(x) for x in spec["discard_in"]],
            )
            exec_comp.append(reflow)
            dem_comp.append(reflow)
            continue
        flows = [_decode_flow(f) for f in spec["flows"]]
        for comp, key in (
            (exec_comp, "circuit_str"),
            (dem_comp, "dem_circuit_str"),
        ):
            comp.append(
                sf.Chunk(
                    stim.Circuit(spec[key]),
                    flows=flows,
                    discarded_inputs=[
                        _decode_pm(x) for x in spec["discarded_inputs"]
                    ],
                    discarded_outputs=[
                        _decode_pm(x) for x in spec["discarded_outputs"]
                    ],
                    wants_to_merge_with_prev=False,
                    wants_to_merge_with_next=False,
                    q2i=global_q2i,
                    o2i={_as_hashable(k): v for k, v in spec["o2i"]},
                )
            )
    exec_circ = exec_comp.finish_circuit()
    dem_circ = dem_comp.finish_circuit()
    return str(exec_circ), _decoder_dem(dem_circ, None)


def _stimflow_seq(
    name_to_chunk: Mapping[str, str], executed_instructions: Any
) -> tuple[str, ...]:
    """The chunk names behind the executed chunk instructions, in order."""
    if isinstance(executed_instructions, Instruction):
        executed_instructions = [executed_instructions]
    return tuple(
        name_to_chunk[inst.name]
        for inst in executed_instructions
        if inst is not None and inst.name in name_to_chunk
    )


def _stimflow_decoder_apply_fn(
    chunks_json: str,
    name_to_chunk: Mapping[str, str],
    qubit_labels: list,
    measurement_outcomes: Any,
    executed_instructions: Any,
) -> Frame:
    """Decode one shot at the chunk sequence the shot executed."""
    circ_str, dem_str = _compile_stimflow_sequence(
        _stimflow_seq(name_to_chunk, executed_instructions), chunks_json
    )
    return _stim_decoder_apply_fn(
        circ_str, qubit_labels, dem_str, measurement_outcomes
    )


def _stimflow_decoder_batch(
    measurements: NDArray,
    record_labels: Sequence,
    chunks_json: str,
    name_to_chunk: Mapping[str, str],
    qubit_labels: Sequence,
    executed_instructions: Any,
) -> dict | None:
    """Decode many shots as `_stimflow_decoder_apply_fn` does."""
    circ_str, dem_str = _compile_stimflow_sequence(
        _stimflow_seq(name_to_chunk, executed_instructions), chunks_json
    )
    return _stim_decoder_batch(
        measurements, record_labels, circ_str, qubit_labels, dem_str
    )


def _stimflow_compiled_text(
    chunks_json: str,
    name_to_chunk: Mapping[str, str],
    executed_instructions: Any,
) -> str:
    """The circuit text of the chunk sequence the program executed."""
    return _compile_stimflow_sequence(
        _stimflow_seq(name_to_chunk, executed_instructions), chunks_json
    )[0]


def _stimflow_reflow_apply_fn() -> Frame:
    """A `ChunkReflow` runs no gates: it only relabels stabilizers."""
    return Frame({})


def build_stimflow_code(
    chunks: Mapping[str, stimflow.Chunk | stimflow.ChunkReflow],
    *,
    noise_model: StimflowNoise | Mapping[str, StimflowNoise] | None = None,
    dem_noise_model: StimflowNoise | Mapping[str, StimflowNoise] | None = None,
    name: str = "Stimflow code",
) -> QECCode:
    """Turn named stimflow chunks into a [](api:QECCode).

    Each `stimflow.Chunk` becomes one LoQS instruction (named
    `"{name} {key}"`) that runs the chunk's circuit, and each
    `stimflow.ChunkReflow` becomes a zero-gate instruction, so the program
    stack picks any chunk order and repeat count, with no single-`REPEAT`
    layout as in [](api:build_stim_memory_code). `Decoder` compiles the
    chunks the program executed into one circuit with stimflow's
    `ChunkCompiler` and decodes the whole run with PyMatching, adding the
    frame keys of [](api:build_stim_decoder_instruction). It works per shot
    (dense states and a stack that changes with the shot's outcomes
    included) and batched on [](api:StimEngine), where the engine's
    `detectors`, `observables` and `kept` are filled too and `MPP` rounds
    are decoded batched. Per-shot and dense states refuse `MPP` (see
    [](api:STIMQuantumState)); decompose the noiseless chunk circuits first.

    All chunk circuits are reindexed onto one shared register, ordered by
    coordinate, whose labels are `0..n-1`; the template data qubits are
    those in the chunks' flow starts and ends. The code's data is plain
    text and lists, so a program using it survives saving and loading as
    JSON or HDF5.

    A chunk's `wants_to_merge_with_next` and `wants_to_merge_with_prev` are
    ignored: ticks are not merged across separate LoQS instructions, which
    matters for tick-dependent noise such as `idle_depolarization`. Like
    [](api:build_stim_memory_code), the decoder reads every outcome in the
    history, so the program must run one experiment on this code's qubits.

    Parameters
    ----------
    chunks:
        Chunks by name: `stimflow.Chunk` or `stimflow.ChunkReflow`. A
        `ChunkLoop` is not accepted: pass its chunks individually and repeat
        them in the program stack.

    noise_model:
        Noise applied to each chunk's circuit when the code is built, so
        the chunk instructions run it (the engine and the DEM both see it
        and the LoQS model must not add more). A `stimflow.NoiseModel`, a
        [](api:DictNoiseModel) (applied as the program would with that
        model), or a callable from `stim.Circuit` to `stim.Circuit`. A
        `Mapping` from chunk name to such a model sets it per chunk
        (`ChunkReflow` entries have none); chunks missing from it stay
        noiseless. Aliasing one `Chunk` under a second key targets a single
        stack instance with its own noise and matching DEM priors.

    dem_noise_model:
        The same kinds, applied only to the copy the decoder takes its DEM
        from. Defaults to `noise_model`. Use it when the chunk circuits run
        noiseless (their noise comes from a LoQS model on the program) so
        the decoder still gets priors.

    name:
        The code's name; each instruction is named after it.

    Returns
    -------
    QECCode
        The code, with one instruction per entry of `chunks` (under its
        key) and `Decoder`.

    Raises
    ------
    ImportError
        If `stimflow` or `pymatching` is not installed
        (`pip install loqs[stimflow]`, `loqs[pymatching]`).

    ValueError
        If `chunks` is empty, has a key `"Decoder"` or has no `Chunk`, or
        a `Mapping` noise model has a key not in `chunks`. At decode time,
        if the executed chunks don't compile (mismatched flows), or give
        a DEM with no error mechanisms or a Pauli-target
        `OBSERVABLE_INCLUDE`.

    TypeError
        If a value of `chunks` isn't a `Chunk` or `ChunkReflow`, or a noise
        model isn't of a supported type.
    """
    try:
        import stimflow as sf
    except ImportError as e:
        raise ImportError(
            "stimflow is not installed, cannot build a stimflow code. "
            "Please install stimflow: pip install loqs[stimflow]"
        ) from e
    try:
        import pymatching  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "PyMatching is not installed, cannot use pymatching decoder. "
            "Please install pymatching: pip install loqs[pymatching]"
        ) from e

    if not chunks:
        raise ValueError("`chunks` is empty")
    if "Decoder" in chunks:
        raise ValueError("A chunk can't be named 'Decoder': it is reserved")
    for cname, obj in chunks.items():
        if isinstance(obj, sf.ChunkLoop):
            raise TypeError(
                f"Chunk {cname!r} is a ChunkLoop: pass the loop's chunks "
                "individually and repeat them in the program's stack"
            )
        if not isinstance(obj, (sf.Chunk, sf.ChunkReflow)):
            raise TypeError(
                f"Chunk {cname!r} must be a stimflow Chunk or ChunkReflow, "
                f"got {type(obj).__name__}"
            )
    if not any(isinstance(c, sf.Chunk) for c in chunks.values()):
        raise ValueError("`chunks` has only ChunkReflows and no Chunk")
    for arg, model in (
        ("noise_model", noise_model),
        ("dem_noise_model", dem_noise_model),
    ):
        if isinstance(model, Mapping) and (
            unknown := set(model) - set(chunks)
        ):
            raise ValueError(
                f"`{arg}` has keys {sorted(unknown)} that are not in `chunks`"
            )

    all_coords = sf.sorted_complex(
        {q for c in chunks.values() if isinstance(c, sf.Chunk) for q in c.q2i}
    )
    global_q2i = {q: i for i, q in enumerate(all_coords)}
    labels = list(range(len(all_coords)))
    data_coords = {
        q
        for c in chunks.values()
        if isinstance(c, sf.Chunk)
        for f in c.flows
        for pm in (f.start, f.end)
        for q in pm.keys()
    }
    data_labels = [
        global_q2i[q]
        for q in sf.sorted_complex(data_coords)
        if q in global_q2i
    ]

    instructions: dict = {}
    specs: dict = {}
    name_to_chunk: dict = {}
    for cname, obj in chunks.items():
        inst_name = f"{name} {cname}"
        name_to_chunk[inst_name] = cname
        if isinstance(obj, sf.ChunkReflow):
            instructions[cname] = Instruction(
                _stimflow_reflow_apply_fn,
                name=inst_name,
                type="STIM stimflow reflow",
            )
            specs[cname] = {
                "kind": "reflow",
                "out2in": [
                    [_encode_pm(o), [_encode_pm(x) for x in ins]]
                    for o, ins in obj.out2in.items()
                ],
                "discard_in": [_encode_pm(x) for x in obj.discard_in],
            }
            continue

        base = stim.Circuit()
        for q, i in global_q2i.items():
            base.append("QUBIT_COORDS", [i], [q.real, q.imag])
        sf.append_reindexed_content_to_circuit(
            content=obj.circuit,
            out_circuit=base,
            qubit_i2i={i: global_q2i[q] for q, i in obj.q2i.items()},
            obs_i2i={i: i for i in obj.o2i.values()},
            rewrite_detector_time_coordinates=False,
        )
        exec_nm = (
            noise_model.get(cname)
            if isinstance(noise_model, Mapping)
            else noise_model
        )
        dem_nm = (
            dem_noise_model.get(cname)
            if isinstance(dem_noise_model, Mapping)
            else dem_noise_model
        )
        exec_circ = _apply_stimflow_noise(base, exec_nm, labels)
        dem_circ = (
            exec_circ
            if dem_nm is None
            else _apply_stimflow_noise(base, dem_nm, labels)
        )
        instructions[cname] = build_physical_circuit_instruction(
            STIMPhysicalCircuit(
                exec_circ, qubit_labels=labels, suppress_tick_warning=True
            ),
            name=inst_name,
        )
        specs[cname] = {
            "kind": "chunk",
            "circuit_str": str(exec_circ),
            "dem_circuit_str": str(dem_circ),
            "flows": [_encode_flow(f) for f in obj.flows],
            "discarded_inputs": [_encode_pm(x) for x in obj.discarded_inputs],
            "discarded_outputs": [
                _encode_pm(x) for x in obj.discarded_outputs
            ],
            "o2i": [[k, v] for k, v in obj.o2i.items()],
        }

    chunks_json = json.dumps(
        {"chunks": specs, "coords": [[q.real, q.imag] for q in all_coords]},
        sort_keys=True,
    )
    instructions["Decoder"] = Instruction(
        _stimflow_decoder_apply_fn,
        data={
            "chunks_json": chunks_json,
            "name_to_chunk": name_to_chunk,
            "qubit_labels": labels,
        },
        map_qubits_fn=_memory_map_qubits_fn,
        param_priorities={
            "measurement_outcomes": ["history[all]"],
            "executed_instructions": ["history[all]"],
        },
        param_aliases={"executed_instructions": "instruction"},
        name=f"{name} Decoder",
        type="STIM stimflow decoder",
    )
    return QECCode(instructions, labels, data_labels, name=name)
