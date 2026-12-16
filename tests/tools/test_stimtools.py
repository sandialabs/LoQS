"""Tester for loqs.tools.stimtools."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("quantumsim")

from loqs.backends import (
    NumpyStatevectorQuantumState,
    QSimQuantumState,
    STIMPhysicalCircuit,
    STIMQuantumState,
)
from loqs.backends.reps import (
    KrausGateRep,
    PTMGateRep,
    QSimSuperopGateRep,
    UnitaryGateRep,
    convert as convert_rep,
)
from loqs.backends.reps.base import RepConstructionError
from loqs.core import (
    Frame,
    Instruction,
    OutputResults,
    QECCode,
    QuantumProgram,
)
from loqs.core.instructions import InstructionLabel
from loqs.core.instructions.builders import build_physical_circuit_instruction
from loqs.engines import StimEngine
from loqs.tools.stimtools import (
    _compile_stimflow_sequence,
    _label_order,
    _stim_decoder_apply_fn,
    _stim_decoder_batch,
    build_stim_decoder_instruction,
    build_stim_memory_code,
    build_stim_model,
    build_stimflow_code,
    stim_record_from_outcomes,
)

STATES = {
    "stim": STIMQuantumState,
    "statevector": NumpyStatevectorQuantumState,
    "qsim": QSimQuantumState,
}

GATEREPS = {
    "stim": {},
    "statevector": {"gaterep": KrausGateRep},
    "qsim": {"gaterep": QSimSuperopGateRep},
}

# Deterministic on a noiseless run; the X on qubit 5 is injected at layer 2.
# Qubit 6 reaches +Y through a gate, so the Y basis's sign is checked too,
# and the CX checks the two-qubit gates' qubit order.
ALL_KINDS = """R 0 5 6
RX 1
RY 2
R 3 4
TICK
X 3
H 4
SQRT_X_DAG 6
TICK
CX 3 0
TICK
M 0 5
MX 1
MY 2 6
MR 3
MRX 4
DETECTOR rec[-7]
DETECTOR rec[-6]
OBSERVABLE_INCLUDE(0) rec[-6]
"""


def run(circuit, model, state_type, shots, injections=None):
    physical = STIMPhysicalCircuit(circuit, suppress_tick_warning=True)
    inst = build_physical_circuit_instruction(physical, name="circuit")
    label = InstructionLabel(inst, error_injections=injections)
    program = QuantumProgram(
        [
            {
                "instruction": "Init State",
                "state": len(physical.qubit_labels),
                "qubit_labels": physical.qubit_labels,
            },
            label,
        ],
        default_noise_model=model,
        state_type=state_type,
    )
    return physical, program.run(num_shots=shots, verbose=False)


class TestBuildStimModel:

    @pytest.mark.parametrize(
        "task",
        [
            "repetition_code:memory",
            "surface_code:rotated_memory_x",
            "color_code:memory_xyz",
        ],
    )
    def test_noise_matches_generated(self, task):
        noise = dict(
            after_clifford_depolarization=0.01,
            after_reset_flip_probability=0.02,
            before_measure_flip_probability=0.03,
        )
        ideal = stim.Circuit.generated(task, distance=3, rounds=2)
        noisy = stim.Circuit.generated(task, distance=3, rounds=2, **noise)
        model = build_stim_model(ideal, **noise)
        _, results = run(ideal, model, STIMQuantumState, 1)
        applied = results.collect_shot_data(
            "applied_stim_circuit_str", "all", strip_none_entries=True
        )[0][0]
        dem = stim.Circuit(applied).detector_error_model()
        assert dem.approx_equals(noisy.detector_error_model(), atol=1e-12)

    @pytest.mark.parametrize("state", STATES)
    def test_record_of_every_instrument(self, state):
        circuit = stim.Circuit(ALL_KINDS)
        model = build_stim_model(
            circuit,
            **GATEREPS[state],
        )
        physical, results = run(
            circuit, model, STATES[state], 3, injections=[(2, "X", 5)]
        )
        record = stim_record_from_outcomes(circuit, results)
        expected = circuit.reference_sample().copy()
        expected[1] ^= True
        assert np.array_equal(record.measurements, [expected] * 3)
        det, obs = circuit.compile_m2d_converter().convert(
            measurements=record.measurements, separate_observables=True
        )
        assert np.array_equal(record.detectors, det)
        assert np.array_equal(record.observables, obs)
        assert record.detectors.any() and record.observables.any()

    def test_dense_kraus_weights(self):
        circuit = stim.Circuit("H 0\nCX 0 1\n")
        p = 0.1
        model = build_stim_model(
            circuit,
            gaterep=KrausGateRep,
            after_clifford_depolarization=p,
        )
        for name, n in (("H", 1), ("CX", 2)):
            rep = model.gate_dict[name]
            ptm = convert_rep(rep, PTMGateRep).ptm
            unitary = stim.Tableau.from_named_gate(name).to_unitary_matrix(
                endian="big"
            )
            ideal = convert_rep(
                UnitaryGateRep(unitary, rep.qubit_labels), PTMGateRep
            )
            depol = np.diag([1.0] + [1 - p * 4**n / (4**n - 1)] * (4**n - 1))
            assert np.allclose(ptm, depol @ ideal.ptm)

    @pytest.mark.parametrize(
        "noise",
        ["after_reset_flip_probability", "before_measure_flip_probability"],
    )
    def test_dense_flips_match_across_states(self, noise):
        circuit = stim.Circuit(ALL_KINDS)
        records = {}
        for state in STATES:
            model = build_stim_model(circuit, **{noise: 1}, **GATEREPS[state])
            _, results = run(circuit, model, STATES[state], 1)
            records[state] = stim_record_from_outcomes(circuit, results)
        noiseless = circuit.reference_sample()
        for record in records.values():
            assert np.array_equal(
                record.measurements, records["stim"].measurements
            )
            assert not np.array_equal(record.measurements[0], noiseless)

    def test_noisy_unitary_rep_refused(self):
        with pytest.raises(RepConstructionError):
            build_stim_model(
                stim.Circuit("H 0\n"),
                gaterep=UnitaryGateRep,
                after_clifford_depolarization=0.1,
            )

    def test_qeccode_input(self):
        task = "repetition_code:memory"
        circuit = stim.Circuit.generated(task, distance=3, rounds=4)
        noisy = stim.Circuit.generated(task, distance=3, rounds=4, **NOISE)
        code = build_stim_memory_code(circuit, dem_circuit=noisy)
        got = build_stim_model(code)
        want = build_stim_model(circuit)
        assert sorted(map(str, got.gate_keys)) == sorted(
            map(str, want.gate_keys)
        )
        assert sorted(map(str, got.instrument_keys)) == sorted(
            map(str, want.instrument_keys)
        )

        bare = QECCode({}, [0], [0], name="bare")
        with pytest.raises(ValueError):
            build_stim_model(bare)

    def test_bad_inputs_refused(self):
        with pytest.raises(ValueError):
            build_stim_model(
                stim.Circuit("H 0\n"), after_clifford_depolarization=2
            )
        with pytest.raises(NotImplementedError, match="MXX"):
            build_stim_model(stim.Circuit("MXX 0 1\n"))
        with pytest.raises(NotImplementedError, match="MPP"):
            build_stim_model(
                stim.Circuit("MPP Z0*Z1\n"),
                before_measure_flip_probability=0.1,
            )


class TestRecordFromOutcomes:

    def test_mismatched_outcomes_refused(self):
        circuit = stim.Circuit("M 0 1\nDETECTOR rec[-1]\n")
        with pytest.raises(ValueError):
            stim_record_from_outcomes(circuit, [{0: [0], 1: [0, 1]}])
        with pytest.raises(ValueError):
            stim_record_from_outcomes(circuit, [{0: [0], 1: [0], 2: [1]}])
        with pytest.raises(TypeError):
            stim_record_from_outcomes(
                circuit, OutputResults({"measurement_outcomes": np.zeros(2)})
            )

    @pytest.mark.parametrize("text", ["MPAD 0\nM 0\n", "MPP Z0\nM 0\n"])
    def test_unattributable_record_bits_refused(self, text):
        circuit = stim.Circuit(text)
        with pytest.raises(NotImplementedError):
            stim_record_from_outcomes(circuit, [{0: [0]}])

    def test_frames_are_joined_in_order(self):
        circuit = stim.Circuit("M 0 1\nM 0\n")
        record = stim_record_from_outcomes(
            circuit, [[{0: [1], 1: [0]}, None, {0: [0]}]]
        )
        assert record.measurements.tolist() == [[True, False, False]]


class TestDecoderInstruction:

    @pytest.mark.parametrize(
        "format, injections, want",
        [
            (None, [(1, "X", 4)], ([1], [1], False)),
            ("json", [(1, "X", 4)], ([1], [1], False)),
            ("hdf5", [(1, "X", 4)], ([1], [1], False)),
            (None, [(1, "X", 0), (1, "X", 2)], ([0], [1], True)),
        ],
        ids=["corrected", "json", "hdf5", "logical-error"],
    )
    def test_decodes_injected_error(
        self, format, injections, want, make_temp_path
    ):
        noise = dict(
            after_clifford_depolarization=0.01,
            after_reset_flip_probability=0.01,
            before_measure_flip_probability=0.01,
        )
        task = "repetition_code:memory"
        ideal = stim.Circuit.generated(task, distance=3, rounds=2)
        noisy = stim.Circuit.generated(task, distance=3, rounds=2, **noise)
        physical = STIMPhysicalCircuit(ideal, suppress_tick_warning=True)
        program = QuantumProgram(
            [
                {
                    "instruction": "Init State",
                    "state": len(physical.qubit_labels),
                    "qubit_labels": physical.qubit_labels,
                },
                InstructionLabel(
                    build_physical_circuit_instruction(physical, name="c"),
                    error_injections=injections,
                ),
                build_stim_decoder_instruction(
                    ideal,
                    dem=noisy.detector_error_model(decompose_errors=True),
                ),
            ],
            default_noise_model=build_stim_model(ideal),
            state_type=STIMQuantumState,
        )
        if format is not None:
            with make_temp_path(suffix=f".{format}") as path:
                program.write(path)
                program = QuantumProgram.read(path)
        results = program.run(num_shots=3, verbose=False)
        keys = ("observables", "predicted_observables", "logical_error")
        for key, value in zip(keys, want):
            got = results.collect_shot_data(
                key, "all", strip_none_entries=True
            )
            assert all(g[-1] == value for g in got)
        dets = results.collect_shot_data(
            "detectors", "all", strip_none_entries=True
        )
        assert all(any(d[-1]) for d in dets)

    @pytest.mark.parametrize("kind", ["surface", "mpp"])
    def test_batch_matches_per_shot(self, kind):
        if kind == "surface":
            noise = dict(
                after_clifford_depolarization=0.005,
                after_reset_flip_probability=0.005,
                before_measure_flip_probability=0.005,
            )
            task = "surface_code:rotated_memory_z"
            ideal = stim.Circuit.generated(task, distance=3, rounds=3)
            noisy = stim.Circuit.generated(task, distance=3, rounds=3, **noise)
        else:
            noisy = stim.Circuit(_mpp_memory(2))
            ideal = noisy.without_noise()
        inst = build_stim_decoder_instruction(
            ideal, dem=noisy.detector_error_model(decompose_errors=True)
        )
        data = inst.data
        order = _label_order(
            data["circuit_str"], tuple(data["qubit_labels"]), unlabeled=True
        )
        shots = noisy.compile_sampler(seed=5).sample(200)

        batch = _stim_decoder_batch(shots, order, **data)
        assert batch is not None
        for i, row in enumerate(shots):
            outcomes: dict = {}
            for label, bit in zip(order, row):
                outcomes.setdefault(label, []).append(int(bit))
            frame = _stim_decoder_apply_fn(
                measurement_outcomes=outcomes, **data
            )
            assert set(frame) == set(batch)
            for key in frame:
                assert np.array_equal(frame[key], batch[key][i])

        assert _stim_decoder_batch(shots, order[::-1], **data) is None

    def test_pauli_target_observable_refused(self):
        text = (
            "R 0\nX_ERROR(0.3) 0\nOBSERVABLE_INCLUDE(0) Z0\nM 0\n"
            "DETECTOR rec[-1]\n"
        )
        circuit = stim.Circuit(text)
        looped = stim.Circuit(f"R 0\nREPEAT 2 {{\n{text}}}\n")
        for c in (circuit, looped):
            with pytest.raises(NotImplementedError):
                build_stim_decoder_instruction(c, dem=c.detector_error_model())

        program = QuantumProgram(
            [
                {
                    "instruction": "Init State",
                    "state": 1,
                    "qubit_labels": [0],
                },
                InstructionLabel(
                    build_physical_circuit_instruction(
                        STIMPhysicalCircuit(
                            circuit, suppress_tick_warning=True
                        )
                    )
                ),
            ],
            default_noise_model=build_stim_model(circuit),
            state_type=STIMQuantumState,
        )
        with pytest.raises(NotImplementedError):
            StimEngine().run(program, 5)

    def test_noiseless_circuit_without_dem_refused(self):
        ideal = stim.Circuit.generated(
            "repetition_code:memory", distance=3, rounds=2
        )
        with pytest.raises(ValueError):
            build_stim_decoder_instruction(ideal)


NOISE = dict(
    after_clifford_depolarization=0.01,
    after_reset_flip_probability=0.01,
    before_measure_flip_probability=0.01,
)


def _mpp_memory(repeats, p=0.01):
    """A distance-3 repetition memory whose rounds are `MPP` parities."""
    round_ = f"""X_ERROR({p}) 0 1 2
MPP({p}) Z0*Z1 Z1*Z2
"""
    return (
        f"R 0 1 2\n{round_}DETECTOR rec[-2]\nDETECTOR rec[-1]\n"
        f"REPEAT {repeats} {{\n{round_}"
        "DETECTOR rec[-2] rec[-4]\nDETECTOR rec[-1] rec[-3]\n}\n"
        f"{round_}DETECTOR rec[-2] rec[-4]\nDETECTOR rec[-1] rec[-3]\n"
        f"X_ERROR({p}) 0 1 2\nM({p}) 0 1 2\n"
        "DETECTOR rec[-3] rec[-2] rec[-5]\nDETECTOR rec[-2] rec[-1] rec[-4]\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]\n"
    )


def _memory_program(
    code,
    model,
    rounds,
    injections=None,
    state_type=STIMQuantumState,
    **kwargs,
):
    qubits = [f"Q{q}" for q in code.template_qubits]
    first = ("Syndrome Extraction", "L0")
    if injections:
        first = InstructionLabel(
            "Syndrome Extraction",
            patch_label="L0",
            error_injections=injections,
        )
    stack = [
        {
            "instruction": "Init State",
            "state": len(qubits),
            "qubit_labels": qubits,
        },
        {
            "instruction": "Init Patch M",
            "new_patch_label": "L0",
            "qubits": qubits,
        },
        ("Prep", "L0"),
        first,
        *[("Syndrome Extraction", "L0")] * (rounds - 1),
        ("Final Measure", "L0"),
        ("Decoder", "L0"),
    ]
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=state_type,
        patch_types={"M": code},
        **kwargs,
    )


# Task, injected Pauli and compact qubit
MEMORY_TASKS = [
    ("repetition_code:memory", "X", 4),
    ("surface_code:rotated_memory_x", "Z", 0),
    ("surface_code:rotated_memory_z", "X", 0),
    ("surface_code:unrotated_memory_x", "Z", 0),
    ("surface_code:unrotated_memory_z", "X", 0),
    ("color_code:memory_xyz", "X", 0),
]


class TestMemoryCode:

    @pytest.mark.parametrize(
        "task, pauli, qubit, format, key",
        [(t, p, q, None, "stim") for t, p, q in MEMORY_TASKS]
        + [
            ("repetition_code:memory", "X", 4, "json", "stim"),
            ("repetition_code:memory", "X", 4, "hdf5", "stim"),
            ("repetition_code:memory", "X", 4, None, "statevector"),
        ],
        ids=[t for t, _, _ in MEMORY_TASKS]
        + ["rep-json", "rep-hdf5", "rep-dense"],
    )
    def test_decodes_injected_error(
        self, task, pauli, qubit, format, key, make_temp_path
    ):
        ideal = stim.Circuit.generated(task, distance=3, rounds=4)
        noisy = stim.Circuit.generated(task, distance=3, rounds=4, **NOISE)
        code = build_stim_memory_code(ideal, dem_circuit=noisy)
        readout = [op for op in ideal.flattened() if op.name in ("M", "MX")]
        assert code.template_data_qubits == [
            t.value for t in readout[-1].targets_copy()
        ]
        n = [op for op in ideal if isinstance(op, stim.CircuitRepeatBlock)][
            -1
        ].repeat_count
        program = _memory_program(
            code,
            build_stim_model(ideal, **GATEREPS[key]),
            n + 3,
            injections=[(0, pauli, qubit)],
            state_type=STATES[key],
        )
        if format is not None:
            with make_temp_path(suffix=f".{format}") as path:
                program.write(path)
                program = QuantumProgram.read(path)
        results = program.run(num_shots=2, verbose=False)

        # STIM's own answer for the same single error
        compact = STIMPhysicalCircuit(ideal).circuit
        idx = [
            i
            for i, op in enumerate(compact)
            if isinstance(op, stim.CircuitRepeatBlock)
        ][-1]
        body = compact[idx].body_copy()  # type: ignore[union-attr]
        expected = (
            compact[:idx]
            + stim.Circuit(f"{pauli}_ERROR(1) {qubit}")
            + body * (n + 3)
            + compact[idx + 1 :]
        )
        det, obs = expected.compile_detector_sampler().sample(
            1, separate_observables=True
        )
        assert obs.any()

        def collect(key):
            return results.collect_shot_data(
                key, "all", strip_none_entries=True
            )

        for got in collect("detectors"):
            assert got[-1] == det[0].astype(int).tolist()
        for got in collect("observables"):
            assert got[-1] == obs[0].astype(int).tolist()
        assert not any(g[-1] for g in collect("logical_error"))

    @pytest.mark.parametrize(
        "make",
        [
            lambda: (
                stim.Circuit.generated(
                    "repetition_code:memory", distance=3, rounds=2
                ),
                None,
            ),
            lambda: (
                stim.Circuit.generated(
                    "repetition_code:memory", distance=3, rounds=4
                ),
                None,
            ),
            lambda: (
                stim.Circuit.generated(
                    "surface_code:rotated_memory_x", distance=3, rounds=3
                ),
                stim.Circuit.generated(
                    "surface_code:rotated_memory_z",
                    distance=3,
                    rounds=3,
                    **NOISE,
                ),
            ),
        ],
        ids=["no-repeat", "noiseless-dem", "mismatched-dem"],
    )
    def test_refusals(self, make):
        circuit, dem_circuit = make()
        with pytest.raises(ValueError):
            build_stim_memory_code(circuit, dem_circuit=dem_circuit)

    def test_matches_stim_sampler(self):
        task = "surface_code:rotated_memory_x"
        ideal = stim.Circuit.generated(task, distance=3, rounds=3)
        noisy = stim.Circuit.generated(task, distance=3, rounds=3, **NOISE)
        code = build_stim_memory_code(ideal, dem_circuit=noisy)
        program = _memory_program(
            code,
            build_stim_model(ideal, **NOISE),
            4,
            default_base_seed=11,
        )
        results = program.run(num_shots=500, verbose=False)
        dets = np.array(
            [
                g[-1]
                for g in results.collect_shot_data(
                    "detectors", "all", strip_none_entries=True
                )
            ]
        )
        errs = np.array(
            [
                g[-1]
                for g in results.collect_shot_data(
                    "logical_error", "all", strip_none_entries=True
                )
            ],
            dtype=float,
        )

        import pymatching

        ref = stim.Circuit.generated(task, distance=3, rounds=5, **NOISE)
        det, obs = ref.compile_detector_sampler(seed=7).sample(
            100_000, separate_observables=True
        )
        pred = pymatching.Matching.from_detector_error_model(
            ref.detector_error_model(decompose_errors=True)
        ).decode_batch(det)
        ref_errs = np.any(pred != obs, axis=1).astype(float)
        assert dets.shape[1] == det.shape[1]

        for mine, theirs in [
            (dets.mean(axis=1), det.mean(axis=1)),
            (errs, ref_errs),
        ]:
            sigma = np.sqrt(
                mine.var() / len(mine) + theirs.var() / len(theirs)
            )
            assert abs(mine.mean() - theirs.mean()) < 3 * sigma

    @pytest.mark.parametrize("kind", ["surface", "mpp"])
    def test_stim_engine_batched(self, kind):
        if kind == "surface":
            task = "surface_code:rotated_memory_x"
            ideal = stim.Circuit.generated(task, distance=3, rounds=3)
            noisy = stim.Circuit.generated(task, distance=3, rounds=3, **NOISE)
            ref = stim.Circuit.generated(task, distance=3, rounds=5, **NOISE)
            model = build_stim_model(ideal, **NOISE)
        else:
            # Noise is embedded; MPP bits have no qubit label
            ideal = noisy = stim.Circuit(_mpp_memory(1))
            ref = stim.Circuit(_mpp_memory(4))
            model = build_stim_model(noisy.without_noise())
        code = build_stim_memory_code(ideal, dem_circuit=noisy)
        program = _memory_program(code, model, 4, default_base_seed=13)
        plan = StimEngine()._plan(program)
        assert plan.steps[-1].batch is not None

        results = StimEngine().run(program, 2_000, outputs=["logical_error"])
        assert results["detectors"].shape[1] == ref.num_detectors

        import pymatching

        pred = pymatching.Matching.from_detector_error_model(
            ref.detector_error_model(decompose_errors=True)
        ).decode_batch(results["detectors"])
        want = np.any(pred != results["observables"], axis=1)
        assert np.array_equal(results["logical_error"], want)


def _stability_chunks(sf, w, h, use_mpp=False):
    """Init, First Round, Round and Measure of a Z-stability patch."""
    tiles = []
    for x in range(-1, w):
        for y in range(-1, h):
            m = x + 1j * y
            qs = [
                m + d
                for d in (0, 1, 1j, 1 + 1j)
                if 0 <= (m + d).real < w and 0 <= (m + d).imag < h
            ]
            basis = "XZ"[(x + y) % 2]
            if len(qs) == 4 or (len(qs) == 2 and basis == "Z"):
                tiles.append(
                    sf.Tile(
                        data_qubits=qs,
                        bases=basis,
                        measure_qubit=m + 0.5 + 0.5j,
                    )
                )
    patch = sf.Patch(tiles)
    xs = [t for t in patch.tiles if t.basis == "X"]
    zs = [t for t in patch.tiles if t.basis == "Z"]

    def key(t):
        return t.to_pauli_map() if use_mpp else t.measure_qubit

    def body(b):
        if use_mpp:
            for t in patch.tiles:
                b.append("MPP", [t.to_pauli_map()])
            return
        mx, mz = [t.measure_qubit for t in xs], [t.measure_qubit for t in zs]
        b.append("RX", mx)
        b.append("RZ", mz)
        b.append("TICK")
        dx = [-0.5 - 0.5j, 0.5 - 0.5j, -0.5 + 0.5j, 0.5 + 0.5j]
        dz = [dx[0], dx[2], dx[1], dx[3]]
        for k in range(4):
            b.append(
                "CX",
                [(m, m + dx[k]) for m in mx] + [(m + dz[k], m) for m in mz],
                unknown_qubit_append_mode="skip",
            )
            b.append("TICK")
        b.append("MX", mx)
        b.append("MZ", mz)

    allowed = patch.data_set if use_mpp else patch.used_set
    b = sf.ChunkBuilder(allowed_qubits=patch.data_set)
    b.append("RX", patch.data_set)
    for t in xs:
        b.add_flow(end=t)
    init = b.finish_chunk()

    b = sf.ChunkBuilder(allowed_qubits=allowed)
    body(b)
    for t in xs:
        b.add_flow(start=t, measurements=[key(t)])
        b.add_flow(end=t, measurements=[key(t)])
    for t in zs:
        b.add_flow(end=t, measurements=[key(t)])
    b.add_flow(
        start=sf.PauliMap(obs_name="stability"),
        measurements=[key(t) for t in zs],
    )
    first = b.finish_chunk()

    b = sf.ChunkBuilder(allowed_qubits=allowed)
    body(b)
    for t in patch.tiles:
        b.add_flow(start=t, measurements=[key(t)])
        b.add_flow(end=t, measurements=[key(t)])
    rnd = b.finish_chunk()

    b = sf.ChunkBuilder(allowed_qubits=patch.data_set)
    b.append("MX", patch.data_set)
    for t in xs:
        b.add_flow(start=t, measurements=t.data_set)
    for t in zs:
        b.add_discarded_flow_input(t)
    meas = b.finish_chunk()
    return {"Init": init, "First Round": first, "Round": rnd, "Measure": meas}


def _surface_code(sf, d, obs_names=("X", "Z")):
    tiles = []
    for x in range(-1, d):
        for y in range(-1, d):
            m = x + 1j * y
            qs = [
                m + dd
                for dd in (0, 1, 1j, 1 + 1j)
                if 0 <= (m + dd).real < d and 0 <= (m + dd).imag < d
            ]
            basis = "XZ"[(x + y) % 2]
            if (basis == "X" and x in (-1, d - 1)) or (
                basis == "Z" and y in (-1, d - 1)
            ):
                continue
            tiles.append(
                sf.Tile(
                    data_qubits=qs, bases=basis, measure_qubit=m + 0.5 + 0.5j
                )
            )
    patch = sf.Patch(tiles)
    obs_x = sf.PauliMap.from_xs(
        [q for q in patch.data_set if q.real == 0]
    ).with_obs_name(obs_names[0])
    obs_z = sf.PauliMap.from_zs(
        [q for q in patch.data_set if q.imag == 0]
    ).with_obs_name(obs_names[1])
    return sf.StabilizerCode(patch, logicals=[(obs_x, obs_z)])


def _surface_round(sf, code, swap=False):
    b = sf.ChunkBuilder(allowed_qubits=code.used_set)
    mx = [t.measure_qubit for t in code.tiles if t.basis == "X"]
    mz = [t.measure_qubit for t in code.tiles if t.basis == "Z"]
    b.append("RX", mx)
    b.append("RZ", mz)
    b.append("TICK")
    dx = [-0.5 - 0.5j, 0.5 - 0.5j, -0.5 + 0.5j, 0.5 + 0.5j]
    dz = [dx[0], dx[2], dx[1], dx[3]]
    if swap:
        dx, dz = dz, dx
    for k in range(4):
        b.append(
            "CX",
            [(m, m + dx[k]) for m in mx] + [(m + dz[k], m) for m in mz],
            unknown_qubit_append_mode="skip",
        )
        b.append("TICK")
    b.append("MX", mx)
    b.append("MZ", mz)
    for t in code.tiles:
        b.add_flow(start=t, measurements=[t.measure_qubit])
        b.add_flow(end=t, measurements=[t.measure_qubit])
    for obs in code.flat_logicals:
        b.add_flow(start=obs, end=obs)
    return b.finish_chunk()


def _hadamard_chunks(sf):
    """A d=3 surface code, a transversal H and its XZ-flipped partner."""
    code_a = _surface_code(sf, 3)
    code_b = code_a.with_xz_flipped()
    b = sf.ChunkBuilder(allowed_qubits=code_a.data_set)
    b.append("H", code_a.data_set)
    for t in code_a.tiles:
        b.add_flow(start=t, end=t.to_pauli_map().with_xz_flipped())
    for obs in code_a.flat_logicals:
        b.add_flow(start=obs, end=obs.with_xz_flipped())
    return {
        "Init X": code_a.transversal_init_chunk(basis="X"),
        "Round": _surface_round(sf, code_a),
        "H": b.finish_chunk(),
        "Round XZ": _surface_round(sf, code_b, swap=True),
        "Measure Z": code_b.transversal_measure_chunk(basis="Z"),
    }


HADAMARD_SEQ = [
    "Init X",
    "Round",
    "Round",
    "H",
    "Round XZ",
    "Round XZ",
    "Measure Z",
]


def _shift_chunks(sf, obs_names=("X", "Z")):
    """A d=3 patch reflected across the code: seven chunks, one reflow."""
    code_1 = _surface_code(sf, 3, obs_names)
    code_2 = code_1.with_transformed_coords(
        lambda e: -e.real + e.imag * 1j + 3
    )
    shrink, reflow, grow = sf.transversal_code_transition_chunks(
        prev_code=code_1,
        next_code=code_2,
        measured=sf.PauliMap.from_zs(code_1.data_set - code_2.data_set),
        reset=sf.PauliMap.from_zs(code_2.data_set - code_1.data_set),
    )
    return {
        "Init 1": code_1.transversal_init_chunk(basis="Z"),
        "Round 1": _surface_round(sf, code_1),
        "Shrink": shrink,
        "Reflow": reflow,
        "Grow": grow,
        "Round 2": _surface_round(sf, code_2),
        "Measure 2": code_2.transversal_measure_chunk(basis="Z"),
    }


SHIFT_SEQ = [
    "Init 1",
    "Round 1",
    "Round 1",
    "Shrink",
    "Reflow",
    "Grow",
    "Round 2",
    "Round 2",
    "Measure 2",
]


def _chunk_program(code, seq, labels=None, model=None, tail=(), **kwargs):
    """Init the code's qubits, run `seq` (names or labels), decode, `tail`."""
    labels = labels or list(code.template_qubits)
    stack = [
        {
            "instruction": "Init State",
            "state": len(labels),
            "qubit_labels": labels,
        },
        {
            "instruction": "Init Patch C",
            "new_patch_label": "L0",
            "qubits": labels,
        },
        *[(c, "L0") if isinstance(c, str) else c for c in seq],
        ("Decoder", "L0"),
        *tail,
    ]
    kwargs.setdefault("state_type", STIMQuantumState)
    return QuantumProgram(
        stack,
        default_noise_model=model or build_stim_model(code),
        patch_types={"C": code},
        **kwargs,
    )


def _reference(sf, chunks, seq, noise, shots, seed=3):
    """stim + PyMatching logical errors and the circuit for `seq`."""
    import pymatching

    comp = sf.ChunkCompiler()
    for c in seq:
        comp.append(chunks[c])
    circ = noise.noisy_circuit(comp.finish_circuit())
    dets, obs = circ.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True
    )
    matching = pymatching.Matching.from_detector_error_model(
        circ.detector_error_model(decompose_errors=True)
    )
    return np.any(matching.decode_batch(dets) != obs, axis=1), circ


def _agree(got, want, sigmas=3):
    """Whether two error-rate samples agree within `sigmas` deviations."""
    p, q = np.mean(got), np.mean(want)
    se = np.sqrt(p * (1 - p) / len(got) + q * (1 - q) / len(want))
    return abs(p - q) <= sigmas * se


def _last_frames(results, key):
    return [
        s[-1]
        for s in results.collect_shot_data(key, "all", strip_none_entries=True)
    ]


_TOGGLE_CALLS: list = []


def _extra_round_every_other(stack, patch_label):
    """Push one more round on the second call: a deterministic branch.

    Shots run in order, one call each, so the second shot takes it.
    """
    _TOGGLE_CALLS.append(1)
    if len(_TOGGLE_CALLS) == 2:
        return Frame(
            {"stack": stack.insert_instructions(0, [("Round", patch_label)])}
        )
    return Frame({})


class TestStimflowCode:

    def test_stability_sweeps_and_batched(self):
        sf = pytest.importorskip("stimflow")
        import pymatching

        nm = sf.NoiseModel.uniform_depolarizing(5e-3)
        chunks = _stability_chunks(sf, 4, 2)
        code = build_stimflow_code(chunks, noise_model=nm)
        assert list(code.instructions) == [*chunks, "Decoder"]
        for r, n_det in ((1, 4), (3, 22)):
            seq = ["Init", "First Round", *["Round"] * (r - 1), "Measure"]
            program = _chunk_program(code, seq, default_base_seed=5)
            assert StimEngine()._plan(program).steps[-1].batch is not None
            res = StimEngine().run(program, 4_000, outputs=["logical_error"])
            assert res["detectors"].shape == (4_000, n_det)
            assert np.array_equal(res["kept"], ~res["detectors"].any(axis=1))
            want, circ = _reference(sf, chunks, seq, nm, 4_000)
            assert circ.num_detectors == n_det
            matching = pymatching.Matching.from_detector_error_model(
                circ.detector_error_model(decompose_errors=True)
            )
            pred = matching.decode_batch(res["detectors"])
            assert np.array_equal(
                res["logical_error"],
                np.any(pred != res["observables"], axis=1),
            )
            assert _agree(res["logical_error"], want)

        # MPP rounds decode batched, with the bits of MPP under None
        mpp = _stability_chunks(sf, 4, 2, use_mpp=True)
        mpp_nm = sf.NoiseModel(
            idle_depolarization=5e-3,
            any_measurement_rule=sf.NoiseRule(
                after={"DEPOLARIZE1": 5e-3}, flip_result=5e-3
            ),
            gate_rules={"RX": sf.NoiseRule(after={"Z_ERROR": 5e-3})},
            allow_multiple_uses_of_a_qubit_in_one_tick=True,
        )
        mpp_code = build_stimflow_code(mpp, noise_model=mpp_nm)
        seq = ["Init", "First Round", "Round", "Round", "Measure"]
        program = _chunk_program(mpp_code, seq, default_base_seed=5)
        assert StimEngine()._plan(program).steps[-1].batch is not None
        res = StimEngine().run(program, 4_000, outputs=["logical_error"])
        want, _ = _reference(sf, mpp, seq, mpp_nm, 4_000)
        assert res["detectors"].shape == (4_000, 22)
        assert _agree(res["logical_error"], want)

        # A record the decoder doesn't cover leaves the detectors empty
        extra = build_physical_circuit_instruction(
            STIMPhysicalCircuit("M 0", [0], suppress_tick_warning=True),
            name="Extra",
        )
        wider = QECCode(
            {**code.instructions, "Extra": extra},
            code.template_qubits,
            code.template_data_qubits,
        )
        program = _chunk_program(
            wider,
            ["Init", "First Round", "Measure"],
            tail=[("Extra", "L0")],
            model=build_stim_model(wider),
        )
        res = StimEngine().run(program, 10)
        assert res["detectors"].shape == (10, 0)

    def test_transversal_hadamard_and_dict_noise_model(self):
        sf = pytest.importorskip("stimflow")
        chunks = _hadamard_chunks(sf)
        circuit = sum([c.circuit for c in chunks.values()], stim.Circuit())

        def model(p):
            return build_stim_model(
                circuit,
                after_clifford_depolarization=p,
                after_reset_flip_probability=p,
                before_measure_flip_probability=p,
            )

        p, shots = 5e-3, 10_000
        loqs_model = model(p)
        code = build_stimflow_code(chunks, dem_noise_model=loqs_model)
        program = _chunk_program(
            code, HADAMARD_SEQ, model=loqs_model, default_base_seed=7
        )
        base = StimEngine().run(program, shots, outputs=["logical_error"])
        nm = sf.NoiseModel(
            any_clifford_1q_rule=sf.NoiseRule(after={"DEPOLARIZE1": p}),
            any_clifford_2q_rule=sf.NoiseRule(after={"DEPOLARIZE2": p}),
            gate_rules={
                "R": sf.NoiseRule(after={"X_ERROR": p}),
                "RX": sf.NoiseRule(after={"Z_ERROR": p}),
            },
            any_measurement_rule=sf.NoiseRule(flip_result=p),
        )
        want, _ = _reference(sf, chunks, HADAMARD_SEQ, nm, shots)
        assert _agree(base["logical_error"], want)

        # Noise on the H instruction alone
        noisy_h = model(0.05)
        seq = [
            (
                {
                    "instruction": "H",
                    "patch_label": "L0",
                    "model": noisy_h,
                }
                if c == "H"
                else c
            )
            for c in HADAMARD_SEQ
        ]
        program = _chunk_program(
            code, seq, model=loqs_model, default_base_seed=7
        )
        noisy = StimEngine().run(program, shots, outputs=["logical_error"])
        assert noisy["logical_error"].mean() > base["logical_error"].mean()
        assert not _agree(noisy["logical_error"], base["logical_error"])

        # A per-chunk DEM override on an aliased chunk changes only its DEM
        aliased = {**chunks, "H (noisy)": chunks["H"]}
        code2 = build_stimflow_code(
            aliased,
            dem_noise_model=dict.fromkeys(aliased, loqs_model)
            | {"H (noisy)": noisy_h},
        )
        text = code2.instructions["Decoder"].data["chunks_json"]
        dems = [
            _compile_stimflow_sequence(
                tuple(
                    "H (noisy)" if c == "H" and flip else c
                    for c in HADAMARD_SEQ
                ),
                text,
            )[1]
            for flip in (False, True)
        ]
        assert dems[0] != dems[1]
        seq = ["H (noisy)" if c == "H" else c for c in HADAMARD_SEQ]
        program = _chunk_program(code2, seq, model=loqs_model)
        res = StimEngine().run(program, 50, outputs=["logical_error"])
        assert res["detectors"].shape[0] == 50

        # A per-chunk Mapping skips ChunkReflow entries
        shift = _shift_chunks(sf)
        both = sf.NoiseModel.uniform_depolarizing(1e-3)
        reflow_code = build_stimflow_code(
            shift,
            noise_model=dict.fromkeys(shift, both),
            dem_noise_model=dict.fromkeys(shift, both),
        )
        assert "Reflow" in reflow_code.instructions

        # Chunks a per-chunk noise_model leaves out run noiseless
        bare = build_stimflow_code(shift, dem_noise_model=both)
        partial = build_stimflow_code(shift, noise_model={"Round 1": both})
        for key, want in (("Round 1", reflow_code), ("Init 1", bare)):
            got = partial.instructions[key].data["circuit"].circuit
            assert got == want.instructions[key].data["circuit"].circuit

    def test_chunk_reflow_and_string_labels(self):
        sf = pytest.importorskip("stimflow")
        import pymatching

        chunks = _shift_chunks(sf)
        nm = sf.NoiseModel.uniform_depolarizing(1e-3)
        code = build_stimflow_code(chunks, noise_model=nm)
        labels = [f"q{q}" for q in code.template_qubits]
        program = _chunk_program(code, SHIFT_SEQ, labels=labels)
        assert StimEngine()._plan(program).steps[-1].batch is not None
        res = StimEngine().run(program, 2_000, outputs=["logical_error"])
        want, circ = _reference(sf, chunks, SHIFT_SEQ, nm, 2_000)
        assert (
            res["detectors"].shape
            == (2_000, 31)
            == (2_000, circ.num_detectors)
        )
        # The decoder's own DEM: a separately compiled one has the same
        # weights but can break matching ties differently
        dem = _compile_stimflow_sequence(
            tuple(SHIFT_SEQ), code.instructions["Decoder"].data["chunks_json"]
        )[1]
        matching = pymatching.Matching.from_detector_error_model(
            stim.DetectorErrorModel(dem)
        )
        pred = matching.decode_batch(res["detectors"])
        assert np.array_equal(
            res["logical_error"], np.any(pred != res["observables"], axis=1)
        )
        assert _agree(res["logical_error"], want)

        # A reflow that merges two X tiles: the compile needs it to run
        chunks = _stability_chunks(sf, 4, 2)
        ends = [f.end for f in chunks["Round"].flows if f.end]
        xs = [pm for pm in ends if set(pm.values()) == {"X"}]
        zs = [pm for pm in ends if set(pm.values()) == {"Z"}]
        merged = xs[0] * xs[1]
        b = sf.ChunkBuilder(allowed_qubits=chunks["Measure"].q2i.keys())
        b.append("MX", chunks["Measure"].q2i.keys())
        for pm in (merged, xs[1]):
            b.add_flow(start=pm, measurements=list(pm.keys()))
        for z in zs:
            b.add_discarded_flow_input(z)
        chunks |= {
            "Merge": sf.ChunkReflow(
                out2in={merged: xs, xs[1]: [xs[1]], **{z: [z] for z in zs}}
            ),
            "Measure": b.finish_chunk(),
        }
        seq = ["Init", "First Round", "Round", "Merge", "Measure"]
        nm = sf.NoiseModel.uniform_depolarizing(5e-3)
        program = _chunk_program(
            build_stimflow_code(chunks, noise_model=nm),
            seq,
            default_base_seed=5,
        )
        res = StimEngine().run(program, 4_000, outputs=["logical_error"])
        want, circ = _reference(sf, chunks, seq, nm, 4_000)
        assert res["detectors"].shape == (4_000, circ.num_detectors)
        assert _agree(res["logical_error"], want)

    @pytest.mark.parametrize("format", ["json", "hdf5"])
    def test_serialization_roundtrip(self, format, make_temp_path):
        sf = pytest.importorskip("stimflow")
        chunks = _shift_chunks(sf, obs_names=(("X", 0), ("Z", 0)))
        code = build_stimflow_code(
            chunks, noise_model=sf.NoiseModel.uniform_depolarizing(1e-3)
        )
        program = _chunk_program(code, SHIFT_SEQ, default_base_seed=3)
        with make_temp_path(suffix=f".{format}") as path:
            program.write(path)
            loaded = QuantumProgram.read(path)
        results = loaded.run(num_shots=3, verbose=False)
        assert [len(d) for d in _last_frames(results, "detectors")] == [31] * 3
        assert all(
            isinstance(e, bool) for e in _last_frames(results, "logical_error")
        )

    def test_dense_and_feed_forward(self):
        sf = pytest.importorskip("stimflow")

        # Dense: noiseless chunks, Pauli priors from `dem_noise_model`
        chunks = _stability_chunks(sf, 2, 2)
        dense = build_stimflow_code(
            chunks, dem_noise_model=sf.NoiseModel.uniform_depolarizing(5e-3)
        )
        program = _chunk_program(
            dense,
            ["Init", "First Round", "Round", "Measure"],
            model=build_stim_model(dense, gaterep=KrausGateRep),
            state_type=NumpyStatevectorQuantumState,
        )
        results = program.run(num_shots=2, verbose=False)
        dets = _last_frames(results, "detectors")
        assert all(len(d) == 7 and set(d) <= {0, 1} for d in dets), dets
        assert len(_last_frames(results, "logical_error")) == 2

        # Feed-forward: one shot runs one round, the other two
        chunks = _stability_chunks(sf, 4, 2)
        base = build_stimflow_code(
            chunks, noise_model=sf.NoiseModel.uniform_depolarizing(5e-3)
        )
        extra = Instruction(
            _extra_round_every_other,
            param_priorities={
                "stack": ["program"],
                "patch_label": ["label"],
            },
            name="Maybe Round",
        )
        code = QECCode(
            {**base.instructions, "Maybe Round": extra},
            base.template_qubits,
            base.template_data_qubits,
        )
        program = _chunk_program(
            code, ["Init", "First Round", "Maybe Round", "Measure"]
        )
        _TOGGLE_CALLS.clear()
        results = program.run(num_shots=2, verbose=False)
        lengths = sorted(len(d) for d in _last_frames(results, "detectors"))
        assert lengths == [4, 13]

    def test_refusals(self):
        sf = pytest.importorskip("stimflow")
        chunks = _stability_chunks(sf, 2, 2)
        nm = sf.NoiseModel.uniform_depolarizing(5e-3)

        with pytest.raises(TypeError):
            build_stimflow_code(
                {
                    "Init": chunks["Init"],
                    "Loop": sf.ChunkLoop([chunks["Round"]], repetitions=2),
                }
            )
        for arg in ("noise_model", "dem_noise_model"):
            with pytest.raises(ValueError):
                build_stimflow_code(chunks, **{arg: {"Typo": nm}})

        # Without a DEM noise model the decoder has no priors; an
        # impossible sequence has no compiled flows
        data = build_stimflow_code(chunks).instructions["Decoder"].data
        seq = ("Init", "First Round", "Measure")
        with pytest.raises(ValueError):
            _compile_stimflow_sequence(seq, data["chunks_json"])
        noisy = build_stimflow_code(chunks, noise_model=nm)
        with pytest.raises(ValueError):
            _compile_stimflow_sequence(
                ("Init", "Round"),
                noisy.instructions["Decoder"].data["chunks_json"],
            )

        # A Pauli-target observable can't be rebuilt from the record
        init = chunks["Init"]
        magic = sf.Chunk(
            init.circuit + stim.Circuit("OBSERVABLE_INCLUDE(3) X0"),
            flows=init.flows,
            q2i=init.q2i,
            o2i={**init.o2i, "magic": 3},
            discarded_inputs=init.discarded_inputs,
            discarded_outputs=init.discarded_outputs,
        )
        code = build_stimflow_code({**chunks, "Init": magic}, noise_model=nm)
        program = _chunk_program(code, ["Init", "First Round", "Measure"])
        with pytest.raises(NotImplementedError):
            StimEngine().run(program, 5)
