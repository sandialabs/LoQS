"""Tester for loqs.engines.StimEngine."""

from pathlib import Path

import numpy as np
from numpy.random import SeedSequence
import pytest

stim = pytest.importorskip("stim")

from loqs.backends import (
    DictNoiseModel,
    NumpyStatevectorQuantumState,
    STIMPhysicalCircuit,
    STIMQuantumState,
    propagate_state,
)
from loqs.backends.reps import (
    ProbabilisticStimGateRep,
    StimCircuitGateRep,
    StimCircuitInstrumentRep,
    ZBasisProjectionInstrumentRep,
)
from loqs.core import (
    CompiledProgram,
    Frame,
    History,
    HistoryDataCollector,
    InstructionStack,
    MeasurementOutcomes,
    OutputResults,
    QECCode,
    QuantumProgram,
)
from loqs.core.instructions import InstructionLabel
from loqs.core.instructions.builders import (
    build_composite_instruction,
    build_lookup_decoder_instruction,
    build_object_builder_instruction,
    build_physical_circuit_instruction,
)
from loqs.core.instructions.instruction import Instruction
from loqs.engines import StimEngine
from loqs.internal.seeding import (
    INSTRUCTION_STREAM,
    child_seed_sequence,
    seed_sequence_to_dict,
    seed_word,
)
from loqs.tools.stimtools import (
    _label_order,
    _shot_record,
    build_stim_decoder_instruction,
    build_stim_model,
    stim_record_from_outcomes,
)

NOISE = dict(
    after_clifford_depolarization=0.005,
    after_reset_flip_probability=0.005,
    before_measure_flip_probability=0.005,
)


# TODO: Clean this up after #100 lands
def split_program(
    rounds=3, state_type=STIMQuantumState, seed=None, decoder=False
):
    """A noisy surface-code program split at TICKs into several steps.

    With `decoder`, a DEM decoder step follows the circuits.
    """
    ideal = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=rounds
    )
    noisy = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=rounds, **NOISE
    )
    full = STIMPhysicalCircuit(ideal.flattened(), suppress_tick_warning=True)
    labels = full.qubit_labels
    chunks, cur, ticks = [], [], 0
    for line in str(full.circuit).split("\n"):
        cur.append(line)
        if line.strip() == "TICK":
            ticks += 1
            if ticks % 4 == 0:
                chunks.append("\n".join(cur))
                cur = []
    if cur:
        chunks.append("\n".join(cur))
    assert len(chunks) >= 4
    insts = [
        build_physical_circuit_instruction(
            STIMPhysicalCircuit(
                stim.Circuit(c),
                qubit_labels=labels,
                suppress_tick_warning=True,
            ),
            name=f"chunk {i}",
        )
        for i, c in enumerate(chunks)
    ]
    if decoder:
        insts.append(
            build_stim_decoder_instruction(
                full, dem=noisy.detector_error_model(decompose_errors=True)
            )
        )
    program = QuantumProgram(
        [
            {
                "instruction": "Init State",
                "state": len(labels),
                "qubit_labels": labels,
            }
        ]
        + [InstructionLabel(i) for i in insts],
        default_noise_model=build_stim_model(ideal, **NOISE),
        state_type=state_type,
        default_base_seed=seed,
    )
    return program, noisy, full


def joined(compiled):
    return stim.Circuit(
        "\n".join(s["emitted"]["stim"] for s in compiled.steps if s["emitted"])
    )


def sorted_dem(circuit):
    return sorted(str(i) for i in circuit.detector_error_model().flattened())


def simple_program(circuit_text, labels, state_labels=None, **kwargs):
    """A program of one circuit, with a zero-error model."""
    physical = STIMPhysicalCircuit(
        circuit_text, qubit_labels=labels, suppress_tick_warning=True
    )
    inst = build_physical_circuit_instruction(physical, name="circuit")
    stack = [
        {
            "instruction": "Init State",
            "state": len(labels),
            "qubit_labels": state_labels or labels,
        },
        InstructionLabel(inst),
    ]
    model = build_stim_model(stim.Circuit("X 0\nM 0\nR 0\n"))
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=STIMQuantumState,
        **kwargs,
    )


class TestCompile:

    def test_trace_is_exact(self):
        program, noisy, _ = split_program()
        compiled = StimEngine().compile(program)

        assert isinstance(compiled, CompiledProgram)
        text = joined(compiled)
        assert text.num_measurements == noisy.num_measurements
        assert text.num_detectors == noisy.num_detectors
        assert sorted_dem(text) == sorted_dem(noisy)
        assert (
            sum(len(s["outcome_labels"]) for s in compiled.steps)
            == noisy.num_measurements
        )

    @pytest.mark.parametrize("format", ["json", "hdf5"])
    def test_compiled_program_round_trip(self, format, make_temp_path):
        program, _, _ = split_program(rounds=2, decoder=True)
        compiled = StimEngine().compile(program)
        assert compiled.steps[-1]["reads"]
        with make_temp_path(suffix=f".{format}") as f_path:
            compiled.write(f_path)
            loaded = CompiledProgram.read(f_path)
        assert loaded.qubit_labels == compiled.qubit_labels
        assert loaded.steps == compiled.steps


class TestRefusals:

    @staticmethod
    def _with_step(apply_fn):
        """`simple_program`'s circuits, then one classical step."""
        program = simple_program("X 0\nM 0\n", [0])
        extra = InstructionLabel(Instruction(apply_fn, name="classical"))
        stack = list(program.instruction_stack) + [extra]
        return QuantumProgram.from_quantum_program(
            program, InstructionStack(stack)
        )

    @classmethod
    def _stack_reader(cls):
        return cls._with_step(lambda stack: Frame({}))

    @classmethod
    def _stack_writer(cls):
        return cls._with_step(lambda: Frame({"stack": InstructionStack([])}))

    @classmethod
    def _state_reader(cls):
        return cls._with_step(
            lambda state: Frame({"n": len(state.qubit_labels)})
        )

    @classmethod
    def _state_reader_in_composite(cls):
        step = Instruction(
            lambda state: Frame({"n": len(state.qubit_labels)}),
            name="classical",
        )
        composite = build_composite_instruction([step], name="wrapped")
        program = simple_program("X 0\nM 0\n", [0])
        stack = list(program.instruction_stack) + [InstructionLabel(composite)]
        return QuantumProgram.from_quantum_program(
            program, InstructionStack(stack)
        )

    @classmethod
    def _composite_forwards_outcomes(cls):
        step = Instruction(
            lambda measurement_outcomes: Frame(
                {"bit": int(measurement_outcomes[0][0])}
            ),
            name="classical",
        )
        composite = build_composite_instruction([step], name="forwarding")
        program = simple_program("X 0\nM 0\n", [0])
        stack = list(program.instruction_stack) + [InstructionLabel(composite)]
        return QuantumProgram.from_quantum_program(
            program, InstructionStack(stack)
        )

    @staticmethod
    def _probabilistic():
        rep = ProbabilisticStimGateRep([("X 0", 0.5), ("I 0", 0.5)], (0,))
        model = DictNoiseModel(
            {"X": rep},
            {"M": StimCircuitInstrumentRep("M 0", ())},
            gatereps=[ProbabilisticStimGateRep],
            instreps=[StimCircuitInstrumentRep],
        )
        program = simple_program("X 0\nTICK\nM 0\n", [0])
        return QuantumProgram.from_quantum_program(
            program, default_noise_model=model
        )

    @staticmethod
    def _custom_circuit():
        program = simple_program("X 0\n", [0, 1])
        stack = list(program.instruction_stack) + [
            InstructionLabel(_peeking_instruction())
        ]
        return QuantumProgram.from_quantum_program(
            program, InstructionStack(stack)
        )

    @staticmethod
    def _setup_seed_reader():
        program = simple_program("X 0\nM 0\n", [0])
        init, circuit = list(program.instruction_stack)
        reader = Instruction(
            lambda seed: Frame({"seed_seen": seed}),
            name="seeded setup",
            type="Object builder",
        )
        return QuantumProgram.from_quantum_program(
            program,
            InstructionStack([init, InstructionLabel(reader), circuit]),
        )

    @staticmethod
    def _unreported():
        # `M` is filed as a gate rep: it writes a record bit with no outcome
        model = DictNoiseModel(
            {
                "X": StimCircuitGateRep("X 0", ()),
                "M": StimCircuitGateRep("M 0", ()),
            },
            {},
            gatereps=[StimCircuitGateRep],
            instreps=[ZBasisProjectionInstrumentRep, StimCircuitInstrumentRep],
        )
        program = simple_program("X 0\nTICK\nM 0\n", [0])
        return QuantumProgram.from_quantum_program(
            program, default_noise_model=model
        )

    @staticmethod
    def _state_replaced():
        program = simple_program("X 0\nM 0\n", [0])
        stack = list(program.instruction_stack)
        init, circuit = stack
        return QuantumProgram.from_quantum_program(
            program, InstructionStack([init, circuit, init, circuit])
        )

    @staticmethod
    def _statevector():
        program, _, _ = split_program(state_type=NumpyStatevectorQuantumState)
        return program

    @staticmethod
    def _plain_state_builder():
        program = simple_program("X 0\nM 0\n", [0])
        builder = build_object_builder_instruction("state", STIMQuantumState)
        stack = [
            InstructionLabel(builder, state=1),
            list(program.instruction_stack)[1],
        ]
        return QuantumProgram(
            stack, default_noise_model=program.default_noise_model
        )

    @staticmethod
    def _flipped_history():
        program = simple_program("X 0\nM 0\n", [0, 1])
        circuit = list(program.instruction_stack)[1]
        history = History(
            [Frame({"state": STIMQuantumState([0, 1]), "stack": [circuit]})]
        )
        return QuantumProgram(
            [circuit],
            initial_history=history,
            default_noise_model=program.default_noise_model,
        )

    @pytest.mark.parametrize(
        "make",
        [
            "_statevector",
            "_probabilistic",
            "_unreported",
            "_state_replaced",
            "_plain_state_builder",
            "_flipped_history",
            "_stack_reader",
            "_stack_writer",
            "_state_reader",
            "_state_reader_in_composite",
            "_composite_forwards_outcomes",
            "_custom_circuit",
            "_setup_seed_reader",
        ],
        ids=[
            "statevector-state",
            "probabilistic-rep",
            "unreported-bits",
            "state-replaced",
            "plain-state-builder",
            "flipped-initial-history",
            "stack-reader",
            "stack-writer",
            "state-reader",
            "state-reader-in-composite",
            "composite-forwards-outcomes",
            "custom-circuit",
            "setup-seed-reader",
        ],
    )
    def test_refused(self, make):
        program = getattr(self, make)()
        with pytest.raises(NotImplementedError):
            StimEngine().compile(program)

    def test_bit_list_init_state_refused(self):
        program = simple_program("X 0\nM 0\n", [0, 1])
        circuit = list(program.instruction_stack)[1]
        init = {"instruction": "Init State", "state": [1, 0]}
        program = QuantumProgram.from_quantum_program(
            program, InstructionStack([init, circuit])
        )
        with pytest.raises(ValueError) as exc:
            StimEngine().compile(program)
        assert isinstance(exc.value.__cause__, NotImplementedError)

    def test_frame_limit_truncation_raises(self):
        program, _, _ = split_program()
        with pytest.warns(UserWarning), pytest.raises(RuntimeError):
            StimEngine(max_frame_limit=2).compile(program)


def assert_agree(a, b, sigmas=3):
    """Per-shot sums of two `(shots, n)` samples agree within `sigmas`."""
    x, y = a.sum(axis=1).astype(float), b.sum(axis=1).astype(float)
    sigma = np.sqrt(x.var() / len(x) + y.var() / len(y))
    assert abs(x.mean() - y.mean()) <= sigmas * sigma


class TestRun:

    def test_batched_against_stim(self):
        import pymatching

        n = 100_000
        program, noisy, _ = split_program(seed=1, decoder=True)
        decoder = program.instruction_stack[-1]["instruction"]
        calls = []
        apply_fn = decoder.apply_fn

        def counted(*args, **kwargs):
            calls.append(1)
            return apply_fn(*args, **kwargs)

        decoder.apply_fn = counted
        results = StimEngine().run(
            program, n, outputs=["logical_error", "predicted_observables"]
        )
        det, obs = noisy.compile_detector_sampler(seed=2).sample(
            n, separate_observables=True
        )
        matching = pymatching.Matching.from_detector_error_model(
            noisy.detector_error_model(decompose_errors=True)
        )
        expected = np.any(matching.decode_batch(det) != obs, axis=1)

        assert results["measurements"].shape == (n, noisy.num_measurements)
        assert results["detectors"].shape == (n, noisy.num_detectors)
        assert results["observables"].shape == (n, noisy.num_observables)
        assert results["logical_error"].shape == (n,)
        assert results["predicted_observables"].shape == (n, 1)
        assert_agree(results["detectors"], det)
        assert_agree(results["observables"], obs)
        assert_agree(
            results["logical_error"].reshape(-1, 1), expected.reshape(-1, 1)
        )
        assert len(calls) < n

    def test_kept_marks_shots_without_detectors(self):
        program = simple_program(
            "X_ERROR(0.5) 0\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n",
            [0, 1],
        )
        results = StimEngine().run(program, 10)

        assert results["kept"].dtype == bool
        assert results["kept"].shape == (10,)
        assert (results["kept"] == ~results["measurements"][:, 0]).all()

    @pytest.mark.slow
    def test_batched_against_per_shot(self):
        program, _, full = split_program(seed=3, decoder=True)
        per_shot = program.run(3_000, verbose=False)
        record = stim_record_from_outcomes(full, per_shot)
        results = StimEngine().run(program, 100_000, outputs=["logical_error"])
        errors = np.asarray(
            per_shot.collect_shot_data("logical_error", -1), dtype=float
        )

        assert_agree(results["detectors"], record.detectors)
        assert_agree(results["observables"], record.observables)
        assert_agree(
            results["logical_error"].reshape(-1, 1), errors.reshape(-1, 1)
        )

    def test_batched_decoder_in_replay(self, monkeypatch):
        memory, _, _ = split_program(seed=1, decoder=True)
        decoder = memory.instruction_stack[-1]["instruction"]
        decodes, replays = [], []
        apply_fn, replay = decoder.apply_fn, StimEngine._replay

        def counted(*args, **kwargs):
            decodes.append(1)
            return apply_fn(*args, **kwargs)

        def spy(*args, **kwargs):
            replays.append(1)
            return replay(*args, **kwargs)

        def copy_detectors(detectors):
            return Frame({"seen": detectors})

        decoder.apply_fn = counted
        monkeypatch.setattr(StimEngine, "_replay", spy)
        extra = InstructionLabel(Instruction(copy_detectors, name="copy"))
        stack = list(memory.instruction_stack) + [extra]
        program = QuantumProgram.from_quantum_program(
            memory, InstructionStack(stack)
        )
        n = 10
        results = StimEngine().run(program, n, outputs=["seen"])
        assert np.array_equal(results["seen"], results["detectors"])
        assert (
            results.collect_shot_data("seen", -1) == results["seen"].tolist()
        )
        assert len(decodes) < n

        replays.clear()
        collector = {
            "key": "logical_error",
            "indices": "all",
            "strip_none_entries": True,
        }
        StimEngine().run(memory, n, outputs=[collector])
        assert len(replays) < n

    @pytest.mark.parametrize("kind", ["init-state", "initial-history"])
    def test_permuted_integer_labels(self, kind):
        labels = [7, 3, 11, 0, 5]
        state_labels = [5, 0, 11, 3, 7]
        parts = [
            STIMPhysicalCircuit(
                text, qubit_labels=labels, suppress_tick_warning=True
            )
            for text in ("X 0 2\nTICK\nM 0 1\n", "X 4\nTICK\nM 2 3 4\n")
        ]
        insts = [
            InstructionLabel(
                build_physical_circuit_instruction(p, name=f"part {i}")
            )
            for i, p in enumerate(parts)
        ]
        model = build_stim_model(stim.Circuit("X 0\nM 0\n"))
        if kind == "init-state":
            program = QuantumProgram(
                [
                    {
                        "instruction": "Init State",
                        "state": 5,
                        "qubit_labels": state_labels,
                    }
                ]
                + insts,
                default_noise_model=model,
                state_type=STIMQuantumState,
            )
        else:
            state = STIMQuantumState(5, qubit_labels=state_labels)
            program = QuantumProgram(
                insts,
                initial_history=History(
                    [Frame({"state": state, "stack": list(insts)})]
                ),
                default_noise_model=model,
            )

        compiled = StimEngine().compile(program)
        batched = StimEngine().run(program, 3)["measurements"]
        per_shot = program.run(3, verbose=False)
        order = [lbl for s in compiled.steps for lbl in s["outcome_labels"]]
        for shot in range(3):
            expected: dict = {}
            for frame in per_shot.shot_histories[shot]:
                for lbl, vals in (
                    frame.get("measurement_outcomes") or {}
                ).items():
                    expected.setdefault(lbl, []).extend(int(v) for v in vals)
            got: dict = {}
            for lbl, bit in zip(order, batched[shot]):
                got.setdefault(lbl, []).append(int(bit))
            assert got == expected

    @pytest.mark.parametrize("path", ["batched", "fast-path"])
    def test_same_seed_same_arrays(self, path):
        # One object for both runs, so a run that spawns from it shows
        seed = SeedSequence(7)
        if path == "batched":
            program, _, _ = split_program(seed=seed)
            outputs, keys = None, ("measurements", "detectors", "observables")
            shots = 1_000
        else:
            program = _outcome_dependent_program(seed=seed)
            outputs, keys = _FAST_OUTPUTS, ("measurements", "branch")
            shots = 10
        first = StimEngine().run(program, shots, outputs=outputs)
        second = StimEngine().run(program, shots, outputs=outputs)
        for key in keys:
            for a, b in zip(first.records(key), second.records(key)):
                assert np.array_equal(a, b)

    @pytest.mark.parametrize("path", ["batched", "fast-path"])
    def test_replay_from_recorded_root(self, path):
        if path == "batched":
            program, _, _ = split_program()
            outputs, keys = None, ("measurements", "detectors", "observables")
            shots = 1_000
        else:
            program = _outcome_dependent_program()
            outputs, keys = _FAST_OUTPUTS, ("measurements", "branch")
            shots = 10
        first = StimEngine().run(program, shots, outputs=outputs)
        assert isinstance(first.root_seed, SeedSequence)
        replay = QuantumProgram.from_quantum_program(
            program, default_base_seed=first.root_seed
        )
        second = StimEngine().run(replay, shots, outputs=outputs)
        for key in keys:
            for a, b in zip(first.records(key), second.records(key)):
                assert np.array_equal(a, b)

    def test_seeded_initial_state_is_root(self):
        # The traced copy's state has lost this seed
        insts = list(simple_program("H 0\nM 0\n", [0]).instruction_stack)[1:]
        state = STIMQuantumState(1, qubit_labels=[0], seed=5)
        program = QuantumProgram(
            insts,
            initial_history=History([Frame({"state": state, "stack": insts})]),
            default_noise_model=build_stim_model(stim.Circuit("H 0\nM 0\n")),
        )
        results = StimEngine().run(program, 2)
        assert seed_sequence_to_dict(results.root_seed) == (
            seed_sequence_to_dict(state.seed_sequence)
        )

    def test_read_back_program_runs(self, tmp_path):
        path = str(tmp_path / "program.json")
        simple_program("X 0\nM 0\n", [0]).write(path)
        records = StimEngine().run(QuantumProgram.read(path), 3)
        assert np.array_equal(records["measurements"], [[1]] * 3)


def _assert_record(expected, got):
    """A shot's record equals `collect_shot_data`'s, at every level."""
    if isinstance(got, list):
        assert len(got) == len(expected)
        for e, g in zip(expected, got):
            _assert_record(e, g)
    else:
        assert np.array_equal(np.asarray(expected), got)


def _replayed(program, shots, collectors):
    """Per-shot results, and the engine's outputs on the same shots.

    Each shot's record is rebuilt from its frames' outcomes in the
    compiled steps' order, then fed to the shot replay.
    """
    engine = StimEngine()
    plan = engine._plan(program)
    per_shot = program.run(shots, verbose=False)
    order = tuple(
        lbl for s in plan.compiled.steps for lbl in s["outcome_labels"]
    )
    rows = np.array(
        [
            _shot_record(
                [f.get("measurement_outcomes") for f in history], order
            )
            for history in (per_shot.shot_histories[i] for i in range(shots))
        ]
    )
    resolved = engine._resolve(plan, collectors)
    out = engine._outputs(plan, rows, resolved)
    results = OutputResults(out)
    for col in collectors:
        key = col["key"]
        expected = HistoryDataCollector.from_raw(col).collect(per_shot)
        records = results.records(key)
        assert len(records) == shots
        for e, g in zip(expected, records):
            _assert_record(e, g)
    return plan, results


def _track(patch_label, patches, seed):
    data = patches[patch_label].data
    data["rounds"] = data.get("rounds", 0) + 1
    return Frame({"rounds": data["rounds"], "draw": seed >> 1})


def _readout(patch_label, patches, measurement_outcomes):
    frame = patches[patch_label].pauli_frame
    bits = [
        int(measurement_outcomes[q][0]) ^ frame.get_bit("X", q)
        for q in ("D0", "D1", "D2")
    ]
    return Frame({"corrected": bits, "logical": int(sum(bits) >= 2)})


def _feed_forward_program():
    labels = ["D0", "D1", "D2", "A0", "A1"]

    def circuit(text, name, **kwargs):
        physical = STIMPhysicalCircuit(
            text, qubit_labels=labels, suppress_tick_warning=True
        )
        return InstructionLabel(
            build_physical_circuit_instruction(physical, name=name, **kwargs),
            patch_label="L0",
        )

    table = {"00": "III", "10": "XII", "11": "IXI", "01": "IIX"}
    decode = InstructionLabel(
        build_lookup_decoder_instruction(
            table,
            [("A0", -2, 0), ("A1", -2, 0)],
            "raw_syn",
            diff_prev_syndrome=True,
            name="Decode",
        ),
        patch_label="L0",
    )
    track = InstructionLabel(
        Instruction(_track, name="Track"), patch_label="L0"
    )
    readout = InstructionLabel(
        Instruction(
            _readout,
            param_priorities={"measurement_outcomes": ["history[-1]"]},
            name="Readout",
        ),
        patch_label="L0",
    )
    syndrome = lambda: circuit(  # noqa: E731
        "CX 0 3 1 3 1 4 2 4\nTICK\nMR 3 4\n", "SE"
    )
    code = QECCode({}, labels, ["D0", "D1", "D2"])
    stack = [
        {"instruction": "Init State", "state": 5, "qubit_labels": labels},
        {
            "instruction": "Init Patch Rep",
            "new_patch_label": "L0",
            "qubits": labels,
        },
        syndrome(),
        track,
        decode,
        circuit("I 0 1 2\n", "Flip", pauli_frame_update="H"),
        syndrome(),
        track,
        decode,
        circuit("M 0 1 2\n", "Measure data"),
        readout,
    ]
    model = build_stim_model(
        stim.Circuit("CX 0 1\nI 0\nMR 0\nM 0\n"),
        after_clifford_depolarization=0.1,
    )
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=STIMQuantumState,
        patch_types={"Rep": code},
        default_base_seed=11,
    )


class TestFeedForward:

    def test_lookup_decoder_shot_for_shot(self):
        program = _feed_forward_program()
        keys = [
            "raw_syn",
            "syndrome_diff",
            "rounds",
            "draw",
            "corrected",
            "logical",
        ]
        collectors = [
            {"key": k, "indices": "all", "strip_none_entries": True}
            for k in keys
        ]
        plan, results = _replayed(program, 50, collectors)

        assert results["raw_syn"].shape == (50, 2, 2)
        # The readout depends on both decoders
        decoders = [
            i
            for i, s in enumerate(plan.compiled.steps)
            if s["name"] == "Decode"
        ]
        assert len(decoders) == 2
        assert set(decoders) <= set(plan.compiled.steps[-1]["reads"])

    def test_steane_codepack_shot_for_shot(self):
        pytest.importorskip("pygsti")
        from loqs.backends import ListPhysicalCircuit
        from loqs.backends.reps import StimCircuitGateRep
        from loqs.codepacks import codepack_7_1_3_quantinuum2021 as steane
        from loqs.core.instructions import builders

        qubits = ["A0", "A1", "A2"] + [f"D{i+3}" for i in range(7)]
        code = steane.create_qec_code(circuit_backend=ListPhysicalCircuit)
        model = steane.create_ideal_model(
            qubits, gaterep=StimCircuitGateRep, model_backend=DictNoiseModel
        )
        error = ListPhysicalCircuit([[("Gxpi", "D3")]], qubit_labels=qubits)
        code.instructions["Injected Data Error"] = (
            builders.build_physical_circuit_instruction(
                error, name="Injected Data Error"
            )
        )

        def rnd():
            return [
                ("Unflagged Parallel S1-S2-S3 Check", "L0"),
                ("Unflagged Parallel S4-S5-S6 Check", "L0"),
                ("QEC Decoder", "L0"),
            ]

        stack = [
            {
                "instruction": "Init State",
                "state": len(qubits),
                "qubit_labels": qubits,
            },
            {
                "instruction": "Init Patch Steane",
                "new_patch_label": "L0",
                "qubits": qubits,
            },
            ("Non-FT Zero Prep", "L0"),
            ("Injected Data Error", "L0"),
            *rnd(),
            ("H", "L0"),
            *rnd(),
            ("H", "L0"),
            ("X", "L0"),
            *rnd(),
            ("FT Logical Z Measure", "L0"),
        ]
        program = QuantumProgram(
            InstructionStack(stack),
            default_noise_model=model,
            state_type=STIMQuantumState,
            patch_types={"Steane": code},
            default_base_seed=5,
        )
        plan = StimEngine()._plan(program)
        # Every key a classical step sets whose dry-run values are numeric
        values: dict = {}
        for step in plan.steps:
            if step.kind == "classical":
                i = plan.steps.index(step) - plan.n_setup + 1
                for k in step.keys:
                    values.setdefault(k, []).append(plan.dry[i].get(k))
        keys = []
        for k, vals in values.items():
            arrs = [StimEngine._numeric(v) for v in vals]
            if all(a is not None for a in arrs) and (
                len({a.ndim for a in arrs}) == 1
            ):
                keys.append(k)
        assert "logical_measurement" in keys
        collectors = [
            {"key": k, "indices": "all", "strip_none_entries": True}
            for k in keys
        ]
        _replayed(program, 3, collectors)


class TestOutputRefusals:

    @pytest.mark.parametrize(
        "outputs, error",
        [
            (
                [
                    {
                        "key": "logical_error",
                        "indices": "all",
                        "frame_filter": {"logical_error": True},
                    }
                ],
                NotImplementedError,
            ),
            (["detectors"], ValueError),
            ([{"key": "state", "indices": 0}], NotImplementedError),
        ],
        ids=["per-shot-filter", "engine-name", "setup-frame"],
    )
    def test_refused_before_any_shot(self, outputs, error):
        pytest.importorskip("pymatching")
        program, _, _ = split_program(decoder=True)
        with pytest.raises(error):
            StimEngine().run(program, 2, outputs=outputs)


def _branch(measurement_outcomes, stack):
    """Insert circuit `D` at the front of the stack when qubit 0 read 1."""
    bit = int(measurement_outcomes[0][0])
    if bit:
        stack = stack.insert_instruction(0, InstructionLabel(_branch.circuit))
    return Frame({"stack": stack, "branch": bit, "copy": bit})


def _outcome_dependent_stack():
    """Circuits, then a step that inserts a circuit when a bit reads 1."""
    labels = [0, 1, 2]

    def circuit(text, name):
        return build_physical_circuit_instruction(
            STIMPhysicalCircuit(
                text, qubit_labels=labels, suppress_tick_warning=True
            ),
            name=name,
        )

    plain = circuit("MR 1\n", "C")
    _branch.circuit = circuit("X 2\nTICK\nM 2\n", "D")
    return [
        {"instruction": "Init State", "state": 3, "qubit_labels": labels},
        InstructionLabel(plain, error_injections=[(0, "X", 1)]),
        InstructionLabel(build_composite_instruction([plain], name="plain C")),
        InstructionLabel(circuit("H 0\nTICK\nMR 0\n", "H")),
        InstructionLabel(Instruction(_branch, name="Branch")),
    ]


def _outcome_dependent_program(*tail, seed=None, branch=True):
    model = build_stim_model(stim.Circuit("H 0\nX 0\nM 0\nMR 0\n"))
    stack = _outcome_dependent_stack()
    if not branch:
        stack = stack[:-1]
    return QuantumProgram(
        stack + [InstructionLabel(t) for t in tail],
        default_noise_model=model,
        state_type=STIMQuantumState,
        default_base_seed=seed,
    )


def _state_user(state):
    return Frame({"n": len(state.qubit_labels)})


def _rebuild():
    return Frame({"state": STIMQuantumState(1)})


def _rebuilding_reader(seed, stack):
    if seed % 2:
        stack = stack.insert_instruction(
            0, InstructionLabel(Instruction(_rebuild, name="rebuild"))
        )
    return Frame({"stack": stack})


def _peeking_circuit(state, model):
    """A physical circuit whose own code reads the state."""
    text = "X 1\nM 1\n" if state.state.peek_z(0) == -1 else "M 1\n"
    circuit = STIMPhysicalCircuit(
        text, qubit_labels=[0, 1], suppress_tick_warning=True
    )
    new_state, outcomes = propagate_state(circuit, model, state, True)
    return Frame(
        {
            "state": new_state,
            "measurement_outcomes": MeasurementOutcomes(outcomes),
            "applied_stim_circuit_str": str(new_state.latest_applied_circuit),
        }
    )


def _peeking_instruction():
    return Instruction(
        _peeking_circuit, name="peeking", type="Physical circuit"
    )


def _peeking_reader(seed, stack):
    if seed % 2:
        stack = stack.insert_instruction(
            0, InstructionLabel(_peeking_instruction())
        )
    return Frame({"stack": stack})


def _loop(stack):
    return Frame(
        {
            "stack": stack.insert_instruction(
                0, InstructionLabel(Instruction(_loop, name="loop"))
            )
        }
    )


def _looping_reader(seed, stack):
    if seed % 2:
        stack = stack.insert_instruction(
            0, InstructionLabel(Instruction(_loop, name="loop"))
        )
    return Frame({"stack": stack})


def _peek_stack(stack):
    """A classical step that reads the stack and leaves it alone."""
    return Frame({})


def _draw(seed):
    return Frame({"draw": seed >> 1})


def _big():
    return Frame({"draw": 2**63 + 5})


def _small():
    return Frame({"draw": 1})


def _pair():
    return Frame({"draw": (0, 1)})


_TAIL_CALL = 3
"""The tail's call index in `_outcome_dependent_program(branch=False)`:
after the circuit step, the composite and the circuit, which are calls 0 to 2
(the state builder isn't counted)."""


def _tail_root(call):
    """The first integer root whose instruction seed at `call` is even on
    shot 0 and odd on shot 1."""
    for root in range(1000):
        seq = SeedSequence(root)
        words = [
            seed_word(child_seed_sequence(seq, shot, INSTRUCTION_STREAM, call))
            for shot in (0, 1)
        ]
        if words[0] % 2 == 0 and words[1] % 2 == 1:
            return root
    raise AssertionError("no root found")


_FAST_OUTPUTS = [
    {"key": "branch", "indices": "all", "strip_none_entries": True},
    {"key": "copy", "indices": 5},
]


class TestFastPath:

    @staticmethod
    def _choice_program(operations):
        """`X 1`, `M 1 0` on labels `[1, 0]`, with `X` drawn from `operations`."""
        rep = ProbabilisticStimGateRep(operations, (0,))
        model = DictNoiseModel(
            {"X": rep},
            {"M": StimCircuitInstrumentRep("M 0", ())},
            gatereps=[ProbabilisticStimGateRep],
            instreps=[StimCircuitInstrumentRep],
        )
        program = simple_program("X 1\nTICK\nM 1 0\n", [1, 0])
        return QuantumProgram.from_quantum_program(
            program, default_noise_model=model, default_base_seed=3
        )

    def test_noisy_measurement_against_stim(self):
        text = "H 1\nTICK\nM(0.2) 0\nMX(0.3) 1\n"
        n = 2000
        program = simple_program(text, [0, 1], default_base_seed=5)
        # A stack-reading classical step sends `run` down the fast path
        extra = InstructionLabel(
            Instruction(lambda stack: Frame({}), name="classical")
        )
        program = QuantumProgram.from_quantum_program(
            program,
            InstructionStack(list(program.instruction_stack) + [extra]),
            default_noise_model=build_stim_model(
                stim.Circuit("H 0\nM 0\nMX 0")
            ),
        )
        got = np.asarray(StimEngine().run(program, n)["measurements"])
        expected = stim.Circuit(text).compile_sampler(seed=1).sample(n)
        assert got.shape == (n, 2)
        for i in range(2):
            assert_agree(got[:, [i]], expected[:, [i]])

    @staticmethod
    def _seed_reading_program(qubits, seed, reads=1):
        """`MX` on every qubit, a stack-reading step (so `run` takes the
        fast path), then `reads` steps that record their seed as `draw`."""
        labels = list(range(qubits))
        program = simple_program(
            "MX " + " ".join(map(str, labels)) + "\n",
            labels,
            default_base_seed=seed,
        )
        steps = [InstructionLabel(Instruction(_peek_stack, name="classical"))]
        steps += [InstructionLabel(Instruction(_draw, name="Draw"))] * reads
        return QuantumProgram.from_quantum_program(
            program,
            InstructionStack(list(program.instruction_stack) + steps),
            default_noise_model=build_stim_model(
                stim.Circuit("H 0\nM 0\nMX 0")
            ),
        )

    def test_nearby_integer_seeds_differ(self):
        shots = 10
        outputs = [
            {"key": "draw", "indices": "all", "strip_none_entries": True}
        ]
        runs = []
        for seed in (1, 2):
            program = self._seed_reading_program(20, seed)
            results = StimEngine().run(program, shots, outputs=outputs)
            runs.append(
                (
                    np.array([np.asarray(r) for r in results["measurements"]]),
                    np.array([np.asarray(r) for r in results.records("draw")]),
                )
            )
        for a, b in zip(*runs):
            assert not np.array_equal(a[1:], b[:-1])
            assert not np.array_equal(a[:-1], b[1:])

    def test_refuses_int_above_int64(self):
        base = self._seed_reading_program(2, 1, reads=0)
        steps = [
            InstructionLabel(Instruction(_peek_stack, name="classical")),
            InstructionLabel(Instruction(_big, name="Big")),
            InstructionLabel(Instruction(_small, name="Small")),
        ]
        program = QuantumProgram.from_quantum_program(
            base,
            InstructionStack(list(base.instruction_stack) + steps),
            default_noise_model=base.default_noise_model,
        )
        outputs = [
            {"key": "draw", "indices": "all", "strip_none_entries": True}
        ]
        with pytest.raises(ValueError, match="draw"):
            StimEngine().run(program, 2, outputs=outputs)

    def test_refuses_tuple_output(self):
        base = self._seed_reading_program(2, 1, reads=0)
        steps = [
            InstructionLabel(Instruction(_peek_stack, name="classical")),
            InstructionLabel(Instruction(_pair, name="Pair")),
        ]
        program = QuantumProgram.from_quantum_program(
            base,
            InstructionStack(list(base.instruction_stack) + steps),
            default_noise_model=base.default_noise_model,
        )
        outputs = [
            {"key": "draw", "indices": "all", "strip_none_entries": True}
        ]
        with pytest.raises(ValueError, match="draw"):
            StimEngine().run(program, 2, outputs=outputs)

    def test_instruction_seed_per_call(self):
        # The setup holds a step that builds no state, after "Init State"
        labels = ["D0", "D1", "D2"]
        physical = STIMPhysicalCircuit(
            "MX 0 1 2\n", qubit_labels=labels, suppress_tick_warning=True
        )
        circuit = build_physical_circuit_instruction(physical, name="MX")
        stack = [
            {"instruction": "Init State", "state": 3, "qubit_labels": labels},
            {
                "instruction": "Init Patch Rep",
                "new_patch_label": "L0",
                "qubits": labels,
            },
            InstructionLabel(circuit, patch_label="L0"),
            InstructionLabel(Instruction(_peek_stack, name="classical")),
            InstructionLabel(Instruction(_draw, name="Draw")),
            InstructionLabel(Instruction(_draw, name="Draw")),
        ]
        program = QuantumProgram(
            stack,
            default_noise_model=build_stim_model(
                stim.Circuit("H 0\nM 0\nMX 0")
            ),
            state_type=STIMQuantumState,
            patch_types={"Rep": QECCode({}, labels, labels)},
            default_base_seed=5,
        )
        collectors = [
            {"key": "draw", "indices": "all", "strip_none_entries": True}
        ]
        shots = 6
        per_shot = program.run(shots, verbose=False)
        results = StimEngine().run(program, shots, outputs=collectors)
        expected = HistoryDataCollector.from_raw(collectors[0]).collect(
            per_shot
        )
        records = results.records("draw")
        assert len(records) == shots
        for e, g in zip(expected, records):
            _assert_record(e, g)

    def test_choice_node(self):
        program = self._choice_program([("X 0", 0.2), ("I 0", 0.8)])
        n = 2000
        records = StimEngine().run(program, n)["measurements"]
        bits = np.asarray(records, dtype=int)
        # Label order is [1, 0]; the X on label 1 is the drawn gate
        mean = bits[:, 0].mean()
        sigma = np.sqrt(0.2 * 0.8 / n)
        assert abs(mean - 0.2) <= 3 * sigma
        assert not bits[:, 1].any()

    def test_measuring_alternative_refused(self):
        # However rare, a measuring alternative would shift the record
        program = self._choice_program([("X 0\nM 0", 1e-6), ("I 0", 1 - 1e-6)])
        with pytest.raises(NotImplementedError):
            StimEngine().run(program, 4)

    def test_label_parameters_key_the_cache(self):
        labels = [0, 1]
        mr = build_physical_circuit_instruction(
            STIMPhysicalCircuit(
                "MR 1\n", qubit_labels=labels, suppress_tick_warning=True
            ),
            name="C",
        )
        program = QuantumProgram(
            [
                {
                    "instruction": "Init State",
                    "state": 2,
                    "qubit_labels": labels,
                },
                InstructionLabel(mr, error_injections=[(0, "X", 1)]),
                InstructionLabel(mr),
                InstructionLabel(
                    Instruction(
                        lambda stack: Frame({"stack": stack}), name="r"
                    )
                ),
            ],
            default_noise_model=build_stim_model(stim.Circuit("X 0\nMR 0\n")),
            state_type=STIMQuantumState,
            default_base_seed=1,
        )
        records = StimEngine().run(program, 3)["measurements"]
        assert np.array_equal(records, [[1, 0]] * 3)

    def test_outcome_dependent_order(self, monkeypatch):
        calls = []
        compile_circuit = StimEngine._fast_circuit

        def spy(self, *args, **kwargs):
            calls.append(1)
            return compile_circuit(self, *args, **kwargs)

        monkeypatch.setattr(StimEngine, "_fast_circuit", spy)
        results = StimEngine().run(
            _outcome_dependent_program(seed=1), 10, outputs=_FAST_OUTPUTS
        )
        assert len(calls) <= 4
        for rec, branch, copy in zip(
            results.records("measurements"),
            results.records("branch"),
            results.records("copy"),
        ):
            bit = int(rec[2])
            assert list(rec) == [1, 0, bit] + [1] * bit
            assert list(branch) == [bit]
            assert copy == bit

    @pytest.mark.parametrize(
        "apply_fn, engine, error",
        [
            (_state_user, StimEngine(), NotImplementedError),
            (_rebuilding_reader, StimEngine(), NotImplementedError),
            (_looping_reader, StimEngine(max_frame_limit=10), RuntimeError),
            (_peeking_reader, StimEngine(), NotImplementedError),
        ],
        ids=["state-reader", "state-rebuilt", "frame-limit", "custom-circuit"],
    )
    def test_refused(self, apply_fn, engine, error):
        # The tail's seed is even on the traced shot and odd on the next
        program = _outcome_dependent_program(
            Instruction(apply_fn, name="tail"),
            seed=_tail_root(_TAIL_CALL),
            branch=False,
        )
        with pytest.raises(error):
            engine.run(program, 2)

    @pytest.mark.parametrize(
        "pack, damped, gate",
        [
            pytest.param("steane", None, None, id="steane-ft"),
            pytest.param(
                "five-qubit", "Gh", None, id="five-qubit-flagged-damped"
            ),
            pytest.param(
                "five-qubit", None, "K", id="five-qubit-frame-update"
            ),
        ],
    )
    def test_codepack_shot_for_shot(self, pack, damped, gate):
        program, qubits, keys = _codepack_program(pack, 11, damped, gate=gate)
        shots = 10
        collectors = _codepack_collectors(keys)
        per_shot = program.run(shots, verbose=False)
        results = StimEngine().run(program, shots, outputs=collectors)

        for col in collectors:
            expected = HistoryDataCollector.from_raw(col).collect(per_shot)
            records = results.records(col["key"])
            assert len(records) == shots
            for e, g in zip(expected, records):
                _assert_record(e, g)
            assert (
                HistoryDataCollector.from_raw(col).collect(results) == expected
            )
        assert results.num_shots == per_shot.num_shots
        for i, rec in enumerate(results.records("measurements")):
            history = per_shot.shot_histories[i]
            assert np.array_equal(rec, _frame_records(history, qubits))

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "pack, syndrome",
        [("steane", "unflagged_syndrome"), ("five-qubit", "raw_syndrome")],
        ids=["steane-ft", "five-qubit-flagged"],
    )
    def test_codepack_agrees_with_per_shot(self, pack, syndrome):
        reference, _, _ = _codepack_program(pack, 1)
        program, _, _ = _codepack_program(pack, 100_000)
        collectors = [
            {"key": "logical_measurement", "indices": -1},
            *[
                {"key": k, "indices": "all", "strip_none_entries": True}
                for k in ("total_rus_count", syndrome)
            ],
        ]
        per_shot = reference.run(1000, verbose=False)
        results = StimEngine().run(program, 5000, outputs=collectors)

        def quantities(records, key):
            if key == "logical_measurement":
                return [float(np.asarray(r)) for r in records]
            if key == "total_rus_count":
                return [float(np.sum(r)) for r in records]
            return [float(len(r)) for r in records]

        for col in collectors:
            key = col["key"]
            expected = HistoryDataCollector.from_raw(col).collect(per_shot)
            x = np.array(quantities(expected, key))[:, None]
            y = np.array(quantities(results.records(key), key))[:, None]
            assert_agree(x, y)


_STEANE_QUBITS = ["A0", "A1", "A2"] + [f"D{i+3}" for i in range(7)]
_FIVE_QUBITS = ["A0", "A1"] + [f"D{i+2}" for i in range(5)]
_STEANE_KEYS = [
    "classical_syndrome",
    "flag_syndrome_diff",
    "unflagged_syndrome",
    "new_logical_pauli_frame",
]
_FIVE_KEYS = ["raw_syndrome", "syndrome_diff", "raw_M1", "inferred_M1"]


def _noisy_model(ideal, p, damped_gate=None, damping=0.02):
    """The ideal model with depolarizing and readout noise at rate `p`.

    Each gate's text is followed by a depolarizing channel on its targets
    and each measurement is `X_ERROR(p)` then `MR`. A `damped_gate` is a
    `ProbabilisticStimGateRep` of its noisy text and a reset.
    """
    gates = {}
    for (name, qubits), rep in ideal.gate_dict.items():
        n = len(qubits)
        channel = "DEPOLARIZE1" if n == 1 else "DEPOLARIZE2"
        text = (
            f"{rep.circuit_str}\n{channel}({p}) {' '.join(map(str, range(n)))}"
        )
        if name == damped_gate:
            gates[(name, qubits)] = ProbabilisticStimGateRep(
                [(text, 1 - damping), ("R 0", damping)], qubits
            )
        else:
            gates[(name, qubits)] = StimCircuitGateRep(text, qubits)
    insts = {
        key: StimCircuitInstrumentRep(f"X_ERROR({p}) 0\nMR 0", key[1])
        for key in ideal.inst_dict
    }
    return DictNoiseModel(
        gates,
        insts,
        gatereps=[StimCircuitGateRep, ProbabilisticStimGateRep],
        instreps=[StimCircuitInstrumentRep],
    )


def _codepack_program(pack, seed, damped_gate=None, damping=0.02, gate=None):
    """A noisy FT program of a codepack: (program, qubits, collector keys).

    A `gate` (a logical gate that updates the Pauli frame) runs just before
    the logical measurement.
    """
    pytest.importorskip("pygsti")
    from loqs.backends import ListPhysicalCircuit

    if pack == "steane":
        from loqs.codepacks import codepack_7_1_3_quantinuum2021 as mod

        qubits, name, keys = _STEANE_QUBITS, "Steane", _STEANE_KEYS
        body = [
            ("FT Zero Prep", "L0"),
            ("Adaptive QEC", "L0"),
            ("Adaptive QEC", "L0"),
            ("FT Logical Z Measure", "L0"),
        ]
    else:
        from loqs.codepacks import codepack_5_1_3_quantinuum2022 as mod

        qubits, name, keys = _FIVE_QUBITS, "5Q", _FIVE_KEYS
        body = [
            ("FT Minus Prep", "L0"),
            ("Flagged QEC", "L0"),
            ("FT Logical X Measure", "L0"),
        ]
    if gate is not None:
        body.insert(-1, (gate, "L0"))
    code = mod.create_qec_code(circuit_backend=ListPhysicalCircuit)
    ideal = mod.create_ideal_model(
        qubits, gaterep=StimCircuitGateRep, model_backend=DictNoiseModel
    )
    model = _noisy_model(ideal, 0.01, damped_gate, damping)
    stack = [
        {
            "instruction": "Init State",
            "state": len(qubits),
            "qubit_labels": qubits,
        },
        {
            "instruction": "Init Patch " + name,
            "new_patch_label": "L0",
            "qubits": qubits,
        },
        *body,
    ]
    program = QuantumProgram(
        InstructionStack(stack),
        default_noise_model=model,
        state_type=STIMQuantumState,
        patch_types={name: code},
        default_base_seed=seed,
    )
    return program, qubits, keys


def _codepack_collectors(keys):
    return [{"key": "logical_measurement", "indices": -1}] + [
        {"key": k, "indices": "all", "strip_none_entries": True}
        for k in ["total_rus_count", *keys]
    ]


def _frame_records(history, qubits):
    """A per-shot history's measurement record, frame by frame."""
    bits = []
    for frame in history:
        text = frame.get("applied_stim_circuit_str")
        if text is None:
            continue
        order = _label_order(text, tuple(qubits))
        outcomes = frame.get("measurement_outcomes") or {}
        bits.extend(_shot_record(outcomes, order))
    return np.array(bits, dtype=bool)


def _circuit_instruction(text, labels, name):
    return build_physical_circuit_instruction(
        STIMPhysicalCircuit(
            text, qubit_labels=labels, suppress_tick_warning=True
        ),
        name=name,
    )


def _cultivation_program(kind, seed=None):
    """A vendored cultivation circuit as a multi-instruction program.

    The circuit is cut after the TICK closing each detector round and
    before any gate that reads a `rec` bit, so detectors and feed-forward
    cross instruction boundaries. Returns `(program, source)`.
    """
    path = (
        Path(__file__).parent
        / "fixtures"
        / "cultivation"
        / f"inject_{kind}_d3_p0.001.stim"
    )
    source = stim.Circuit.from_file(str(path))
    stages, cur, closing = [], [], False
    for line in str(source).split("\n"):
        name = line.split("(")[0].split(" ")[0]
        if (
            "rec[" in line
            and name not in ("DETECTOR", "OBSERVABLE_INCLUDE")
            and cur
        ):
            stages.append(cur)
            cur = []
        cur.append(line)
        closing = closing or name == "SHIFT_COORDS"
        if name == "TICK" and closing:
            stages.append(cur)
            cur, closing = [], False
    if cur:
        stages.append(cur)
    labels = list(range(source.num_qubits))
    insts = [
        _circuit_instruction(stim.Circuit("\n".join(s)), labels, f"stage {i}")
        for i, s in enumerate(stages)
    ]
    program = QuantumProgram(
        [
            {
                "instruction": "Init State",
                "state": len(labels),
                "qubit_labels": labels,
            }
        ]
        + [InstructionLabel(i) for i in insts],
        default_noise_model=build_stim_model(source),
        state_type=STIMQuantumState,
        default_base_seed=seed,
    )
    return program, source


@pytest.mark.parametrize("kind", ["bell", "teleport", "unitary"])
class TestCultivation:

    def test_trace_is_exact(self, kind):
        program, source = _cultivation_program(kind)
        compiled = StimEngine().compile(program)

        assert sorted_dem(joined(compiled)) == sorted_dem(source)

    def test_agrees_with_stim(self, kind):
        n = 200_000
        program, source = _cultivation_program(kind, seed=1)
        results = StimEngine().run(program, n)
        det, obs = source.compile_detector_sampler(seed=2).sample(
            n, separate_observables=True
        )
        kept, stim_kept = results["kept"], ~det.any(axis=1)

        assert results["measurements"].shape == (n, source.num_measurements)
        assert results["detectors"].shape == (n, source.num_detectors)
        assert results["observables"].shape == (n, source.num_observables)
        assert_agree((~kept).reshape(-1, 1), (~stim_kept).reshape(-1, 1))
        assert_agree(results["observables"], obs)
        assert_agree(results["observables"][kept], obs[stim_kept])


class TestPassthrough:

    def test_passthrough_trace_is_exact(self):
        p = 0.01
        labels = ["c", "a", "b"]
        first = _circuit_instruction(
            "H a\nCX a b\nTICK\nMPP(0.01) Za*Zb\nX_ERROR(0.02) c\n"
            "DETECTOR rec[-1]\n",
            labels,
            "first",
        )
        second = _circuit_instruction(
            "CX rec[-1] c a b\nM c\nOBSERVABLE_INCLUDE(0) rec[-1]\n",
            labels,
            "second",
        )
        model = build_stim_model(
            stim.Circuit("H 0\nCX 0 1\nM 0\nMPP Z0*Z1\n"),
            after_clifford_depolarization=p,
        )
        program = QuantumProgram(
            [
                {
                    "instruction": "Init State",
                    "state": 3,
                    "qubit_labels": labels,
                },
                InstructionLabel(first),
                InstructionLabel(second),
            ],
            default_noise_model=model,
            state_type=STIMQuantumState,
        )
        text = joined(StimEngine().compile(program))
        expected = stim.Circuit(f"""
            H 1
            DEPOLARIZE1({p}) 1
            CX 1 2
            DEPOLARIZE2({p}) 1 2
            MPP(0.01) Z1*Z2
            X_ERROR(0.02) 0
            DETECTOR rec[-1]
            CX rec[-1] 0
            CX 1 2
            DEPOLARIZE2({p}) 1 2
            M 0
            OBSERVABLE_INCLUDE(0) rec[-1]
            """)
        assert sorted_dem(text) == sorted_dem(expected)

    def test_passthrough_record_matches_stim(self):
        text = (
            "X 0\nMPP Z0*Z1\nCX rec[-1] 1\nMPP !Z0\nM 1 0\n"
            "DETECTOR rec[-1] rec[-2]\n"
        )
        labels = [0, 1]
        reference = stim.Circuit(text)
        model = build_stim_model(reference)
        read = Instruction(
            lambda measurement_outcomes: Frame(
                {
                    "bit": int(measurement_outcomes[0][0]),
                    "count": sum(map(len, measurement_outcomes.values())),
                }
            ),
            name="read",
        )
        program = QuantumProgram(
            [
                {
                    "instruction": "Init State",
                    "state": 2,
                    "qubit_labels": labels,
                },
                InstructionLabel(_circuit_instruction(text, labels, "c")),
                InstructionLabel(read),
            ],
            default_noise_model=model,
            state_type=STIMQuantumState,
        )
        results = StimEngine().run(program, 10, outputs=["bit", "count"])
        want = reference.compile_sampler().sample(1)[0]
        assert np.array_equal(
            np.asarray(results["measurements"]), np.tile(want, (10, 1))
        )
        assert not np.asarray(results["detectors"]).any()
        # Qubit 0 is the record's last bit, after two MPP bits
        assert np.array_equal(np.asarray(results["bit"]), [int(want[-1])] * 10)
        # The outcomes hold the two `M` bits only, never the MPP bits
        assert np.array_equal(np.asarray(results["count"]), [2] * 10)

    @pytest.mark.parametrize(
        "tail",
        [
            "MPP Z0*Z1\n",
            "M 0\nCX rec[-1] 1\n",
            "CX rec[-1] 0\n",
        ],
        ids=["mpp", "rec", "rec-earlier"],
    )
    def test_fast_path_refuses_passthrough(self, tail):
        labels = [0, 1, 2]
        program = _outcome_dependent_program(
            _circuit_instruction(tail, labels, "tail")
        )
        with pytest.raises(NotImplementedError):
            StimEngine().run(program, 4)
