"""Tester for loqs.core.instructions.builders"""

import pytest

from loqs.backends import NumpyStatevectorQuantumState as SVState
from loqs.core import QECCode, QuantumProgram
from loqs.core.frame import Frame
from loqs.core.instructions import builders
from loqs.core.instructions.instruction import Instruction
from loqs.core.instructions.instructionstack import InstructionStack
from loqs.core.recordables import MeasurementOutcomes, PatchLayout, PauliFrame


def _leaf_apply_needing_model(model, patch_label=None):
    """A minimal apply_fn that just records whatever `model` it received."""
    return Frame({"seen_model": model})


class _Widget:
    """Dummy class with required, defaulted, and None-defaulted params."""

    def __init__(self, size, mode="round", finish=None):
        self.size = size
        self.mode = mode
        self.finish = finish


class _Broken:
    """Dummy class with a required param no source can provide."""

    def __init__(self, size, mystery):
        self.size = size
        self.mystery = mystery


class TestObjectBuilderInstruction:

    def _build_program(self, obj_class, label):
        inst = builders.build_object_builder_instruction(
            "thing", obj_class, name="Init Thing"
        )
        return QuantumProgram(
            [label],
            global_instructions={"Init Thing": inst},
            name="object builder test",
        )

    def test_uncollectable_defaulted_params_use_defaults(self):
        # Regression test: constructor params that cannot be collected from
        # any source (label/instruction/patch_data/program/history) must
        # fall back to their constructor defaults. This used to crash with
        # an IndexError from the history[-1] lookup on the empty initial
        # history (or a RuntimeError once history was non-empty)
        program = self._build_program(
            _Widget, {"instruction": "Init Thing", "size": 3}
        )
        results = program.run()
        widget = results.shot_histories[0][-1]["thing"]
        assert widget.size == 3
        assert widget.mode == "round"
        assert widget.finish is None

    def test_uncollectable_required_param_raises(self):
        # A required constructor param that no source provides must still
        # fail loudly (via the object builder's construction error), not
        # silently produce a broken object
        program = self._build_program(
            _Broken, {"instruction": "Init Thing", "size": 3}
        )
        with pytest.raises(ValueError):
            program.run()

    def test_init_state_collects_svstate_options(self):
        # SVState's kraus_sampling/contraction are ordinary
        # positional-or-keyword params with defaults: absent from the label
        # they must default, present in the label kwargs they must apply
        stack = [
            {"instruction": "Init State", "state": 1, "qubit_labels": ["Q0"]}
        ]
        program = QuantumProgram(
            stack, state_type=SVState, name="init state defaults"
        )
        state = program.run().shot_histories[0][-1]["state"]
        assert state.kraus_sampling == "lazy"
        assert state.contraction == "matmul"

        stack = [
            {
                "instruction": "Init State",
                "state": 1,
                "qubit_labels": ["Q0"],
                "kraus_sampling": "choice",
                "contraction": "einsum",
            }
        ]
        program = QuantumProgram(
            stack, state_type=SVState, name="init state overrides"
        )
        state = program.run().shot_histories[0][-1]["state"]
        assert state.kraus_sampling == "choice"
        assert state.contraction == "einsum"


class TestCompositeInstruction:
    """Regression tests for issue #57: a composite instruction must
    forward a per-call kwarg override (e.g. "model") to nested
    instructions that need it, not silently drop it in favor of
    whatever the program/instruction's own default resolution provides.
    """

    def _leaf(self):
        return Instruction(
            apply_fn=_leaf_apply_needing_model, data={}, name="leaf"
        )

    def test_label_kwarg_reaches_nested_instruction(self):
        composite = builders.build_composite_instruction(
            [self._leaf()], name="composite"
        )
        stack = InstructionStack([])
        frame = composite.apply(
            stack=stack,
            instructions=composite.data["instructions"],
            patch_label="L0",
            model="OVERRIDE",
        )
        nested_label = frame["stack"][0]
        assert nested_label["patch_label"] == "L0"
        assert nested_label["model"] == "OVERRIDE"

    @pytest.mark.parametrize(
        "override", [True, False], ids=["override", "default"]
    )
    def test_model_resolution(self, override):
        # A plain object stands in for a noise model: only its identity
        # matters, and QuantumProgram would read a str as a file path.
        default_model, override_model = object(), object()
        composite = builders.build_composite_instruction(
            [self._leaf()], name="H"
        )
        label = (
            {"instruction": "H", "model": override_model} if override else "H"
        )
        program = QuantumProgram(
            [label],
            global_instructions={"H": composite},
            default_noise_model=default_model,
            name="composite model test",
        )
        history = program.run().shot_histories[0]
        expected = override_model if override else default_model
        assert history[-1]["seen_model"] is expected


class TestPatchBuilderAndRemoverInstructions:

    def _code(self):
        return QECCode(
            instructions={},
            template_qubits=["q0"],
            template_data_qubits=["q0"],
        )

    @pytest.mark.parametrize(
        "label,qubits",
        [("L1", ["Q0"]), ("L0", ["Q1"])],
        ids=["overlapping_qubits", "duplicate_label"],
    )
    def test_builder_rejects_conflicting_patch(self, label, qubits):
        code = self._code()
        inst = builders.build_patch_builder_instruction(code)
        patches = PatchLayout({"L0": code.create_patch(["Q0"])})
        with pytest.raises(AssertionError):
            inst.apply(
                new_patch_label=label,
                qubits=qubits,
                qec_code=code,
                patches=patches,
            )

    def test_remover_removes_patch(self):
        code = self._code()
        inst = builders.build_patch_remover_instruction()
        patches = PatchLayout({"L0": code.create_patch(["Q0"])})
        f = inst.apply(del_patch_label="L0", patches=patches)
        assert "L0" not in f["patches"]


class TestRepeatUntilSuccessInstruction:

    @pytest.mark.parametrize(
        "expected,mapped",
        [
            (True, True),
            (MeasurementOutcomes({"Q0": [1]}), {"Q1": [1]}),
        ],
        ids=["bool", "outcomes"],
    )
    def test_map_qubits(self, expected, mapped):
        inst = builders.build_repeat_until_success_instruction(
            instructions=[Instruction(lambda: Frame({}), name="Leaf")],
            rus_key="ok",
            expected=expected,
            name="RUS",
        )
        new = inst.map_qubits({"Q0": "Q1"})
        assert new.data["expected"] == mapped


class TestPauliFrameUpdated:
    """`_pauli_frame_updated` routes each form of update to its
    `PauliFrame` method, on a copied layout."""

    QUBITS = ["D0", "D1", "D2"]

    @pytest.mark.parametrize(
        "update, expected",
        [
            ("H", lambda f: f.update_from_transversal_clifford("H")),
            (
                ["H", "S", "I"],
                lambda f: f.update_from_clifford_conjugation(["H", "S", "I"]),
            ),
            (
                {"I": "I", "X": "Z", "Y": "Y", "Z": "X"},
                lambda f: f.map_frame(
                    {"I": "I", "X": "Z", "Y": "Y", "Z": "X"}
                ),
            ),
            ("reset", lambda f: PauliFrame(TestPauliFrameUpdated.QUBITS)),
        ],
        ids=["transversal", "conjugation", "map", "reset"],
    )
    def test_matches_pauli_frame_method(self, update, expected):
        code = QECCode({}, self.QUBITS, self.QUBITS)
        frame = PauliFrame(self.QUBITS, ["X", "Z", "I"])
        layout = PatchLayout({"L0": code.create_patch(self.QUBITS, frame)})

        new = builders._pauli_frame_updated(layout, "L0", update)

        assert new["L0"].pauli_frame.pauli_frame == expected(frame).pauli_frame
        assert layout["L0"].pauli_frame.pauli_frame == ["X", "Z", "I"]


class TestLookupDecoderInstruction:
    """The lookup decoder reads its syndrome from the history slice its
    priorities name, XORs with the previous raw syndrome stored in the
    same patch's data (so several patches decode independently), applies
    the table's correction to the frame, and reads the mapped qubit.
    """

    @staticmethod
    def _measure(outcome):
        # Report `outcome` on the qubit the decoder should read ("B0") and
        # its opposite on a decoy qubit ("A0") it must not read
        return Frame(
            {
                "measurement_outcomes": MeasurementOutcomes(
                    {"B0": [outcome], "A0": [1 - outcome]}
                )
            }
        )

    def test_decodes_from_named_frame_diffs_and_updates_frame(self):
        decoder = builders.build_lookup_decoder_instruction(
            lookup_table={"0": "II", "1": "XI"},
            # The frame before the latest one: each decode reads the first
            # of the two measurement frames that precede it
            syndrome_labels=[("A0", -2, 0)],
            raw_syndrome_frame_key="raw_syn",
            diff_prev_syndrome=True,
            name="Lookup",
        )
        code = QECCode({"Decode": decoder}, ["D0", "D1", "A0"], ["D0", "D1"])

        def measure(outcome):
            return {"instruction": "Measure", "outcome": outcome}

        # The patch sits on different qubits, so the decoder must be mapped:
        # its "A0" becomes "B0"
        stack = [
            {
                "instruction": "Init Patch 2Q",
                "new_patch_label": "L0",
                "qubits": ["E0", "E1", "B0"],
            },
            measure(1),
            measure(0),
            ("Decode", "L0"),
            measure(1),
            measure(0),
            ("Decode", "L0"),
            measure(0),
            measure(1),
            ("Decode", "L0"),
        ]
        program = QuantumProgram(
            stack,
            global_instructions={"Measure": Instruction(self._measure)},
            patch_types={"2Q": code},
            name="lookup decoder test",
        )
        results = program.run()

        def decoded(key):
            return [
                v
                for v in results.collect_shot_data(key, "all")[0]
                if v is not None
            ]

        # Syndromes read: 1, 1, 0. Diffs against the previous raw syndrome
        # are 1 (none yet), 0, 1; the table maps them to XI, II, XI.
        assert decoded("raw_syn") == [[1], [1], [0]]
        assert decoded("syndrome_diff") == [[1], [0], [1]]
        assert decoded("decoded_error") == ["XI", "II", "XI"]
        # Corrections multiply into the frame: XI, XI * II, XI * XI
        assert decoded("new_pauli_frame") == ["XI", "XI", "II"]

    def test_two_patches_diff_against_own_previous_syndrome(self):
        decoder = builders.build_lookup_decoder_instruction(
            lookup_table={"0": "II", "1": "XI"},
            syndrome_labels=[("A0", -1, 0)],
            raw_syndrome_frame_key="raw_syn",
            diff_prev_syndrome=True,
            name="Lookup",
        )
        code = QECCode({"Decode": decoder}, ["D0", "D1", "A0"], ["D0", "D1"])

        def measure_both(b, c):
            return Frame(
                {
                    "measurement_outcomes": MeasurementOutcomes(
                        {"B0": [b], "C0": [c]}
                    )
                }
            )

        def measure(b, c):
            return {"instruction": "Measure", "b": b, "c": c}

        stack = [
            {
                "instruction": "Init Patch 2Q",
                "new_patch_label": "L0",
                "qubits": ["E0", "E1", "B0"],
            },
            {
                "instruction": "Init Patch 2Q",
                "new_patch_label": "L1",
                "qubits": ["F0", "F1", "C0"],
            },
        ]
        for b, c in [(1, 0), (1, 1), (0, 1)]:
            stack += [
                measure(b, c),
                ("Decode", "L0"),
                measure(b, c),
                ("Decode", "L1"),
            ]
        program = QuantumProgram(
            stack,
            global_instructions={"Measure": Instruction(measure_both)},
            patch_types={"2Q": code},
            name="two patch lookup decoder test",
        )
        results = program.run()

        def decoded(key):
            return [
                v
                for v in results.collect_shot_data(key, "all")[0]
                if v is not None
            ]

        # L0 reads 1, 1, 0 and L1 reads 0, 1, 1, interleaved; each diffs
        # against its own previous syndrome only
        assert decoded("raw_syn") == [[1], [0], [1], [1], [0], [1]]
        assert decoded("syndrome_diff") == [[1], [0], [0], [1], [1], [0]]
        assert decoded("decoded_error") == ["XI", "II", "II", "XI", "XI", "II"]
        assert decoded("new_pauli_frame") == [
            "XI",
            "II",
            "XI",
            "XI",
            "II",
            "XI",
        ]
        patches = decoded("patches")[-1]
        assert dict(patches["L0"].data) == {
            "raw_syn": [0],
            "raw_syn_diff": [1],
        }
        assert dict(patches["L1"].data) == {
            "raw_syn": [1],
            "raw_syn_diff": [0],
        }
        # Frame 3 (L0's first decode) keeps its data after later decodes
        first = results.collect_shot_data("patches", "all")[0][3]
        assert dict(first["L0"].data) == {"raw_syn": [1], "raw_syn_diff": [1]}
        assert dict(first["L1"].data) == {}

    def test_non_diffing_decoder_stores_raw_syndrome_for_diffing_one(self):
        def decoder(diff):
            return builders.build_lookup_decoder_instruction(
                lookup_table={"0": "I", "1": "X"},
                syndrome_labels=[("A0", -1, 0)],
                raw_syndrome_frame_key="raw_syn",
                diff_prev_syndrome=diff,
            )

        code = QECCode({}, ["Q0", "A0"], ["Q0"])
        patches = PatchLayout({"L0": code.create_patch(["Q0", "A0"])})
        outcomes = MeasurementOutcomes({"A0": [1]})
        for diff in (False, True):
            inst = decoder(diff)
            frame = inst.apply(
                patch_label="L0",
                lookup_table=inst.data["lookup_table"],
                syndrome_labels=inst.data["syndrome_labels"],
                raw_syndrome_frame_key="raw_syn",
                diff_prev_syndrome=diff,
                patches=patches,
                syndrome_outcomes=outcomes,
            )
            patches = frame["patches"]
        # The diffing decoder diffs against the non-diffing one's syndrome
        assert frame["syndrome_diff"] == [0]
        assert dict(patches["L0"].data) == {
            "raw_syn": [1],
            "raw_syn_diff": [0],
        }


class TestErrorInjectionAcrossCircuitBackends:
    """An injected X lands on the same layer and qubit for List, PyGSTi
    and STIM circuits, checked against Pauli propagation through
    H(Q0); CNOT(Q0, Q1) with idle on Q2; measure all.
    """

    QUBITS = ["Q0", "Q1", "Q2"]

    @classmethod
    def _circuit(cls, kind):
        from loqs.backends import ListPhysicalCircuit, PyGSTiPhysicalCircuit
        from loqs.backends.circuit.stimcircuit import STIMPhysicalCircuit

        layers = [
            [("Gh", ("Q0",))],
            [("Gcnot", ("Q0", "Q1")), ("Gi", ("Q2",))],
            [("Imrz", (q,)) for q in cls.QUBITS],
        ]
        list_circuit = ListPhysicalCircuit(layers, cls.QUBITS)
        if kind == "list":
            return list_circuit
        if kind == "pygsti":
            pytest.importorskip("pygsti")
            return PyGSTiPhysicalCircuit(list_circuit)
        return STIMPhysicalCircuit(
            "H 0\nTICK\nCX 0 1\nI 2\nTICK\nM 0 1 2\nTICK", cls.QUBITS
        )

    @classmethod
    def _model(cls, kind):
        from loqs.backends import DictNoiseModel
        from loqs.backends.reps import (
            StimCircuitGateRep,
            ZBasisProjectionInstrumentRep,
        )

        if kind == "stim":
            gates = {"H": "H 0", "CX": "CX 0 1", "I": "I 0", "X": "X 0"}
            insts = {"M": ZBasisProjectionInstrumentRep(None, True, ("Q0",))}
        else:
            gates = {("Gh", (q,)): "H 0" for q in cls.QUBITS}
            gates.update({("Gi", (q,)): "I 0" for q in cls.QUBITS})
            gates.update({("X", (q,)): "X 0" for q in cls.QUBITS})
            gates[("Gcnot", ("Q0", "Q1"))] = "CX 0 1"
            insts = {
                ("Imrz", (q,)): ZBasisProjectionInstrumentRep(None, True, (q,))
                for q in cls.QUBITS
            }
        return DictNoiseModel(
            gates,
            insts,
            gatereps=[StimCircuitGateRep],
            instreps=[ZBasisProjectionInstrumentRep],
        )

    # (injections as (layer, pauli, qubit index), expected Q0^Q1, expected Q2)
    # The Bell pair's own outcomes are random, but Q0^Q1 is 0 without errors.
    CASES = {
        "none": ([], 0, 0),
        "idle_qubit_before_all": ([(0, "X", 2)], 0, 1),
        # X on the control before the CNOT copies onto the target
        "control_before_cnot": ([(1, "X", 0)], 0, 0),
        "control_after_cnot": ([(2, "X", 0)], 1, 0),
        "target_after_cnot": ([(2, "X", 1)], 1, 0),
        "target_before_all": ([(0, "X", 1)], 1, 0),
    }

    @pytest.mark.parametrize("kind", ["list", "pygsti", "stim"])
    @pytest.mark.parametrize("case", list(CASES))
    def test_injection_flips_where_pauli_propagation_predicts(
        self, kind, case
    ):
        pytest.importorskip("stim")
        from loqs.backends import STIMQuantumState

        injections, parity, idle_bit = self.CASES[case]
        circuit = self._circuit(kind)
        inst = builders.build_physical_circuit_instruction(circuit=circuit)
        for seed in range(4):
            frame = inst.apply(
                model=self._model(kind),
                circuit=circuit,
                state=STIMQuantumState(3, self.QUBITS, seed=seed),
                inplace=True,
                error_injections=injections,
                pauli_frame_update=None,
                patch_label="L0",
                patches=PatchLayout(),
            )
            mo = frame["measurement_outcomes"]
            assert mo["Q0"][0] ^ mo["Q1"][0] == parity
            assert mo["Q2"][0] == idle_bit


class TestPhysicalCircuitInstructionSTIM:
    """Regression tests for STIM-backend `build_physical_circuit_instruction`
    bugs, including frame recording, error injection alignment, and qubit
    label mapping.
    """

    @pytest.mark.parametrize("inplace", [True, False])
    def test_applied_stim_circuit_str_is_populated(self, inplace):
        pytest.importorskip("stim")
        from loqs.backends import STIMQuantumState, DictNoiseModel
        from loqs.backends.circuit.stimcircuit import STIMPhysicalCircuit
        from loqs.backends.reps import StimCircuitGateRep

        circuit = STIMPhysicalCircuit("H 0\nTICK", ["Q0"])
        model = DictNoiseModel({"H": "H 0"}, {}, gatereps=[StimCircuitGateRep])
        state = STIMQuantumState(1, ["Q0"])

        inst = builders.build_physical_circuit_instruction(
            circuit=circuit, name="PhysCirc STIM"
        )
        frame = inst.apply(
            model=model,
            circuit=circuit,
            state=state,
            inplace=inplace,
            error_injections=None,
            pauli_frame_update=None,
            patch_label="L0",
            patches=PatchLayout(),
        )

        applied_str = frame["applied_stim_circuit_str"]
        assert applied_str == str(frame["state"].latest_applied_circuit)
        assert "H 0" in applied_str

    def test_circuit_instruction_runs_without_patch_layout(self):
        pytest.importorskip("stim")
        from loqs.backends import STIMQuantumState, DictNoiseModel
        from loqs.backends.circuit.stimcircuit import STIMPhysicalCircuit
        from loqs.backends.reps import (
            StimCircuitGateRep,
            StimCircuitInstrumentRep,
        )

        circuit = STIMPhysicalCircuit("X 0\nM 0", ["Q0"])
        model = DictNoiseModel(
            {"X": StimCircuitGateRep("X 0", ())},
            {"M": StimCircuitInstrumentRep("M 0", ())},
            gatereps=[StimCircuitGateRep],
            instreps=[StimCircuitInstrumentRep],
        )
        inst = builders.build_physical_circuit_instruction(
            circuit=circuit, name="Run"
        )
        program = QuantumProgram(
            [{"instruction": "Init State", "state": 1, "qubit_labels": ["Q0"]}]
            + [{"instruction": "Run"}],
            global_instructions={"Run": inst},
            default_noise_model=model,
            state_type=STIMQuantumState,
            name="bare circuit",
        )
        results = program.run(num_shots=1)
        mo = results.collect_shot_data("measurement_outcomes", -1)
        assert mo[0]["Q0"] == [1]

    def test_error_injection_targets_correct_qubit_with_non_positional_labels(
        self,
    ):
        """Regression test for a bug where the STIM error-injection padding
        string interpolated raw positional indices instead of the qubits'
        own labels. When a label happens to collide with an unrelated
        qubit's own positional index (e.g. `qubit_labels = ["2", "0", "1"]`),
        that collision silently remapped the injected error onto the wrong
        physical qubit.
        """
        pytest.importorskip("stim")
        from loqs.backends import STIMQuantumState, DictNoiseModel
        from loqs.backends.circuit.stimcircuit import STIMPhysicalCircuit
        from loqs.backends.reps import (
            StimCircuitGateRep,
            ZBasisProjectionInstrumentRep,
        )

        # Labels are small integers (as strings) that do NOT match their
        # own position: label "2" is at position 0, "0" is at position 1,
        # and "1" is at position 2.
        qubits = ["2", "0", "1"]
        circuit = STIMPhysicalCircuit("M 2 0 1\nTICK", qubits)
        inst_dict = {"M": ZBasisProjectionInstrumentRep(None, True, ("2",))}
        model = DictNoiseModel(
            {"X": "X 0"},
            inst_dict,
            gatereps=[StimCircuitGateRep],
            instreps=[ZBasisProjectionInstrumentRep],
        )
        state = STIMQuantumState(3, qubits)

        inst = builders.build_physical_circuit_instruction(
            circuit=circuit, name="PhysCirc STIM"
        )
        # Inject an "X" error at position index 1, which is qubit label
        # "0" -- with the raw-index bug, the padding string's own digit
        # tokens collide with unrelated labels, silently remapping this
        # error onto qubit "1" instead.
        frame = inst.apply(
            model=model,
            circuit=circuit,
            state=state,
            inplace=True,
            error_injections=[(0, "X", 1)],
            pauli_frame_update=None,
            patch_label="L0",
            patches=PatchLayout(),
        )

        outcomes = frame["measurement_outcomes"]
        assert outcomes["0"] == [1]
        assert outcomes["1"] == [0]
        assert outcomes["2"] == [0]


class TestBuildersLeaveGivenLayoutUnchanged:
    """Frames share an unchanged layout, so builders must copy it."""

    @staticmethod
    def _code():
        return QECCode(
            instructions={},
            template_qubits=["q0"],
            template_data_qubits=["q0"],
        )

    def test_builder_remover_and_permute_copy_layout(self):
        code = self._code()
        original = PatchLayout({"L0": code.create_patch(["Q0"])})

        built = builders.build_patch_builder_instruction(code).apply(
            new_patch_label="L1",
            qubits=["Q1"],
            qec_code=code,
            patches=original,
        )["patches"]
        assert sorted(original.keys()) == ["L0"]
        assert sorted(built.keys()) == ["L0", "L1"]

        removed = builders.build_patch_remover_instruction().apply(
            del_patch_label="L0", patches=built
        )["patches"]
        assert sorted(built.keys()) == ["L0", "L1"]
        assert sorted(removed.keys()) == ["L1"]

        mapping = {"Q0": "Q2"}
        permuted = builders.build_patch_permute_instruction(mapping).apply(
            patch_label="L0", mapping=mapping, patches=built
        )["patches"]
        assert built["L0"].qubits == ["Q0"]
        assert permuted["L0"].qubits == ["Q2"]
