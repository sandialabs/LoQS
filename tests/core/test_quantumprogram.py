"""Tester for loqs.core.quantumprogram"""

import warnings

import pytest
from concurrent.futures import ThreadPoolExecutor
from numpy.random import SeedSequence
from pathlib import Path

# TODO: Rework to run with native backend only if failure to import
quantumsim = pytest.importorskip("quantumsim")
stim = pytest.importorskip("stim")

from loqs.backends import QSimQuantumState, STIMQuantumState
from loqs.backends.state import BaseQuantumState
from loqs.core.instructions import builders
from loqs.core import Instruction, QuantumProgram
from loqs.core.frame import Frame
from loqs.core.historyresults import HistoryResults
from loqs.internal.checkpointstore import (
    SHOT_LAYOUT,
    CheckpointReadError,
    CheckpointStore,
)
from loqs.internal.seeding import child_seed_sequence, seed_sequence_to_dict
from loqs.internal.serializable import Serializable
from loqs.core.history import History
from loqs.codepacks import codepack_trivial_counter as trivial_codepack
from tests.tools._shared_checkpoint_test_helpers import (
    RECORD_SEED,
    InlineExecutor,
    inline_execution_patches,
    seeded_stack,
    shot_seed,
)


def _counters(num_shots, root=0):
    """The counters of `_build_seeded_counter_program` for shots
    `0..num_shots-1`: each shot's instruction seed plus one."""
    return [shot_seed(i, root, call=1) + 1 for i in range(num_shots)]


def _init_counter_from_seed(initial_value):
    """Apply function seeding a counter from the shot's own seed, so a
    shot's result can be tied back to its originating shot index."""
    return Frame({"counter": initial_value})


# A global instruction whose "initial_value" is sourced from the shot's
# own seed, so each shot's result depends on its own index.
_SEED_COUNTER_INSTRUCTION = Instruction(
    _init_counter_from_seed,
    param_priorities={"initial_value": ["program"]},
    param_aliases={"initial_value": "seed"},
    name="Initialize counter from shot seed",
)


def _build_seeded_counter_program(
    state_type=None, name="seeded counter", default_base_seed=0
):
    """A program whose shot `i` ends with
    `counter == shot_seed(i, 0, call=1) + 1`. With a `state_type`, the
    program also initializes that state."""
    trivial_code = trivial_codepack.create_qec_code()
    qubits = ["Q0"]
    stack = [
        {
            "instruction": "Init Patch Trivial",
            "new_patch_label": "L0",
            "qubits": qubits,
        },
        {"instruction": "Init Counter From Seed"},
        {
            "instruction": "Increment",
            "patch_label": "L0",
            "increment_by": 1,
        },
    ]
    kwargs = {}
    if state_type is not None:
        stack.insert(
            0,
            {
                "instruction": "Init State",
                "state": len(qubits),
                "qubit_labels": qubits,
            },
        )
        kwargs["state_type"] = state_type
    return QuantumProgram(
        stack,
        default_noise_model=trivial_codepack.create_ideal_model(qubits),
        patch_types={"Trivial": trivial_code},
        global_instructions={
            "Init Counter From Seed": _SEED_COUNTER_INSTRUCTION
        },
        default_base_seed=default_base_seed,
        name=name,
        **kwargs,
    )


def _build_state_program(
    name, state_type=QSimQuantumState, increments=None, **kwargs
):
    """A program that initializes a state and a patch. With `increments`
    (a sequence, possibly empty) it also initializes a counter and
    increments it by each value."""
    trivial_code = trivial_codepack.create_qec_code()
    qubits = ["Q0"]
    stack = [
        {
            "instruction": "Init State",
            "state": len(qubits),
            "qubit_labels": qubits,
        },
        {
            "instruction": "Init Patch Trivial",
            "new_patch_label": "L0",
            "qubits": qubits,
        },
    ]
    if increments is not None:
        stack.append(
            {
                "instruction": "Init Counter",
                "patch_label": "L0",
                "initial_value": 0,
            }
        )
        for increment_by in increments:
            stack.append(
                {
                    "instruction": "Increment",
                    "patch_label": "L0",
                    "increment_by": increment_by,
                }
            )
    return QuantumProgram(
        stack,
        default_noise_model=trivial_codepack.create_ideal_model(qubits),
        state_type=state_type,
        patch_types={"Trivial": trivial_code},
        name=name,
        **kwargs,
    )


def _assert_wall_clock_times(results, num_shots):
    assert set(results.shot_wall_clock_times) == set(range(num_shots))
    for value in results.shot_wall_clock_times.values():
        assert isinstance(value, float)
        assert value > 0


def _spy_run_shot(monkeypatch, crash_after=None):
    """Record the shot indices `QuantumProgram._run_shot` computes. With
    `crash_after`, the shot after that many computed ones raises."""
    calls = []
    original = QuantumProgram._run_shot

    def spy(self, max_frame_limit, root, shot_index):
        calls.append(shot_index)
        if crash_after is not None and len(calls) > crash_after:
            raise RuntimeError("Simulated crash")
        return original(self, max_frame_limit, root, shot_index)

    monkeypatch.setattr(QuantumProgram, "_run_shot", spy)
    return calls


def _forbid_shot_history_decode(monkeypatch):
    """Make decoding a `History` that holds frames raise. The parent
    program's own (empty) histories may still decode."""
    real_decode = Serializable.decode

    def decode(*args, **kwargs):
        value = real_decode(*args, **kwargs)
        if isinstance(value, History) and len(value) > 0:
            raise AssertionError("a shot History was decoded")
        return value

    monkeypatch.setattr(Serializable, "decode", staticmethod(decode))


@pytest.fixture
def inline_patches():
    with inline_execution_patches():
        yield


class TestQuantumProgram:

    # TODO: This is currently only an integrated test depending on a codepack
    # Make actual unit tests, and probably convert this to a codepack test

    # Note that tests will be labeled state-model-circuit with this stacking
    @pytest.mark.parametrize(
        "state_backend", [QSimQuantumState, STIMQuantumState]
    )
    def test_integrated(self, state_backend):
        program = _build_state_program(
            "Trivial counter test",
            state_type=state_backend,
            increments=(1, 2),
        )

        program_results = program.run()
        assert type(program_results) is HistoryResults

        assert len(program_results.shot_histories) == 1
        assert len(program_results.shot_histories[0]) > 0

    def test_explicit_frame_limit_stops_run(self):
        program = _build_state_program("Long", increments=(1,) * 120)
        with pytest.warns(UserWarning):
            results = program.run(max_frame_limit=5)
        assert (
            len(results.shot_histories[0]) == len(program.initial_history) + 5
        )

    @pytest.mark.parametrize(
        "make_initial",
        [
            lambda frames: History(frames),
            lambda frames: History(
                frames,
                expiring_keys=["model"],
                propagating_keys=["state", "patches", "x"],
                no_serialize_keys=["x"],
            ),
            lambda frames: History(
                History(frames, expiring_keys=["model"]),
                expiring_keys=["model", "state"],
            ),
        ],
        ids=["default_keys", "model_keys", "copied_with_state"],
    )
    def test_history_initial_history_expires_initial_state(self, make_initial):
        frames = [
            Frame({"state": QSimQuantumState(1, ["Q0"])}),
            Frame({"x": 1}),
        ]
        initial = make_initial(frames)
        program = _build_state_program(
            "History initial history", initial_history=initial
        )
        # The rebuild keeps the caller's own keys
        kept = program.initial_history
        assert kept.expiring_keys == initial.expiring_keys | {"state"}
        assert (kept.propagating_keys, kept.no_serialize_keys) == (
            initial.propagating_keys,
            initial.no_serialize_keys,
        )

        results = program.run()

        shot_history = results.shot_histories[0]
        for idx in (0, 1):
            with pytest.warns(UserWarning):
                shot_history[idx]["state"]
        # The run leaves the caller's initial history untouched
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            initial[-1]["state"]

    @pytest.mark.parametrize("format", ["json", "hdf5"])
    def test_program_serialization_parameterized(self, format, make_temp_path):
        root = child_seed_sequence(SeedSequence(), 3)
        program = _build_state_program(
            "Trivial counter test", increments=(1,), default_base_seed=root
        )
        stack_length = len(program.instruction_stack)
        patch_type_count = len(program.patch_types)

        # Sanity check: program can run
        new_program = QuantumProgram.from_quantum_program(program)
        assert len(new_program.run().shot_histories) == 1

        with make_temp_path(suffix=f".{format}") as tempf_path:
            program.write(tempf_path)
            loaded_program = QuantumProgram.read(tempf_path)
            assert isinstance(loaded_program, QuantumProgram)

            assert len(loaded_program.run().shot_histories) == 1
            assert loaded_program.name == "Trivial counter test"
            assert seed_sequence_to_dict(
                loaded_program.default_base_seed
            ) == seed_sequence_to_dict(root)
            assert len(loaded_program.instruction_stack) == stack_length
            assert loaded_program.state_type == QSimQuantumState
            assert loaded_program.patch_types is not None
            assert len(loaded_program.patch_types) == patch_type_count

        with make_temp_path(suffix=f".{format}") as f_path:
            loaded_program.write(f_path)
            loaded_program2 = QuantumProgram.read(f_path)
            assert isinstance(loaded_program2, QuantumProgram)

            assert len(loaded_program2.run().shot_histories) == 1
            assert loaded_program2.name == "Trivial counter test"
            assert len(loaded_program2.instruction_stack) == stack_length

            # Only 1 shot is requested by default, so asking for 2 changes it
            assert len(loaded_program2.run(num_shots=2).shot_histories) == 2


class TestExecutorParallelism:
    """`QuantumProgram.run(shot_executor=...)` dispatch. The loky test is
    the process-boundary path; the batch-count test runs in-process."""

    def test_loky_executor_matches_serial_shot_outcomes(self):
        # Counters are seeded per shot index, so matching the serial run
        # also checks indices; the STIM state must survive the trip back.
        loky = pytest.importorskip("loky")

        num_shots = 4
        serial_results = _build_seeded_counter_program(
            state_type=STIMQuantumState
        ).run(num_shots=num_shots, verbose=False)

        executor = loky.get_reusable_executor(max_workers=2)
        parallel_results = _build_seeded_counter_program(
            state_type=STIMQuantumState
        ).run(num_shots=num_shots, shot_executor=executor, verbose=False)

        serial_counters = {
            i: h[-1]["counter"]
            for i, h in serial_results.shot_histories.items()
        }
        parallel_counters = {
            i: h[-1]["counter"]
            for i, h in parallel_results.shot_histories.items()
        }
        assert parallel_counters == serial_counters
        assert set(parallel_results.shot_histories) == set(range(num_shots))
        for history in parallel_results.shot_histories.values():
            assert isinstance(history[-1]["state"], STIMQuantumState)
        _assert_wall_clock_times(parallel_results, num_shots)

    @pytest.mark.usefixtures("inline_patches")
    def test_n_shot_batches_auto_default_dispatches_correct_batch_count(
        self, tmp_path
    ):
        # num_shots=25 with n_shot_batches=None auto-defaults to
        # ceil(25 / 20) = 2 batches, and run() submits that many.
        executor = InlineExecutor()
        _build_seeded_counter_program().run(
            num_shots=25,
            shot_executor=executor,
            n_shot_batches=None,
            checkpoint=True,
            checkpoint_dir=tmp_path / "checkpoint",
            checkpoint_batch_size=None,
            verbose=False,
        )

        assert executor.submit_count == 2

    @pytest.mark.usefixtures("inline_patches")
    @pytest.mark.parametrize(
        "checkpoint",
        [True, False],
        ids=["checkpointed", "not_checkpointed"],
    )
    def test_thread_executor_refused_only_when_checkpointing(
        self, tmp_path, checkpoint
    ):
        run_kwargs = {"num_shots": 4, "verbose": False}
        if checkpoint:
            run_kwargs["checkpoint"] = True
            run_kwargs["checkpoint_dir"] = tmp_path / "ckpt"
        with ThreadPoolExecutor(max_workers=1) as pool:
            program = _build_seeded_counter_program()
            if checkpoint:
                with pytest.raises(ValueError):
                    program.run(shot_executor=pool, **run_kwargs)
                assert not (tmp_path / "ckpt").exists()
            else:
                results = program.run(shot_executor=pool, **run_kwargs)
                assert len(results.shot_histories) == 4


class TestRootSeed:
    """The run's root seed: its precedence, and replay from the record."""

    @pytest.mark.parametrize(
        "base, state_seed, expected",
        [
            pytest.param(5, 9, 5, id="base_seed_wins"),
            pytest.param(None, 9, 9, id="seeded_state"),
            pytest.param(None, None, None, id="unseeded_state"),
        ],
    )
    def test_root_seed_precedence(self, base, state_seed, expected):
        state = QSimQuantumState(1, ["Q0"], seed=state_seed)
        program = _build_state_program(
            "Root precedence",
            initial_history=History([Frame({"state": state})]),
            default_base_seed=base,
        )
        roots = [
            seed_sequence_to_dict(program.run(verbose=False).root_seed)
            for _ in range(2)
        ]
        if expected is None:
            assert roots[0] != roots[1]
        else:
            assert roots == [seed_sequence_to_dict(SeedSequence(expected))] * 2

    def test_init_state_run_draws_a_new_root_each_time(self):
        program = _build_state_program("Root of Init State")
        roots = [
            seed_sequence_to_dict(program.run(verbose=False).root_seed)
            for _ in range(2)
        ]
        assert roots[0] != roots[1]

    def test_replay_from_recorded_root(self):
        num_shots = 4
        first = _build_seeded_counter_program(default_base_seed=None).run(
            num_shots=num_shots, verbose=False
        )
        assert first.root_seed is not None
        replay = _build_seeded_counter_program(
            default_base_seed=first.root_seed
        ).run(num_shots=num_shots, verbose=False)

        expected = _counters(num_shots, first.root_seed)
        assert first.collect_shot_data("counter", -1) == expected
        assert replay.collect_shot_data("counter", -1) == expected

    def test_each_instruction_call_gets_its_own_seed(self):
        program = QuantumProgram(
            seeded_stack(0.5) * 2,
            global_instructions={"Record Seed": RECORD_SEED},
        )
        results = program.run(num_shots=2, verbose=False)
        assert results.root_seed is not None
        for i, history in results.shot_histories.items():
            seeds = [frame["seed"] for frame in history]
            assert seeds[0] != seeds[1]
            assert seeds == [
                shot_seed(i, results.root_seed, call=k) for k in (0, 1)
            ]

    @pytest.mark.parametrize(
        "path, base",
        [
            pytest.param("init_state", None, id="init_state-unseeded"),
            pytest.param("init_state", 5, id="init_state-seeded"),
            pytest.param("history_state", None, id="history_state-unseeded"),
            pytest.param("history_state", 5, id="history_state-seeded"),
        ],
    )
    def test_chained_state_seeds_only_from_a_seeded_run(self, path, base):
        if path == "init_state":
            first = _build_state_program("A", default_base_seed=base)
        else:
            first = _build_state_program(
                "A",
                initial_history=History(
                    [Frame({"state": QSimQuantumState(1, ["Q0"])})]
                ),
                default_base_seed=base,
            )
            # Without "Init State", the state that comes out is the reset
            # initial-History state.
            first = QuantumProgram.from_quantum_program(
                first, list(first.instruction_stack)[1:]
            )
        state = first.run(num_shots=1, verbose=False).shot_histories[0][-1][
            "state"
        ]
        second = _build_state_program(
            "B", initial_history=History([Frame({"state": state})])
        )
        roots = [
            seed_sequence_to_dict(second.run(verbose=False).root_seed)
            for _ in range(2)
        ]
        assert (roots[0] == roots[1]) == (base is not None)


class TestShotWallClockTimes:
    def test_populates_shot_wall_clock_times(self):
        num_shots = 4
        results = _build_seeded_counter_program().run(
            num_shots=num_shots, verbose=False
        )
        _assert_wall_clock_times(results, num_shots)


class TestProgressCallback:
    """`QuantumProgram.run(progress_callback=...)` reports absolute shot
    counts on every dispatch path. Runs use `verbose=False`, where a
    disabled tqdm bar's own counter stays at 0."""

    @pytest.mark.usefixtures("inline_patches")
    @pytest.mark.parametrize(
        "parallel, checkpointed",
        [(False, False), (True, True)],
        ids=["serial_no_checkpoint", "executor_checkpointed"],
    )
    def test_reports_absolute_counts(self, tmp_path, parallel, checkpointed):
        num_shots = 6
        calls = []
        run_kwargs = {
            "num_shots": num_shots,
            "verbose": False,
            "progress_callback": lambda done, total: calls.append(
                (done, total)
            ),
        }
        if checkpointed:
            run_kwargs["checkpoint"] = True
            run_kwargs["checkpoint_dir"] = tmp_path / "checkpoints"
            run_kwargs["checkpoint_batch_size"] = 2
        if parallel:
            run_kwargs["shot_executor"] = InlineExecutor()

        _build_seeded_counter_program().run(**run_kwargs)

        assert calls
        assert calls[0] == (0, num_shots)
        assert calls[-1] == (num_shots, num_shots)
        done_counts = [done for done, _ in calls]
        assert done_counts == sorted(done_counts)
        assert all(total == num_shots for _, total in calls)
        # More than the initial and final calls: intermediate advances fire.
        assert len(calls) > 2


class TestResolveInstructionLegacyNameHint:
    """`_resolve_instruction` on an unknown global instruction, called
    against a minimal duck-typed `self` (only `global_instructions` is
    read on the global-lookup branch)."""

    def test_global_instruction_not_found_raises(self):
        from types import SimpleNamespace

        from loqs.core.instructions import InstructionLabel

        fake_self = SimpleNamespace(global_instructions={})
        label = InstructionLabel("SomeOtherName")
        with pytest.raises(RuntimeError):
            QuantumProgram._resolve_instruction(fake_self, label, frame={})

    def test_run_with_checkpoint_dir_does_not_create_default_checkpoints(
        self, monkeypatch, tmp_path
    ):
        """Regression test: run(..., checkpoint_dir=...) should not create a
        ./checkpoints directory relative to cwd -- only the explicit
        checkpoint_dir should be used."""
        monkeypatch.chdir(tmp_path)
        program = _build_state_program("Checkpoint dir test", increments=())
        checkpoint_dir = tmp_path / "my_checkpoints"

        program.run(
            num_shots=2,
            checkpoint=True,
            checkpoint_batch_size=1,
            checkpoint_dir=checkpoint_dir,
        )

        assert checkpoint_dir.exists()
        assert (checkpoint_dir / "results.h5").exists()
        assert not Path("./checkpoints").exists()


class TestResumeFromCheckpoint:
    """Test resume-from-checkpoint functionality."""

    @pytest.mark.parametrize(
        "first_batch, resume_batch",
        [(2, 2), (1, 2)],
        ids=["same_batch_size", "batch_size_change"],
    )
    def test_resume_after_crash(
        self,
        monkeypatch,
        tmp_path,
        first_batch,
        resume_batch,
    ):
        program = _build_seeded_counter_program()
        checkpoint_dir = tmp_path / "checkpoints"

        # First run: crash after 2 of 4 shots
        _spy_run_shot(monkeypatch, crash_after=2)
        with pytest.raises(RuntimeError):
            program.run(
                num_shots=4,
                checkpoint=True,
                checkpoint_batch_size=first_batch,
                checkpoint_dir=checkpoint_dir,
                verbose=False,
            )
        monkeypatch.undo()
        assert (checkpoint_dir / "results.h5").exists()

        # Resume: only the 2 missing shots are recomputed
        calls = _spy_run_shot(monkeypatch)
        results = program.run(
            num_shots=4,
            checkpoint=True,
            resume=True,
            checkpoint_batch_size=resume_batch,
            checkpoint_dir=checkpoint_dir,
            verbose=False,
        )
        monkeypatch.undo()

        assert len(calls) == 2
        _assert_wall_clock_times(results, 4)
        assert results.collect_shot_data("counter", -1) == _counters(4)

    @pytest.mark.parametrize(
        "run_kwargs",
        [{"num_shots": 6}, {"num_shots": 4, "max_frame_limit": None}],
        ids=["num_shots", "max_frame_limit"],
    )
    def test_resume_config_mismatch_raises(self, tmp_path, run_kwargs):
        program = _build_state_program("Mismatch test", increments=())
        checkpoint_dir = tmp_path / "checkpoints"
        program.run(
            num_shots=4,
            max_frame_limit=100,
            checkpoint=True,
            checkpoint_batch_size=2,
            checkpoint_dir=checkpoint_dir,
        )

        resume_kwargs = {"max_frame_limit": 100, **run_kwargs}
        with pytest.raises(ValueError):
            program.run(
                checkpoint=True,
                resume=True,
                checkpoint_batch_size=2,
                checkpoint_dir=checkpoint_dir,
                **resume_kwargs,
            )

    def test_no_content_in_checkpoint_dir_raises_file_exists_error_fresh_run(
        self, tmp_path
    ):
        """A fresh run (resume=False) hits the foreign-content check before
        the resume flag is read."""
        program = _build_state_program("Invalid checkpoint test")
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()
        (checkpoint_dir / "unrelated.txt").write_text("some content")

        with pytest.raises(FileExistsError):
            program.run(
                num_shots=2,
                checkpoint=True,
                resume=False,
                checkpoint_batch_size=1,
                checkpoint_dir=checkpoint_dir,
            )

    @pytest.mark.usefixtures("inline_patches")
    def test_resume_with_executor_and_non_contiguous_gaps(
        self, monkeypatch, tmp_path
    ):
        """Resume with an executor: stage non-contiguous done-shot gaps,
        verify only missing shots are computed, and consolidation occurs."""
        program = _build_seeded_counter_program()
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Create results.h5 with program config (must match run() defaults)
        HistoryResults(
            name="Config snapshot",
            parent_program=program,
            num_shots=6,
            max_frame_limit=100,
            checkpoint_enabled=True,
            checkpoint_dir=checkpoint_dir,
            root_seed=0,
        )

        # Stage a partial checkpoint: shots {0,1} and {4,5} done, {2,3}
        # missing (checkpoint_batch_size=2, num_shots=6)
        for shot_idx in [0, 1, 4, 5]:
            results_worker = HistoryResults(name=f"Worker {shot_idx}")
            history = History()
            history.append(
                Frame({"counter": shot_seed(shot_idx, 0, call=1) + 1})
            )
            results_worker.add_shot(shot_idx, history, wall_clock_time=0.05)
            results_worker.checkpoint(
                checkpoint_dir=checkpoint_dir, worker_id=f"w{shot_idx}"
            )

        # n_shot_batches=3 derives checkpoint_batch_size=ceil(6/3)=2
        calls = _spy_run_shot(monkeypatch)
        results = program.run(
            num_shots=6,
            max_frame_limit=100,
            checkpoint=True,
            resume=True,
            n_shot_batches=3,
            checkpoint_dir=checkpoint_dir,
            shot_executor=InlineExecutor(),
            verbose=False,
        )

        assert sorted(calls) == [2, 3]
        assert results.collect_shot_data("counter", -1) == _counters(6)

        # Worker files were cleaned up and results.h5 consolidated
        leftovers = CheckpointStore(checkpoint_dir, SHOT_LAYOUT)
        assert not leftovers.payload_paths()
        assert not leftovers.ledger_paths()
        assert (checkpoint_dir / "results.h5").exists()
        _assert_wall_clock_times(results, 6)

    def test_resume_scattered_workers_no_checkpoint_consolidates(
        self, tmp_path
    ):
        """Resume when results.h5 exists but no consolidated shots yet, only
        scattered worker files: verify consolidation occurs without recomputing.
        """
        program = _build_seeded_counter_program()
        checkpoint_dir = tmp_path / "checkpoints"
        checkpoint_dir.mkdir()

        # Stage a fresh results.h5 with the config but no shot data
        HistoryResults(
            name="Config snapshot",
            parent_program=program,
            num_shots=4,
            checkpoint_enabled=True,
            checkpoint_dir=checkpoint_dir,
            root_seed=0,
        )

        for worker_id, shots in (("w0", [0, 1]), ("w1", [2, 3])):
            results_worker = HistoryResults()
            for shot_idx in shots:
                history = History()
                history.append(
                    Frame({"counter": shot_seed(shot_idx, 0, call=1) + 1})
                )
                results_worker.add_shot(shot_idx, history)
            results_worker.checkpoint(
                checkpoint_dir=checkpoint_dir, worker_id=worker_id
            )

        # Pre-condition: results.h5 exists, but only worker files hold shots
        assert (checkpoint_dir / "results.h5").exists()
        worker_files_before = CheckpointStore(
            checkpoint_dir, SHOT_LAYOUT
        ).ledger_paths()
        assert len(worker_files_before) == 2

        results = program.run(
            num_shots=4,
            checkpoint=True,
            resume=True,
            checkpoint_batch_size=2,
            checkpoint_dir=checkpoint_dir,
            verbose=False,
        )

        assert results.collect_shot_data("counter", -1) == _counters(4)
        assert (checkpoint_dir / "results.h5").exists()
        leftovers = CheckpointStore(checkpoint_dir, SHOT_LAYOUT)
        assert not leftovers.payload_paths()
        assert not leftovers.ledger_paths()

    @pytest.mark.parametrize(
        "run_kwargs",
        [
            {"checkpoint": False},
            {"checkpoint": True, "checkpoint_batch_size": 2},
        ],
        ids=["resume_without_checkpoint", "nothing_to_resume"],
    )
    def test_resume_misuse_raises(self, tmp_path, run_kwargs):
        program = _build_seeded_counter_program()

        with pytest.raises(ValueError):
            program.run(
                num_shots=4,
                resume=True,
                checkpoint_dir=tmp_path / "nonexistent_dir",
                verbose=False,
                **run_kwargs,
            )

    def test_checkpoint_without_resume_raises_when_content_exists(
        self, tmp_path
    ):
        program = _build_seeded_counter_program()
        checkpoint_dir = tmp_path / "checkpoints"

        program.run(
            num_shots=2,
            checkpoint=True,
            checkpoint_batch_size=2,
            checkpoint_dir=checkpoint_dir,
            verbose=False,
        )
        assert (checkpoint_dir / "results.h5").exists()

        with pytest.raises(ValueError):
            program.run(
                num_shots=2,
                checkpoint=True,
                resume=False,
                checkpoint_batch_size=2,
                checkpoint_dir=checkpoint_dir,
                verbose=False,
            )

    def test_resume_of_complete_run_decodes_no_history(
        self, tmp_path, monkeypatch
    ):
        """Resuming a finished checkpoint decodes no History."""
        program = _build_seeded_counter_program()
        program.run(num_shots=5, checkpoint=True, checkpoint_dir=tmp_path)

        _forbid_shot_history_decode(monkeypatch)
        results = program.run(
            num_shots=5,
            checkpoint=True,
            resume=True,
            checkpoint_dir=tmp_path,
        )
        assert results.shot_histories == {}
        assert len(results.shot_wall_clock_times) == 5

    @pytest.mark.parametrize("force_resume", [False, True])
    def test_resume_seed_mismatch_raises_without_decoding_a_shot(
        self, tmp_path, monkeypatch, force_resume
    ):
        """A `default_base_seed` that differs from the recorded root always
        raises, `force_resume` or not, and reads no shot to do it."""
        program = _build_seeded_counter_program()
        program.run(num_shots=3, checkpoint=True, checkpoint_dir=tmp_path)
        other = _build_seeded_counter_program()
        other.default_base_seed = 7

        _forbid_shot_history_decode(monkeypatch)
        with pytest.raises(ValueError):
            other.run(
                num_shots=3,
                checkpoint=True,
                resume=True,
                force_resume=force_resume,
                checkpoint_dir=tmp_path,
            )

    @pytest.mark.parametrize("force_resume", [False, True])
    def test_resume_of_pre_1_3_2_checkpoint_raises(
        self, tmp_path, monkeypatch, force_resume
    ):
        """A checkpoint with no recorded root can't be resumed, but its
        shots still load, with no root."""
        program = _build_seeded_counter_program()
        with monkeypatch.context() as patch:
            patch.setattr(
                HistoryResults,
                "_SERIALIZE_ATTRS",
                [
                    a
                    for a in HistoryResults._SERIALIZE_ATTRS
                    if a != "root_seed"
                ],
            )
            program.run(num_shots=3, checkpoint=True, checkpoint_dir=tmp_path)

        unseeded = _build_seeded_counter_program(default_base_seed=None)
        with pytest.raises(ValueError):
            unseeded.run(
                num_shots=3,
                checkpoint=True,
                resume=True,
                force_resume=force_resume,
                checkpoint_dir=tmp_path,
            )

        loaded = HistoryResults()
        loaded.load_checkpoint(checkpoint_dir=tmp_path)
        assert loaded.root_seed is None
        assert loaded.collect_shot_data("counter", -1) == _counters(3)

    def test_unseeded_resume_reuses_stored_root(self, monkeypatch, tmp_path):
        program = _build_seeded_counter_program(default_base_seed=None)
        _spy_run_shot(monkeypatch, crash_after=2)
        with pytest.raises(RuntimeError):
            program.run(
                num_shots=4,
                checkpoint=True,
                checkpoint_batch_size=1,
                checkpoint_dir=tmp_path,
                verbose=False,
            )
        monkeypatch.undo()
        stored = HistoryResults()
        stored.load_checkpoint(checkpoint_dir=tmp_path)

        results = program.run(
            num_shots=4,
            checkpoint=True,
            resume=True,
            checkpoint_batch_size=1,
            checkpoint_dir=tmp_path,
            verbose=False,
        )
        assert seed_sequence_to_dict(results.root_seed) == (
            seed_sequence_to_dict(stored.root_seed)
        )
        assert results.collect_shot_data("counter", -1) == _counters(
            4, stored.root_seed
        )

    def test_loky_executor_checkpointed_run_reads_back_from_store(
        self, tmp_path
    ):
        """Workers return receipts, so a parallel run reads every
        history back from the store, and a custom `results_filename` leaves
        one file."""
        loky = pytest.importorskip("loky")
        executor = loky.get_reusable_executor(max_workers=2)
        results = _build_seeded_counter_program().run(
            num_shots=4,
            checkpoint=True,
            checkpoint_dir=tmp_path,
            shot_executor=executor,
            n_shot_batches=2,
            results_filename="custom.h5",
            verbose=False,
        )
        assert results.collect_shot_data("counter", -1) == _counters(4)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["custom.h5"]

    def test_resume_over_a_corrupt_payload_raises_before_any_shot(
        self, tmp_path, monkeypatch
    ):
        """Resume lists the stored keys strictly, so a truncated payload
        raises before any shot is computed."""
        program = _build_seeded_counter_program()
        program.run(num_shots=2, checkpoint=True, checkpoint_dir=tmp_path)
        extra = HistoryResults()
        history = History()
        history.append(Frame({"counter": 3}))
        extra.add_shot(2, history)
        receipt = extra.checkpoint(checkpoint_dir=tmp_path, worker_id="w")
        assert receipt.path is not None
        payload = Path(receipt.path)
        data = payload.read_bytes()
        payload.write_bytes(data[: len(data) // 2])

        def no_shot(*args, **kwargs):
            raise AssertionError("a shot ran")

        monkeypatch.setattr(QuantumProgram, "_run_shot", staticmethod(no_shot))
        with pytest.raises(CheckpointReadError):
            program.run(
                num_shots=4,
                checkpoint=True,
                resume=True,
                force_resume=True,
                checkpoint_dir=tmp_path,
            )


class TestResolveShotBatching:
    """Unit tests for QuantumProgram._resolve_shot_batching."""

    _UNCHECKED = object()

    def _build_simple_program(self):
        """Build a minimal program for testing."""
        trivial_code = trivial_codepack.create_qec_code()
        qubits = ["Q0"]
        stack = [
            {
                "instruction": "Init Patch Trivial",
                "new_patch_label": "L0",
                "qubits": qubits,
            },
        ]
        return QuantumProgram(
            stack,
            default_noise_model=trivial_codepack.create_ideal_model(qubits),
            patch_types={"Trivial": trivial_code},
            default_base_seed=0,
            name="Simple test",
        )

    @pytest.mark.parametrize(
        "num_shots, executor, n_shot_batches, checkpointed, batch_size,"
        " expected_batches, expected_size",
        [
            (25, True, None, False, None, 2, _UNCHECKED),
            (1, True, None, False, None, 1, _UNCHECKED),
            (100, False, None, True, None, _UNCHECKED, 5),
            (100, True, 3, True, None, _UNCHECKED, 34),
            (20, False, 4, True, None, None, 5),
            (20, True, None, True, 5, 4, 5),
        ],
    )
    def test_resolve_shot_batching_values(
        self,
        num_shots,
        executor,
        n_shot_batches,
        checkpointed,
        batch_size,
        expected_batches,
        expected_size,
    ):
        (
            n_resolved,
            size_resolved,
        ) = self._build_simple_program()._resolve_shot_batching(
            num_shots=num_shots,
            # The method never calls the executor
            shot_executor=object() if executor else None,
            n_shot_batches=n_shot_batches,
            checkpoint_enabled=checkpointed,
            checkpoint_batch_size=batch_size,
        )
        if expected_batches is not self._UNCHECKED:
            assert n_resolved == expected_batches
        if expected_size is not self._UNCHECKED:
            assert size_resolved == expected_size

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_shot_batches": 5, "checkpoint_batch_size": 15},
            {"checkpoint_batch_size": 0},
            {"n_shot_batches": 0},
        ],
        ids=[
            "both_given",
            "zero_checkpoint_batch_size",
            "zero_n_shot_batches",
        ],
    )
    def test_resolve_shot_batching_invalid_raises(self, kwargs):
        call_kwargs = {
            "num_shots": 100,
            "shot_executor": object(),
            "n_shot_batches": None,
            "checkpoint_enabled": True,
            "checkpoint_batch_size": None,
            **kwargs,
        }
        with pytest.raises(ValueError):
            self._build_simple_program()._resolve_shot_batching(**call_kwargs)


def _record_state_class(state):
    """Apply function recording the class of the state it was handed."""
    return Frame({"seen_state": type(state).__name__})


def _state_composite_program(initial_history=None, with_init_state=True):
    leaf = Instruction(_record_state_class, name="Record state")
    composite = builders.build_composite_instruction([leaf], name="Comp")
    stack = ["Comp"]
    kwargs = {}
    if with_init_state:
        stack.insert(
            0,
            {
                "instruction": "Init State",
                "state": 1,
                "qubit_labels": ["Q0"],
            },
        )
        kwargs["state_type"] = QSimQuantumState
    return QuantumProgram(
        stack,
        global_instructions={"Comp": composite},
        initial_history=initial_history,
        default_base_seed=0,
        name="state checkpoint",
        **kwargs,
    )


def _label_values(frame):
    stack = frame.get("stack")
    if stack is None:
        return []
    return [v for i in range(len(stack)) for v in stack[i].values()]


@pytest.mark.parametrize("case", ["default", "frames", "kept"])
def test_checkpoint_state_dropped_unless_kept(case, tmp_path):
    if case == "default":
        program = _state_composite_program()
    elif case == "frames":
        program = _state_composite_program(
            initial_history=Frame({"state": QSimQuantumState(1, ["Q0"])}),
            with_init_state=False,
        )
    else:
        program = _state_composite_program(initial_history=History([]))

    checkpoint_dir = tmp_path / "ckpt"
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        if case == "kept":
            with pytest.warns(UserWarning, match="no_serialize_keys"):
                program.run(
                    num_shots=2, checkpoint=True, checkpoint_dir=checkpoint_dir
                )
        else:
            program.run(
                num_shots=2, checkpoint=True, checkpoint_dir=checkpoint_dir
            )
    if case != "kept":
        assert not [
            w for w in recorded if "no_serialize_keys" in str(w.message)
        ]

    loaded = HistoryResults()
    loaded.load_checkpoint(checkpoint_dir=checkpoint_dir)
    shots = loaded.shot_histories
    assert len(shots) == 2
    for history in shots.values():
        assert history[-1]["seen_state"] == "QSimQuantumState"
        if case == "kept":
            assert isinstance(history[-1]["state"], BaseQuantumState)
            continue
        assert history[-1]["state"] == "NOT SERIALIZED"
        for frame in history:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                assert not isinstance(frame.get("state"), BaseQuantumState)
                assert not any(
                    isinstance(v, BaseQuantumState)
                    for v in _label_values(frame)
                )


def test_checkpoint_collect_keeps_each_shots_rng(tmp_path):
    from loqs.internal.seeding import seed_sequence_to_dict

    program = _state_composite_program(initial_history=History([]))
    with pytest.warns(UserWarning, match="no_serialize_keys"):
        results = program.run(
            num_shots=2, checkpoint=True, checkpoint_dir=tmp_path / "ckpt"
        )
    assert not results.shot_histories
    states = results.collect_shot_data("state", -1)
    seqs = {repr(seed_sequence_to_dict(s.seed_sequence)) for s in states}
    assert len(seqs) == 2


@pytest.mark.parametrize("case", ["frames", "history", "dropped"])
def test_saved_initial_state_program(case, make_temp_path):
    frame = Frame({"state": QSimQuantumState(1, ["Q0"])})
    if case == "frames":
        initial = frame
    elif case == "history":
        initial = History([frame])
    else:
        initial = History([frame], no_serialize_keys=["state"])
    program = _state_composite_program(
        initial_history=initial, with_init_state=False
    )

    def round_trip(prog):
        with make_temp_path(suffix=".json") as path:
            prog.write(path)
            return QuantumProgram.read(path)

    loaded = round_trip(program)
    if case == "frames":
        loaded = round_trip(loaded)
        assert "state" in loaded.initial_history.no_serialize_keys

    if case == "dropped":
        with pytest.raises(ValueError):
            loaded.run()
    else:
        results = loaded.run()
        assert isinstance(
            results.shot_histories[0][-1]["state"], BaseQuantumState
        )
