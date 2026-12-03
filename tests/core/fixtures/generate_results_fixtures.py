"""Write the stored-results fixtures of `tests/core/test_programresults.py`.

Run it with the LoQS release whose files you want on `PYTHONPATH`, never the
current tree, so the files are really that release's:

    git archive v1.3.1 loqs | tar -x -C <scratch>/v131
    PYTHONPATH=<scratch>/v131 python generate_results_fixtures.py <outdir>

It writes `<outdir>/results.json.gz`, a 4-shot results file as `write` leaves
it, and `<outdir>/checkpoint/results.h5`, the shot checkpoint of a 4-shot
checkpointed run. The program needs no optional backend, so the files load in
every test environment.
"""

import sys
from pathlib import Path

import loqs
from loqs.backends.state.npsvstate import NumpyStatevectorQuantumState
from loqs.codepacks import codepack_trivial_counter as trivial_codepack
from loqs.core import QuantumProgram

QUBITS = ["Q0"]
STACK = [
    {"instruction": "Init State", "state": 1, "qubit_labels": QUBITS},
    {
        "instruction": "Init Patch Trivial",
        "new_patch_label": "L0",
        "qubits": QUBITS,
    },
    {"instruction": "Init Counter", "patch_label": "L0", "initial_value": 0},
]


def program() -> QuantumProgram:
    return QuantumProgram(
        STACK,
        default_noise_model=trivial_codepack.create_ideal_model(QUBITS),
        state_type=NumpyStatevectorQuantumState,
        patch_types={"Trivial": trivial_codepack.create_qec_code()},
        name="results-family fixture",
        default_base_seed=20261123,
    )


def main(out: Path) -> None:
    print("loqs from", loqs.__file__)
    out.mkdir(parents=True, exist_ok=True)
    program().run(4).write(out / "results.json.gz")
    program().run(4, checkpoint=True, checkpoint_dir=str(out / "checkpoint"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
