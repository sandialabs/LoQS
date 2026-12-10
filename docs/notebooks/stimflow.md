---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Stimflow Chunks in LoQS

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/sandialabs/LoQS/{{ binder_branch }}?filepath=docs/notebooks/stimflow.ipynb)

This page is for someone who builds circuits with
[stimflow](https://github.com/quantumlib/Stim), Stim's chunk-based circuit
builder, and wants to run them in LoQS. It builds a surface-code memory from
chunks, converts it into a LoQS program and runs it batched on
[StimEngine](api:StimEngine) with its decoder. It then does the same for a
memory whose rounds measure each stabilizer with `MPP`, and finally runs that
memory per shot and on a dense state, which needs one extra step. The sections
are:

1. this introduction,
2. a chunk sequence,
3. to LoQS, batched,
4. `MPP` rounds,
5. per shot and dense: decompose first, and
6. what's refused or not covered.

You need `pip install loqs[stim,pymatching,stimflow]`. Stimflow promises no
backwards compatibility, so LoQS pins the version this page was run on in the
`stimflow` extra. [Coming from STIM](shortcourse-comingfromstim.md) explains
the converter and the model that this page uses, and this page doesn't repeat
it.

The surface-code and round-chunk code below is adapted from the example in
stimflow's README, in the [Stim repository](https://github.com/quantumlib/Stim)
by Craig Gidney and the Stim authors, which is licensed under the Apache
License 2.0. The text and the LoQS code are new.

```{code-cell} ipython3
import time

import numpy as np
import pymatching
import stim
import stimflow as sf

from loqs.backends import NumpyStatevectorQuantumState, STIMQuantumState
from loqs.backends.reps import KrausGateRep
from loqs.core import QuantumProgram
from loqs.engines import StimEngine
from loqs.tools import stimtools

D, P = 3, 1e-3
```

## A chunk sequence

A stimflow *chunk* is a piece of circuit together with its *flows*: the
statements "this Pauli enters the chunk and leaves as that one, flipping these
measurements". The compiler checks that the flows of neighbouring chunks agree
and writes the detectors and the observable from them, so you never number
`rec` targets by hand.

```{code-cell} ipython3
def make_surface_code(d):
    tiles = []
    ds = [0, 1, 1j, 1 + 1j]
    for x in range(-1, d):
        for y in range(-1, d):
            m = x + 1j * y
            qs = [m + dd for dd in ds]
            qs = [q for q in qs if 0 <= q.real < d and 0 <= q.imag < d]
            b = "XZ"[(x + y) % 2]
            if b == "X" and x in [-1, d - 1]:
                continue
            if b == "Z" and y in [-1, d - 1]:
                continue
            tiles.append(
                sf.Tile(data_qubits=qs, bases=b, measure_qubit=m + 0.5 + 0.5j)
            )
    patch = sf.Patch(tiles)
    obs_x = sf.PauliMap.from_xs(
        [q for q in patch.data_set if q.real == 0]
    ).with_obs_name("X")
    obs_z = sf.PauliMap.from_zs(
        [q for q in patch.data_set if q.imag == 0]
    ).with_obs_name("Z")
    return sf.StabilizerCode(patch, logicals=[(obs_x, obs_z)])


def make_idle_round(d):
    """One round of syndrome extraction with CX gates and measure qubits."""
    code = make_surface_code(d)
    builder = sf.ChunkBuilder(allowed_qubits=code.used_set)
    mxs = [t.measure_qubit for t in code.tiles if t.basis == "X"]
    mzs = [t.measure_qubit for t in code.tiles if t.basis == "Z"]
    builder.append("RX", mxs)
    builder.append("RZ", mzs)
    builder.append("TICK")
    dxs = [-0.5 - 0.5j, 0.5 - 0.5j, -0.5 + 0.5j, 0.5 + 0.5j]
    dzs = [dxs[0], dxs[2], dxs[1], dxs[3]]
    for k in range(4):
        builder.append(
            "CX",
            [(m, m + dxs[k]) for m in mxs] + [(m + dzs[k], m) for m in mzs],
            unknown_qubit_append_mode="skip",
        )
        builder.append("TICK")
    builder.append("MX", mxs)
    builder.append("MZ", mzs)
    for tile in code.tiles:
        builder.add_flow(start=tile, measurements=[tile.measure_qubit])
        builder.add_flow(end=tile, measurements=[tile.measure_qubit])
    for obs in code.flat_logicals:
        builder.add_flow(start=obs, end=obs)
    return builder.finish_chunk()


code = make_surface_code(D)
chunk = make_idle_round(D)
code.verify()
chunk.verify()
```

The memory experiment is an initialization chunk, a loop of round chunks and a
measurement chunk. The noise comes afterwards, from a stimflow noise model.

```{code-cell} ipython3
def compile_memory(round_chunk, repetitions, basis="X"):
    compiler = sf.ChunkCompiler()
    compiler.append(code.transversal_init_chunk(basis=basis))
    compiler.append(sf.ChunkLoop([round_chunk], repetitions=repetitions))
    compiler.append(code.transversal_measure_chunk(basis=basis))
    return compiler.finish_circuit()


def structure(circuit):
    """Operation counts before, in and after the circuit's `REPEAT` block."""
    ops = list(circuit)
    at = [i for i, op in enumerate(ops) if isinstance(op, stim.CircuitRepeatBlock)]
    assert len(at) == 1
    block = ops[at[0]]
    print(
        f"{at[0]} operations, REPEAT {block.repeat_count} of "
        f"{len(block.body_copy())} operations, {len(ops) - at[0] - 1} operations"
    )


ideal = compile_memory(chunk, 5)
noisy = sf.NoiseModel.uniform_depolarizing(P).noisy_circuit(ideal)
structure(noisy)
```

A loop of `n` repetitions compiles to one iteration, a `REPEAT n - 2` block and
one more iteration: the first and last iterations differ from the middle ones,
since they border the other chunks. The noisy circuit keeps that structure, and
a `REPEAT` block is what LoQS's converter splits on.

## To LoQS, batched

[build_stim_memory_code](api:build_stim_memory_code) cuts the noisy circuit at
its `REPEAT` block into the instructions of a LoQS code, and
[build_stim_model](api:build_stim_model) builds the model that runs them. The
program stacks `Init State`, `Init Patch`, `Prep`, one `Syndrome Extraction`
per iteration of the `REPEAT` block, `Final Measure` and `Decoder`. The
code's qubits are the circuit's own, in `template_qubits`.

```{code-cell} ipython3
def repeat_count(circuit):
    return [
        op.repeat_count for op in circuit if isinstance(op, stim.CircuitRepeatBlock)
    ][-1]


def memory_program(code, model, rounds, state_type=STIMQuantumState):
    qubits = list(code.template_qubits)
    stack = [
        {"instruction": "Init State", "state": len(qubits), "qubit_labels": qubits},
        {"instruction": "Init Patch Mem", "new_patch_label": "L0", "qubits": qubits},
        ("Prep", "L0"),
        *[("Syndrome Extraction", "L0")] * rounds,
        ("Final Measure", "L0"),
        ("Decoder", "L0"),
    ]
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=state_type,
        patch_types={"Mem": code},
        default_base_seed=11,
    )


def stim_logical_error(circuit, shots):
    """Stim's sampler and PyMatching: logical error rate, detection fraction."""
    detectors, observables = circuit.compile_detector_sampler(seed=3).sample(
        shots, separate_observables=True
    )
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    wrong = np.any(matching.decode_batch(detectors) != observables, axis=1)
    return wrong, detectors.mean(axis=1)


def report(name, values):
    """Print a mean over shots with its standard error."""
    values = np.asarray(values, dtype=float)
    print(f"{name}: {values.mean():.5f} +- {values.std() / len(values) ** 0.5:.5f}")


mem_code = stimtools.build_stim_memory_code(noisy)
mem_model = stimtools.build_stim_model(noisy)
program = memory_program(mem_code, mem_model, repeat_count(noisy))

engine = StimEngine()
results = engine.run(program, 100_000, outputs=["logical_error"])
wrong, fraction = stim_logical_error(noisy, 100_000)
report("stim and PyMatching, logical error", wrong)
report("StimEngine, logical error", results["logical_error"])
report("stim, detection fraction", fraction)
report("StimEngine, detection fraction", np.asarray(results["detectors"]).mean(axis=1))
```

The warning is expected: the converted code holds the circuit's own noise
lines, which `build_stim_model` can't turn into model noise, so the STIM state
runs them as written. Stimflow's init chunk landed in `Prep`, along with the
first round of the loop, and the last round and the readout landed in `Final
Measure`. The `REPEAT` block's `n - 2` iterations are what the stack's
`Syndrome Extraction` instructions stand for, so the stack runs `repeat_count`
rounds for the same experiment. The program picks the round count, and the
decoder follows it: it reads the shape of each shot's record.

## `MPP` rounds

A round does not need measure qubits. This chunk measures each stabilizer
directly with an `MPP` Pauli-product measurement on the data qubits.

```{code-cell} ipython3
def make_mpp_round(d):
    """One round measuring every stabilizer with `MPP`, no measure qubits."""
    code = make_surface_code(d)
    builder = sf.ChunkBuilder(allowed_qubits=code.data_set)
    for tile in code.tiles:
        builder.append("MPP", [tile.to_pauli_map()])
        builder.add_flow(start=tile, measurements=[tile.to_pauli_map()])
        builder.add_flow(end=tile, measurements=[tile.to_pauli_map()])
    for obs in code.flat_logicals:
        builder.add_flow(start=obs, end=obs)
    return builder.finish_chunk()


mpp_chunk = make_mpp_round(D)
mpp_chunk.verify()
mpp_ideal = compile_memory(mpp_chunk, 6)

# Stimflow's stock noise models have no rule for an `MPP` of weight above 2,
# so the model is built from rules.
mpp_rules = dict(
    idle_depolarization=P,
    any_measurement_rule=sf.NoiseRule(after={"DEPOLARIZE1": P}, flip_result=P),
    gate_rules={"RX": sf.NoiseRule(after={"Z_ERROR": P})},
    allow_multiple_uses_of_a_qubit_in_one_tick=True,
)
mpp_noisy = sf.NoiseModel(**mpp_rules).noisy_circuit(mpp_ideal)
structure(mpp_noisy)
```

Stimflow's stock `uniform_depolarizing` and `si1000` models raise a
`ValueError` on an `MPP` of weight above 2, which is why the rules above are
written out: an idle depolarization, a flip of each measurement result with a
`DEPOLARIZE1` after it, and a reset error after each `RX`.

The conversion and the run are section 3's.

```{code-cell} ipython3
mpp_code = stimtools.build_stim_memory_code(mpp_noisy)
mpp_model = stimtools.build_stim_model(mpp_noisy)
mpp_program = memory_program(mpp_code, mpp_model, repeat_count(mpp_noisy))

mpp_results = engine.run(mpp_program, 100_000, outputs=["logical_error"])
wrong, fraction = stim_logical_error(mpp_noisy, 100_000)
report("stim and PyMatching, logical error", wrong)
report("StimEngine, logical error", mpp_results["logical_error"])
report("stim, detection fraction", fraction)
report(
    "StimEngine, detection fraction",
    np.asarray(mpp_results["detectors"]).mean(axis=1),
)
```

The batched path runs `MPP` as stim does. Its bits are in `measurements` at
stim's record positions, and in `measurement_outcomes` under the label `None`,
since no qubit owns them. The converted decoder reads them from there and runs
batched. A per-shot state can't run `MPP`, and says so:

```{code-cell} ipython3
:tags: [raises-exception]

# The per-shot STIM state refuses a joint measurement.
mpp_program.run(1, verbose=False)
```

The error names the two ways round: write the program for the engine's batched
path, or decompose the circuit first, as the next section does.

## Per shot and dense: decompose first

`stim.Circuit.decomposed()` rewrites each `MPP` into Cliffords and one `M` on a
qubit of the product, so the record keeps its layout and the detectors still
fit. Apply it to the noiseless circuit only: on a noisy one it drops
measurement arguments (`MPP(0.001)` becomes a bare `M`), and LoQS never
applies it for you.

```{code-cell} ipython3
decomposed = mpp_ideal.decomposed()
print(
    "measurements:", mpp_ideal.num_measurements, "->", decomposed.num_measurements
)
print("detectors:", mpp_ideal.num_detectors, "->", decomposed.num_detectors)
print("REPEAT count:", repeat_count(mpp_ideal), "->", repeat_count(decomposed))
```

The noise is added afterwards, from the same rules plus empty rules for the
Cliffords that the decomposition wrote, which are not physical operations
here. This isn't section 4's noise, so its numbers can't be compared with
section 4's.

```{code-cell} ipython3
dec_noisy = sf.NoiseModel(
    any_clifford_1q_rule=sf.NoiseRule(),
    any_clifford_2q_rule=sf.NoiseRule(),
    idle_depolarization=P,
    any_measurement_rule=sf.NoiseRule(after={"DEPOLARIZE1": P}, flip_result=P),
    gate_rules={
        "RX": sf.NoiseRule(after={"Z_ERROR": P}),
        "R": sf.NoiseRule(after={"X_ERROR": P}),
    },
    allow_multiple_uses_of_a_qubit_in_one_tick=True,
).noisy_circuit(decomposed)

dec_code = stimtools.build_stim_memory_code(dec_noisy)
dec_model = stimtools.build_stim_model(dec_noisy)
dec_program = memory_program(dec_code, dec_model, repeat_count(dec_noisy))

# This circuit's logical error rate is far below section 4's, so 100,000
# shots would show only a handful of errors.
SHOTS = 1_000_000
wrong, fraction = stim_logical_error(dec_noisy, SHOTS)
report("stim and PyMatching, logical error", wrong)
report("stim, detection fraction", fraction)

dec_results = engine.run(dec_program, SHOTS, outputs=["logical_error"])
report("StimEngine, logical error", dec_results["logical_error"])
report(
    "StimEngine, detection fraction",
    np.asarray(dec_results["detectors"]).mean(axis=1),
)

# Per shot through `QuantumProgram.run`, with no `MPP` left in the circuit.
N = 2_000
start = time.time()
per_shot = dec_program.run(N, verbose=False)
per_shot_time = (time.time() - start) / N
record = stimtools.stim_record_from_outcomes(dec_noisy, per_shot)
report("per shot, detection fraction", np.asarray(record.detectors).mean(axis=1))
print(f"per-shot time: {per_shot_time * 1e3:.1f} ms")
```

The decomposition isn't fault tolerant: a fault in its Cliffords spreads onto
several data qubits. Gate-level noise on it therefore hurts far more than the
same error on a real syndrome circuit does. A dense state shows that. It takes
its noise from the model, so the model's `CX` becomes a coherent
over-rotation, as in [Coming from STIM](shortcourse-comingfromstim.md), while
the decoder's priors stay Pauli, from `dem_circuit`.

```{code-cell} ipython3
theta = 0.05

dense_model = stimtools.build_stim_model(decomposed, gaterep=KrausGateRep)
c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
rx = np.array([[c, s], [s, c]])
cx = dense_model.gate_dict["CX"].kraus_operators[0][0]
dense_model.gate_dict["CX"] = KrausGateRep([(np.kron(rx, rx) @ cx, 1.0)], (0, 1))

dense_code = stimtools.build_stim_memory_code(decomposed, dem_circuit=dec_noisy)
dense_program = memory_program(
    dense_code,
    dense_model,
    repeat_count(decomposed),
    state_type=NumpyStatevectorQuantumState,
)

N = 200
start = time.time()
dense = dense_program.run(N, verbose=False)
dense_time = (time.time() - start) / N
record = stimtools.stim_record_from_outcomes(decomposed, dense)
report("dense, detection fraction", np.asarray(record.detectors).mean(axis=1))
errors = [
    shot[-1]
    for shot in dense.collect_shot_data(
        "logical_error", "all", strip_none_entries=True
    )
]
report("dense, logical error", errors)
print(f"dense time: {dense_time * 1e3:.1f} ms per shot")
```

## What's refused or not covered

- Stimflow's magic init and end chunks (`append_magic_init_chunk`,
  `append_magic_end_chunk`) write `OBSERVABLE_INCLUDE` lines with Pauli
  targets. LoQS rebuilds observables from the measurement record, which can't
  hold a Pauli term, so it refuses them with `NotImplementedError` rather than
  decode the wrong observable. Use the transversal chunks, or any chunk whose
  observable ends in measurements.
- `MPP` on the per-shot and dense states raises `NotImplementedError`; the
  batched path runs it, and `decomposed()` removes it from a noiseless circuit.
- `stim_record_from_outcomes` refuses a circuit with `MPP`, since it reads
  full histories, which no `MPP` circuit produces.
- A loop under 3 repetitions leaves no `REPEAT` block to split at, so
  `build_stim_memory_code` raises `ValueError`.
- `ChunkReflow`, the viewers and the 3D models are untested here.

The refusal sections of [Coming from
STIM](shortcourse-comingfromstim.md#what-loqs-refuses) and [Batched STIM
Runs](batchedstim.md#what-it-refuses) list the rest.
