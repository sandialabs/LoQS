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
builder, and wants to run them in LoQS. [build_stimflow_code](api:build_stimflow_code)
turns each named stimflow chunk directly into a LoQS instruction, so the
program stack decides how many times each chunk runs and in which order.
Unlike [build_stim_memory_code](api:build_stim_memory_code), it has no
single-`REPEAT` memory layout to fit. The page covers:

1. this introduction,
2. a Z-stability experiment from chunks,
3. its chunks as LoQS instructions, batched on [StimEngine](api:StimEngine),
4. `MPP` rounds,
5. coherent noise on a dense state,
6. a two-loop transversal Hadamard with instruction-specific noise, and
7. what's refused or not covered.

You need `pip install loqs[stim,pymatching,stimflow]`. Stimflow promises no
backwards compatibility, so LoQS pins the version this page was run on in the
`stimflow` extra. [Coming from STIM](shortcourse-comingfromstim.md) explains
the model and the engine that this page uses, and this page doesn't repeat it.

The rotated surface-code and round-chunk layout below is adapted from the
example in stimflow's README, in the
[Stim repository](https://github.com/quantumlib/Stim) by Craig Gidney and the
Stim authors, which is licensed under the Apache License 2.0. The Z-stability
construction follows Gidney, "Stability Experiments" (2022). The text and the
LoQS code are new.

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
```

## A stability experiment from chunks

A *stability* experiment is the dual of a memory experiment. It has no logical
qubit. The observable is the product of every Z-type stabilizer: on a patch
whose boundary tiles are all Z-type, each data qubit sits in two of those
tiles, so the product is the identity and its value is known without
measuring any data. A chain of errors that runs along the time direction flips
that product, so the error rate drops as the number of rounds grows, the
opposite of a memory. `stim.Circuit.generated` has no stability task, which is
what makes it a good chunk example.

```{code-cell} ipython3
def make_stability_patch(w, h):
    """An even-by-even rotated patch whose boundary tiles are all Z-type."""
    tiles = []
    ds = [0, 1, 1j, 1 + 1j]
    for x in range(-1, w):
        for y in range(-1, h):
            m = x + 1j * y
            qs = [m + d for d in ds if 0 <= (m + d).real < w and 0 <= (m + d).imag < h]
            if len(qs) not in (2, 4):
                continue
            basis = "XZ"[(x + y) % 2]
            if len(qs) == 2 and basis != "Z":
                continue
            tiles.append(
                sf.Tile(data_qubits=qs, bases=basis, measure_qubit=m + 0.5 + 0.5j)
            )
    return sf.Patch(tiles)


def make_stability_chunks(w, h, use_mpp=False):
    """Init, First Round, Round and Measure chunks of a Z-stability experiment."""
    patch = make_stability_patch(w, h)
    xs = [t for t in patch.tiles if t.basis == "X"]
    zs = [t for t in patch.tiles if t.basis == "Z"]
    allowed = patch.data_set if use_mpp else patch.used_set
    key = (lambda t: t.to_pauli_map()) if use_mpp else (lambda t: t.measure_qubit)

    def round_body(builder):
        if use_mpp:
            for tile in patch.tiles:
                builder.append("MPP", [tile.to_pauli_map()])
            return
        mxs = [t.measure_qubit for t in xs]
        mzs = [t.measure_qubit for t in zs]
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

    # Reset the data in X: the X tiles start known, the Z tiles random.
    b = sf.ChunkBuilder(allowed_qubits=patch.data_set)
    b.append("RX", patch.data_set)
    for t in xs:
        b.add_flow(end=t)
    init = b.finish_chunk()

    # The first round compares the X tiles to the init, starts the Z tiles and
    # defines the stability observable as the product of every Z tile.
    b = sf.ChunkBuilder(allowed_qubits=allowed)
    round_body(b)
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

    # A bulk round compares every tile to the previous round.
    b = sf.ChunkBuilder(allowed_qubits=allowed)
    round_body(b)
    for t in patch.tiles:
        b.add_flow(start=t, measurements=[key(t)])
        b.add_flow(end=t, measurements=[key(t)])
    bulk = b.finish_chunk()

    # Measure the data in X: the X tiles are compared, the Z tiles dropped.
    b = sf.ChunkBuilder(allowed_qubits=patch.data_set)
    b.append("MX", patch.data_set)
    for t in xs:
        b.add_flow(start=t, measurements=t.data_set)
    for t in zs:
        b.add_discarded_flow_input(t)
    measure = b.finish_chunk()

    chunks = {"Init": init, "First Round": first, "Round": bulk, "Measure": measure}
    for chunk in chunks.values():
        chunk.verify()
    return chunks


patch = make_stability_patch(4, 2)
product = sf.PauliMap()
for tile in patch.tiles:
    if tile.basis == "Z":
        product *= tile.to_pauli_map()
print("data qubits:", len(patch.data_set), "measure qubits:", len(patch.measure_set))
print("product of the Z tiles is the identity:", len(product) == 0)

stab_chunks = make_stability_chunks(4, 2)
```

## Chunks as LoQS instructions, batched on `StimEngine`

`build_stimflow_code` takes the dictionary of named chunks and returns a
[QECCode](api:QECCode) with one instruction per chunk, plus a `Decoder`.
Each chunk's circuit gets the noise model's noise at build time, so the
instruction holds a plain STIM circuit. [build_stim_model](api:build_stim_model)
accepts the code and builds the model that runs it.

```{code-cell} ipython3
stab_code = stimtools.build_stimflow_code(
    stab_chunks,
    noise_model=sf.NoiseModel.uniform_depolarizing(5e-3),
    name="Stability 4x2",
)
stab_model = stimtools.build_stim_model(stab_code)

print(list(stab_code.instructions))
print("qubits:", len(stab_code.template_qubits))
print("data qubits:", len(stab_code.template_data_qubits))
```

The code never fixes the number of rounds. The program stacks the chunks it
wants, and the `Decoder` compiles the sequence that actually ran, with
stimflow's compiler, into a detector error model for PyMatching. These cells
sweep the number of rounds with the same `QECCode`, and compare each against
stim and PyMatching on the circuit that stimflow compiles for the same chunks.

```{code-cell} ipython3
def chunk_program(code, model, sequence, state_type=STIMQuantumState):
    """Initialize the code's qubits, run the named chunks, then decode."""
    qubits = list(code.template_qubits)
    stack = [
        {"instruction": "Init State", "state": len(qubits), "qubit_labels": qubits},
        {"instruction": "Init Patch C", "new_patch_label": "L0", "qubits": qubits},
        *[(c, "L0") if isinstance(c, str) else c for c in sequence],
        ("Decoder", "L0"),
    ]
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=state_type,
        patch_types={"C": code},
        default_base_seed=11,
    )


def stim_logical_error(chunks, sequence, noise_model, shots):
    """Stim's sampler and PyMatching on the circuit stimflow compiles."""
    compiler = sf.ChunkCompiler()
    for name in sequence:
        compiler.append(chunks[name])
    circuit = noise_model.noisy_circuit(compiler.finish_circuit())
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


engine = StimEngine()
stab_nm = sf.NoiseModel.uniform_depolarizing(5e-3)
for rounds in [1, 2, 3, 4]:
    sequence = ["Init", "First Round", *["Round"] * (rounds - 1), "Measure"]
    program = chunk_program(stab_code, stab_model, sequence)
    results = engine.run(program, 100_000, outputs=["logical_error"])
    wrong, fraction = stim_logical_error(stab_chunks, sequence, stab_nm, 100_000)
    print(f"rounds = {rounds}")
    report("  stim and PyMatching, logical error", wrong)
    report("  StimEngine, logical error", results["logical_error"])
    report("  stim, detection fraction", fraction)
    report("  StimEngine, detection fraction", results["detectors"].mean(axis=1))
```

Each chunk is one LoQS instruction, and `rounds = 1` and `rounds = 2` work with
no `REPEAT` block, which `build_stim_memory_code` can't do. The decoder runs
batched: `results["detectors"]`, `results["observables"]` and `results["kept"]`
are filled from the compiled circuit, even though no chunk instruction holds a
`DETECTOR` line. The error rate falls as the rounds grow. The `UserWarning` is
expected: the instructions hold the circuit's own noise lines, which
`build_stim_model` can't turn into model noise, so the STIM state runs them as
written.

## `MPP` rounds

A round does not need measure qubits. These chunks measure each stabilizer
directly with an `MPP` Pauli-product measurement, so the patch has 8 qubits.
Stimflow's stock noise models raise `ValueError` on an `MPP` of weight above
2, so the model is built from rules: an idle depolarization, a flip of each
measurement result with a `DEPOLARIZE1` after it, and a reset error after each
`RX`.

```{code-cell} ipython3
mpp_chunks = make_stability_chunks(4, 2, use_mpp=True)
mpp_nm = sf.NoiseModel(
    idle_depolarization=5e-3,
    any_measurement_rule=sf.NoiseRule(after={"DEPOLARIZE1": 5e-3}, flip_result=5e-3),
    gate_rules={"RX": sf.NoiseRule(after={"Z_ERROR": 5e-3})},
    allow_multiple_uses_of_a_qubit_in_one_tick=True,
)
mpp_code = stimtools.build_stimflow_code(
    mpp_chunks, noise_model=mpp_nm, name="Stability MPP"
)
mpp_model = stimtools.build_stim_model(mpp_code)
print("qubits:", len(mpp_code.template_qubits))

sequence = ["Init", "First Round", "Round", "Round", "Measure"]
mpp_program = chunk_program(mpp_code, mpp_model, sequence)
mpp_results = engine.run(mpp_program, 100_000, outputs=["logical_error"])
wrong, fraction = stim_logical_error(mpp_chunks, sequence, mpp_nm, 100_000)
report("stim and PyMatching, logical error", wrong)
report("StimEngine, logical error", mpp_results["logical_error"])
report("stim, detection fraction", fraction)
report("StimEngine, detection fraction", mpp_results["detectors"].mean(axis=1))
```

The batched path runs `MPP` as stim does. Its bits are in `measurements` at
stim's record positions, and in `measurement_outcomes` under the label `None`,
since no qubit owns them. The decoder reads them from there and decodes
batched. A per-shot state can't run `MPP`, and says so:

```{code-cell} ipython3
:tags: [raises-exception]

# The per-shot STIM state refuses a joint measurement.
mpp_program.run(1, verbose=False)
```

The error names the two ways round: run the program on `StimEngine`, or
rewrite each noiseless chunk circuit with `stim.Circuit.decomposed()` before
building the chunks. LoQS never decomposes for you.

## Non-Pauli coherent noise on a dense state

The chunk circuits don't have to carry the noise. With `dem_noise_model=`, the
instructions stay noiseless and only the decoder's priors come from a Pauli
model, so the LoQS noise model is free to be anything. A `2×2` stability patch
has 4 data and 5 measure qubits, small enough for a dense state with no
`MPP` and no decomposition. The model's `CX` becomes a coherent over-rotation,
as in [Coming from STIM](shortcourse-comingfromstim.md).

```{code-cell} ipython3
dense_chunks = make_stability_chunks(2, 2)
dense_code = stimtools.build_stimflow_code(
    dense_chunks,
    dem_noise_model=sf.NoiseModel.uniform_depolarizing(5e-3),
    name="Stability 2x2",
)

theta = 0.08
dense_model = stimtools.build_stim_model(dense_code, gaterep=KrausGateRep)
c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
rx = np.array([[c, s], [s, c]])
cx = dense_model.gate_dict["CX"].kraus_operators[0][0]
dense_model.gate_dict["CX"] = KrausGateRep([(np.kron(rx, rx) @ cx, 1.0)], (0, 1))

print("qubits:", len(dense_code.template_qubits))
sequence = ["Init", "First Round", "Round", "Measure"]
dense_program = chunk_program(
    dense_code, dense_model, sequence, state_type=NumpyStatevectorQuantumState
)

N = 200
start = time.time()
dense = dense_program.run(N, verbose=False)
dense_time = (time.time() - start) / N
frames = [
    shot[-1] for shot in dense.collect_shot_data("detectors", "all", strip_none_entries=True)
]
errors = [
    shot[-1]
    for shot in dense.collect_shot_data("logical_error", "all", strip_none_entries=True)
]
report("dense, detection fraction", np.asarray(frames).mean(axis=1))
report("dense, stability error", errors)
print(f"dense time: {dense_time * 1e3:.1f} ms per shot")
```

`dem_noise_model` separates the decoder's Pauli priors from the LoQS noise
model, and the per-shot decoder runs on the dense state's record. At 9 qubits,
a few hundred dense shots take only a moment; the cell prints the time per
shot.

## Beyond single loops: transversal Hadamard with instruction-specific noise

A logical gate between two code layouts has two loops of rounds, one before the
gate and one after it, which `build_stim_memory_code` can't split. This
experiment has a `d = 3` rotated surface code (17 qubits), a transversal `H`
on its data qubits and the `with_xz_flipped()` partner code that the gate
leaves behind, whose rounds use a swapped CNOT schedule to keep distance 3.

```{code-cell} ipython3
def make_surface_code(d):
    tiles = []
    ds = [0, 1, 1j, 1 + 1j]
    for x in range(-1, d):
        for y in range(-1, d):
            m = x + 1j * y
            qs = [m + dd for dd in ds if 0 <= (m + dd).real < d and 0 <= (m + dd).imag < d]
            basis = "XZ"[(x + y) % 2]
            if basis == "X" and x in [-1, d - 1]:
                continue
            if basis == "Z" and y in [-1, d - 1]:
                continue
            tiles.append(
                sf.Tile(data_qubits=qs, bases=basis, measure_qubit=m + 0.5 + 0.5j)
            )
    patch = sf.Patch(tiles)
    obs_x = sf.PauliMap.from_xs(
        [q for q in patch.data_set if q.real == 0]
    ).with_obs_name("X")
    obs_z = sf.PauliMap.from_zs(
        [q for q in patch.data_set if q.imag == 0]
    ).with_obs_name("Z")
    return sf.StabilizerCode(patch, logicals=[(obs_x, obs_z)])


def make_round(code, swap=False):
    """One syndrome-extraction round with CX gates and measure qubits."""
    b = sf.ChunkBuilder(allowed_qubits=code.used_set)
    mxs = [t.measure_qubit for t in code.tiles if t.basis == "X"]
    mzs = [t.measure_qubit for t in code.tiles if t.basis == "Z"]
    b.append("RX", mxs)
    b.append("RZ", mzs)
    b.append("TICK")
    dxs = [-0.5 - 0.5j, 0.5 - 0.5j, -0.5 + 0.5j, 0.5 + 0.5j]
    dzs = [dxs[0], dxs[2], dxs[1], dxs[3]]
    if swap:
        dxs, dzs = dzs, dxs
    for k in range(4):
        b.append(
            "CX",
            [(m, m + dxs[k]) for m in mxs] + [(m + dzs[k], m) for m in mzs],
            unknown_qubit_append_mode="skip",
        )
        b.append("TICK")
    b.append("MX", mxs)
    b.append("MZ", mzs)
    for tile in code.tiles:
        b.add_flow(start=tile, measurements=[tile.measure_qubit])
        b.add_flow(end=tile, measurements=[tile.measure_qubit])
    for obs in code.flat_logicals:
        b.add_flow(start=obs, end=obs)
    return b.finish_chunk()


code_a = make_surface_code(3)
code_b = code_a.with_xz_flipped()

b = sf.ChunkBuilder(allowed_qubits=code_a.data_set)
b.append("H", code_a.data_set)
for tile in code_a.tiles:
    b.add_flow(start=tile, end=tile.to_pauli_map().with_xz_flipped())
for obs in code_a.flat_logicals:
    b.add_flow(start=obs, end=obs.with_xz_flipped())

h_chunks = {
    "Init X": code_a.transversal_init_chunk(basis="X"),
    "Round": make_round(code_a),
    "H": b.finish_chunk(),
    "Round XZ": make_round(code_b, swap=True),
    "Measure Z": code_b.transversal_measure_chunk(basis="Z"),
}
for chunk in h_chunks.values():
    chunk.verify()
print({name: len(chunk.flows) for name, chunk in h_chunks.items()})
```

Here the noise comes from a LoQS model rather than from stimflow. The chunk
circuits stay noiseless, `build_stim_model` builds a `DictNoiseModel` from them
and `dem_noise_model=` hands it to the decoder for its priors. The first call
builds the code without noise, only to get the gate set that the model needs.

```{code-cell} ipython3
P = 1e-3
bare = stimtools.build_stimflow_code(h_chunks)
loqs_model = stimtools.build_stim_model(
    bare,
    after_clifford_depolarization=P,
    after_reset_flip_probability=P,
    before_measure_flip_probability=P,
)
h_code = stimtools.build_stimflow_code(
    h_chunks, dem_noise_model=loqs_model, name="Transversal H"
)

h_sequence = [
    "Init X",
    "Round",
    "Round",
    "H",
    "Round XZ",
    "Round XZ",
    "Measure Z",
]
h_program = chunk_program(h_code, loqs_model, h_sequence)
h_results = engine.run(h_program, 100_000, outputs=["logical_error"])

# The same noise as a stimflow model, as the reference. It has no idle
# depolarization: separate LoQS instructions don't merge ticks across chunk
# boundaries, which would matter to a tick-dependent model.
h_nm = sf.NoiseModel(
    any_clifford_1q_rule=sf.NoiseRule(after={"DEPOLARIZE1": P}),
    any_clifford_2q_rule=sf.NoiseRule(after={"DEPOLARIZE2": P}),
    gate_rules={
        "R": sf.NoiseRule(after={"X_ERROR": P}),
        "RX": sf.NoiseRule(after={"Z_ERROR": P}),
    },
    any_measurement_rule=sf.NoiseRule(flip_result=P),
)
wrong, fraction = stim_logical_error(h_chunks, h_sequence, h_nm, 100_000)
report("stim and PyMatching, logical error", wrong)
report("StimEngine, logical error", h_results["logical_error"])
report("stim, detection fraction", fraction)
report("StimEngine, detection fraction", h_results["detectors"].mean(axis=1))
```

Keeping `H` as its own instruction lets a program aim a different noise model
at one logical operation without touching the rest of the circuit. A stack
entry's `"model"` key replaces the noise model for that instruction alone, so
this run makes the `H` far noisier and leaves the decoder's priors as they
were.

```{code-cell} ipython3
noisy_h_model = stimtools.build_stim_model(
    bare,
    after_clifford_depolarization=0.05,
    after_reset_flip_probability=P,
    before_measure_flip_probability=P,
)
noisy_sequence = [
    {"instruction": "H", "patch_label": "L0", "model": noisy_h_model}
    if name == "H"
    else name
    for name in h_sequence
]
noisy_program = chunk_program(h_code, loqs_model, noisy_sequence)
noisy_results = engine.run(noisy_program, 100_000, outputs=["logical_error"])
report("StimEngine, logical error with a noisy H", noisy_results["logical_error"])
```

Passing a per-chunk `Mapping` to `noise_model=` or `dem_noise_model=`, keyed by
chunk name, does the same at build time, and the decoder's priors follow. Use
the same `Chunk` under a second key, such as `"H (noisy)"`, to target a single
instance in the stack, since a chunk name always maps to one noise model.

A `sf.ChunkReflow` passed in the dictionary works the same way: it becomes an
instruction that touches no gate, so a code transition such as a patch shift
(`sf.transversal_code_transition_chunks`) is a few instructions in the stack.

## What's refused or not covered

- Stimflow's magic init and end chunks (`append_magic_init_chunk`,
  `append_magic_end_chunk`) write `OBSERVABLE_INCLUDE` lines with Pauli
  targets. LoQS rebuilds observables from the measurement record, which can't
  hold a Pauli term, so it refuses them with `NotImplementedError` rather than
  decode the wrong observable.
- `MPP` on the per-shot and dense states raises `NotImplementedError`; the
  batched path runs it, and `decomposed()` removes it from a noiseless chunk
  circuit.
- A `sf.ChunkLoop` as a value of the dictionary raises `TypeError`. Pass the
  loop's chunks individually and repeat them in the program stack.
- `wants_to_merge_with_next` and `wants_to_merge_with_prev` are ignored:
  separate LoQS instructions don't merge their ticks.
- Stimflow's viewers, 3D models and `transpile_to_z_basis_interaction_circuit`
  are untested here.

The refusal sections of [Coming from
STIM](shortcourse-comingfromstim.md#what-loqs-refuses) and [Batched STIM
Runs](batchedstim.md#what-it-refuses) list the rest.
