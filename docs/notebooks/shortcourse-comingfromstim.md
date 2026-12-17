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

# Coming from STIM

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/sandialabs/LoQS/{{ binder_branch }}?filepath=docs/notebooks/shortcourse-comingfromstim.ipynb)

This part of the short course is for people who already use
[Stim](https://github.com/quantumlib/Stim). It stands on its own: you don't
need the earlier pages.
It takes Stim's getting-started workflow (sample a circuit, add detectors and
noise, decode a repetition code and a surface code) and does each step in
LoQS, with the public helpers that turn a `stim.Circuit` into a LoQS program.
It then goes past what Stim can simulate: amplitude damping and a coherent
error on a dense state, and a feed-forward step whose circuit length depends on
the measurement outcomes. The sections are:

1. this introduction,
2. a circuit, sampled,
3. detectors and noise,
4. a repetition code, decoded,
5. throughput on `StimEngine`,
6. a surface code,
7. past Pauli noise on a dense state,
8. feed-forward that Stim can't write, and
9. what LoQS refuses.

You need the `stim` and `pymatching` extras (`pip install loqs[stim,pymatching]`).

Sections 2 to 6 are adapted from Stim's [getting-started
notebook](https://github.com/quantumlib/Stim/blob/main/doc/getting_started.ipynb)
by the quantumlib/Stim authors, which is licensed under the Apache License 2.0.
Its circuits and its `count_logical_errors` function are reused here; the text
and the LoQS code are changed or new.

## A circuit, sampled

Stim's first example is a Bell pair measured in the computational basis. We
build it, and sample it with Stim's own sampler.

```{code-cell} ipython3
import time

import numpy as np
import pymatching
import stim

from loqs.backends import STIMPhysicalCircuit, STIMQuantumState
from loqs.core import QuantumProgram
from loqs.core.instructions.builders import build_physical_circuit_instruction
from loqs.engines import StimEngine
from loqs.tools import stimtools


def rate_and_error(x):
    """Mean of per-shot values and its standard error."""
    x = np.asarray(x, dtype=float).ravel()
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


circuit = stim.Circuit(
    """
    H 0
    CNOT 0 1
    M 0 1
    """
)
sample = circuit.compile_sampler().sample(shots=10)
print(sample.astype(int))
```

The same circuit becomes a LoQS program in four pieces, one for each thing Stim
holds in a single object:

- the circuit is a `STIMPhysicalCircuit`, wrapped as an instruction by
  [build_physical_circuit_instruction](api:build_physical_circuit_instruction);
- the gate set, with whatever noise it carries, is a noise model from
  [build_stim_model](api:build_stim_model), which here is noiseless;
- the simulator is a [STIMQuantumState](api:STIMQuantumState), made by an
  `Init State` instruction;
- the sampler's output is the program's result, one `History` per shot (see
  [HistoryResults](api:HistoryResults)), which
  [stim_record_from_outcomes](api:stim_record_from_outcomes) turns back into
  Stim's arrays of measurements and detectors.

```{code-cell} ipython3
instruction = build_physical_circuit_instruction(
    STIMPhysicalCircuit(circuit, suppress_tick_warning=True), name="Bell"
)
program = QuantumProgram(
    [{"instruction": "Init State", "state": 2, "qubit_labels": [0, 1]}, instruction],
    default_noise_model=stimtools.build_stim_model(circuit),
    state_type=STIMQuantumState,
    default_base_seed=1,
)
results = program.run(10, verbose=False)
record = stimtools.stim_record_from_outcomes(circuit, results)
print(record.measurements.astype(int))
```

In both, the two qubits agree in every shot.

```{code-cell} ipython3
print(np.all(sample[:, 0] == sample[:, 1]))
print(np.all(record.measurements[:, 0] == record.measurements[:, 1]))
```

## Detectors and noise

Stim's next example adds a bit-flip error before the measurement and a
detector that compares the two outcomes. A detector fires when the outcomes
disagree, which an error on exactly one qubit causes, so the detection rate is
`2 * 0.2 * 0.8 = 0.32`. We compare Stim's detector sampler with a 2,000-shot
LoQS run, as a rate with its standard error.

```{code-cell} ipython3
noisy_bell = stim.Circuit(
    """
    H 0
    CNOT 0 1
    X_ERROR(0.2) 0 1
    M 0 1
    DETECTOR rec[-1] rec[-2]
    """
)
stim_det = noisy_bell.compile_detector_sampler(seed=1).sample(2000)
rate, err = rate_and_error(stim_det)
print(f"stim: {rate:.3f} +/- {err:.3f}")

instruction = build_physical_circuit_instruction(
    STIMPhysicalCircuit(noisy_bell, suppress_tick_warning=True), name="Bell"
)
program = QuantumProgram(
    [{"instruction": "Init State", "state": 2, "qubit_labels": [0, 1]}, instruction],
    default_noise_model=stimtools.build_stim_model(noisy_bell),
    state_type=STIMQuantumState,
    default_base_seed=1,
)
results = program.run(2000, verbose=False)
loqs_det = stimtools.stim_record_from_outcomes(noisy_bell, results).detectors
rate, err = rate_and_error(loqs_det)
print(f"loqs: {rate:.3f} +/- {err:.3f}")
```

The circuit's own noise lines, here `X_ERROR(0.2)`, run on the STIM state as
written. That is what the `UserWarning` above says, and it is expected: LoQS
tells you the circuit carries noise of its own, on top of whatever the noise
model adds. The model from `build_stim_model(noisy_bell)` adds none here,
because it is built from the circuit's gates and no noise arguments, so the
rate is Stim's.

## A repetition code, decoded

Stim's sections on decoding use a generated repetition-code memory experiment,
and a function that samples it, decodes the detection events with PyMatching
and counts the shots whose logical observable was decoded wrongly.

```{code-cell} ipython3
def count_logical_errors(circuit, num_shots, seed=None):
    """Logical errors Stim's sampler and PyMatching see in `num_shots`."""
    sampler = circuit.compile_detector_sampler(seed=seed)
    detection_events, observable_flips = sampler.sample(
        num_shots, separate_observables=True
    )
    matcher = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    predictions = matcher.decode_batch(detection_events)
    return int(np.any(predictions != observable_flips, axis=1).sum())


rep = stim.Circuit.generated(
    "repetition_code:memory",
    rounds=25,
    distance=9,
    before_round_data_depolarization=0.04,
    before_measure_flip_probability=0.01,
)
num_shots = 1000
errors = count_logical_errors(rep, num_shots, seed=1)
print(f"stim: {errors} logical errors in {num_shots} shots")
```

[build_stim_memory_code](api:build_stim_memory_code) splits a memory circuit at
its `REPEAT` block into four instructions of a [QECCode](api:QECCode):

- `Prep`, the operations before the block (data initialization and the first
  round),
- `Syndrome Extraction`, one pass through the block's body,
- `Final Measure`, the operations after it (the data readout and the final
  detectors), and
- `Decoder`, which decodes a whole run with a PyMatching decoder built from the
  circuit's detector error model.

The program decides how many rounds to run by how many `Syndrome Extraction`
instructions it stacks, and the decoder follows.

```{code-cell} ipython3
# The noise is embedded in the circuit, so the decoder's priors come from it
# (no `dem_circuit`, which section 6 needs).
code = stimtools.build_stim_memory_code(rep)
qubits = code.template_qubits

stack = [
    {"instruction": "Init State", "state": len(qubits), "qubit_labels": qubits},
    {"instruction": "Init Patch Rep", "new_patch_label": "L0", "qubits": qubits},
    ("Prep", "L0"),
    # Stim's `rounds=25` counts the round inside `Prep`, so 24 more here.
    *[("Syndrome Extraction", "L0")] * 24,
    ("Final Measure", "L0"),
    # Infers the round count from each shot's outcomes.
    ("Decoder", "L0"),
]
program = QuantumProgram(
    stack,
    default_noise_model=stimtools.build_stim_model(rep),
    state_type=STIMQuantumState,
    patch_types={"Rep": code},
    default_base_seed=1,
)
run_shots = 200
start = time.perf_counter()
results = program.run(run_shots, verbose=False)
run_time = time.perf_counter() - start

logical = np.array(
    [
        shot[-1]
        for shot in results.collect_shot_data(
            "logical_error", "all", strip_none_entries=True
        )
    ],
    dtype=float,
)
print(f"loqs: {int(logical.sum())} logical errors in {len(logical)} shots")

record = stimtools.stim_record_from_outcomes(rep, results)
print(f"detection fraction: {record.detectors.mean():.4f}")
```

A circuit with no `REPEAT` block, such as a short experiment, doesn't split
this way; it runs as one instruction, with
[build_stim_decoder_instruction](api:build_stim_decoder_instruction) as its
decoder.

## Throughput on `StimEngine`

[QuantumProgram.run](api:QuantumProgram.run) walks the instruction stack for
every shot and keeps a `History` of each. [StimEngine](api:StimEngine) samples
all the shots at once and keeps only the outputs you declare. Here is the same
program on the engine, next to Stim's own count, and what each way of running
it costs per shot.

```{code-cell} ipython3
shots = 100_000

# The same program, all shots at once, keeping only `logical_error`.
start = time.perf_counter()
engine_results = StimEngine().run(program, shots, outputs=["logical_error"])
engine_time = time.perf_counter() - start

start = time.perf_counter()
stim_errors = count_logical_errors(rep, shots, seed=1)
stim_time = time.perf_counter() - start

rate, err = rate_and_error(engine_results["logical_error"])
stim_rate = stim_errors / shots
stim_err = np.sqrt(stim_rate * (1 - stim_rate) / shots)
print(f"StimEngine: {rate:.5f} +/- {err:.5f}")
print(f"stim:       {stim_rate:.5f} +/- {stim_err:.5f}")

# The per-shot run is the previous section's.
print()
print("run                    time per shot   shots per second")
for name, seconds, n in [
    ("stim", stim_time, shots),
    ("StimEngine (batched)", engine_time, shots),
    ("QuantumProgram.run", run_time, run_shots),
]:
    print(f"{name:<22} {seconds / n * 1e6:10.1f} us   {n / seconds:14,.0f}")
```

Stim is the floor. The engine's batched path adds LoQS's classical steps, the
decoder here, on top of Stim's sampler. `QuantumProgram.run` pays for a full
`History` per shot, which is what lets the same program run on a dense state
or with an instruction that reads its outcomes, as the next sections do. The
engine has a per-shot fast path in between, for programs whose instruction
order changes from shot to shot; the feed-forward section times it.

The two LoQS runs agree in distribution, not shot for shot. An engine result
keeps no histories, so read its `measurements` and `detectors` arrays directly
(`engine_results["detectors"]`) rather than through
`stimtools.stim_record_from_outcomes`. The [Batched STIM Runs](batchedstim.md)
tutorial covers the engine, and the [seeding
section](workflow.md#seeding-rng-for-undeterminate-measurement-outcomes) of the
Workflow tutorial covers the seeds.

## A surface code

Stim's last decoding example is a rotated surface code with all four of its
noise arguments. It converts the same way and runs on the engine against Stim.

```{code-cell} ipython3
p = 0.001
surface_noise = dict(
    after_clifford_depolarization=p,
    after_reset_flip_probability=p,
    before_measure_flip_probability=p,
    before_round_data_depolarization=p,
)
surface = stim.Circuit.generated(
    "surface_code:rotated_memory_z", rounds=9, distance=3, **surface_noise
)


def surface_program(code, model):
    qubits = code.template_qubits
    stack = [
        {"instruction": "Init State", "state": len(qubits), "qubit_labels": qubits},
        {
            "instruction": "Init Patch Surface",
            "new_patch_label": "L0",
            "qubits": qubits,
        },
        ("Prep", "L0"),
        *[("Syndrome Extraction", "L0")] * 8,
        ("Final Measure", "L0"),
        ("Decoder", "L0"),
    ]
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=STIMQuantumState,
        patch_types={"Surface": code},
        default_base_seed=1,
    )


def compare(program, noisy_circuit):
    res = StimEngine().run(program, shots, outputs=["logical_error"])
    rate, err = rate_and_error(res["logical_error"])
    stim_rate = count_logical_errors(noisy_circuit, shots, seed=1) / shots
    stim_err = np.sqrt(stim_rate * (1 - stim_rate) / shots)
    print(f"StimEngine: {rate:.5f} +/- {err:.5f}")
    print(f"stim:       {stim_rate:.5f} +/- {stim_err:.5f}")


# The noise lives in the circuit, which the STIM state runs as written.
surface_code = stimtools.build_stim_memory_code(surface)
compare(surface_program(surface_code, stimtools.build_stim_model(surface)), surface)
```

A dense state can't run a circuit's noise lines, so the next section puts the
noise in the LoQS model instead. Here is that flow on the same experiment.

```{code-cell} ipython3
# `before_round_data_depolarization` isn't attached to a gate, so
# `build_stim_model` has no argument for it; only the STIM state can run it,
# as a circuit noise line. Keep the other three.
gate_noise = {
    k: v for k, v in surface_noise.items() if k != "before_round_data_depolarization"
}

# The converted circuit is noiseless, and the noise goes in the model.
ideal = stim.Circuit.generated("surface_code:rotated_memory_z", rounds=9, distance=3)
model = stimtools.build_stim_model(ideal, **gate_noise)

# A noiseless circuit has no noise to build a detector error model from, so
# the decoder takes its priors from `dem_circuit`, a noisy copy.
noisy = stim.Circuit.generated(
    "surface_code:rotated_memory_z", rounds=9, distance=3, **gate_noise
)
model_code = stimtools.build_stim_memory_code(ideal, dem_circuit=noisy)

# Stim runs the circuit with the same three arguments.
compare(surface_program(model_code, model), noisy)
```

## Past Pauli noise: a dense state

Everything so far is Pauli noise on a stabilizer state, which is all Stim can
simulate. LoQS also has dense states, which take any channel, and a converted
code runs on them too. We use the distance-3 repetition code at `rounds=5`,
small enough for a statevector.

```{code-cell} ipython3
from loqs.backends import NumpyStatevectorQuantumState

# Only for the decoder's priors (`dem_circuit`): the dense noise comes later.
noise = dict(
    after_clifford_depolarization=0.005,
    after_reset_flip_probability=0.005,
    before_measure_flip_probability=0.005,
)
ideal = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=5)
noisy = stim.Circuit.generated(
    "repetition_code:memory", distance=3, rounds=5, **noise
)


def memory_program(code, model, state_type, rounds=4, middle=()):
    """A patch stack of `rounds` extraction rounds, then `middle` instructions."""
    qubits = code.template_qubits
    stack = [
        {"instruction": "Init State", "state": len(qubits), "qubit_labels": qubits},
        {"instruction": "Init Patch Mem", "new_patch_label": "L0", "qubits": qubits},
        ("Prep", "L0"),
        *[("Syndrome Extraction", "L0")] * rounds,
        *middle,
        ("Final Measure", "L0"),
        ("Decoder", "L0"),
    ]
    return QuantumProgram(
        stack,
        default_noise_model=model,
        state_type=state_type,
        patch_types={"Mem": code},
        default_base_seed=1,
    )
```

A code converted from the noisy circuit is refused on a dense state:

```{code-cell} ipython3
:tags: [raises-exception]

# Dense states can't run a circuit's own noise lines.
noisy_code = stimtools.build_stim_memory_code(noisy)
memory_program(
    noisy_code, stimtools.build_stim_model(noisy), NumpyStatevectorQuantumState
).run(1, verbose=False)
```

So the noise moves into the model, and two more things change: idles get a
gate to carry noise, and the model gets non-Pauli channels.

```{code-cell} ipython3
from loqs.core import QECCode


def pad_idles(code):
    """A copy of `code` whose circuit instructions have `I` on every idle."""
    instructions = dict(code.instructions)
    for key in ("Prep", "Syndrome Extraction", "Final Measure"):
        # A converted instruction is an ordinary circuit instruction: pad its
        # circuit and rebuild it.
        padded_circuit = code.instructions[key].data["circuit"].copy()
        padded_circuit.pad_single_qubit_idles_by_duration_inplace(
            {1: "I"}, {}, default_duration=1
        )
        instructions[key] = build_physical_circuit_instruction(
            padded_circuit, name=key
        )
    # The old `Decoder` is kept: `I` writes no record bit, and the priors stay
    # Pauli, from `dem_circuit`, whatever the model does.
    return QECCode(
        instructions,
        code.template_qubits,
        code.template_data_qubits,
        name="padded",
    )


# A Stim circuit has no idles, and amplitude damping needs a gate to act on.
code = pad_idles(stimtools.build_stim_memory_code(ideal, dem_circuit=noisy))
```

```{code-cell} ipython3
from loqs.backends.reps import KrausGateRep, StimCircuitGateRep


def dense_model(circuit, gamma, theta):
    """Amplitude damping on `I` and a coherent error after `CX`."""
    model = stimtools.build_stim_model(
        circuit + stim.Circuit("I 0"), gaterep=KrausGateRep
    )
    model.gate_dict["I"] = KrausGateRep.from_amplitude_damping(gamma, 0)
    # RX(theta) on both qubits after each CX, as one Kraus operator.
    c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
    rx = np.array([[c, s], [s, c]])
    cx = model.gate_dict["CX"].kraus_operators[0][0]
    model.gate_dict["CX"] = KrausGateRep([(np.kron(rx, rx) @ cx, 1.0)], (0, 1))
    return model


def twin_model(circuit, gamma, theta):
    """The Pauli twirl of `dense_model`'s channels, for the STIM state."""
    model = stimtools.build_stim_model(circuit + stim.Circuit("I 0"))
    # Twirled amplitude damping is a Pauli channel.
    px = gamma / 4
    pz = (2 - gamma - 2 * np.sqrt(1 - gamma)) / 4
    model.gate_dict["I"] = StimCircuitGateRep(
        f"PAULI_CHANNEL_1({px}, {px}, {pz}) 0", ()
    )
    # Twirled RX(theta) is an X flip with probability sin(theta/2)**2.
    flip = np.sin(theta / 2) ** 2
    model.gate_dict["CX"] = StimCircuitGateRep(f"CX 0 1\nX_ERROR({flip}) 0 1", ())
    return model
```

```{code-cell} ipython3
def detection_and_logical(results):
    """Detection fraction and logical error rate, each with a standard error."""
    detectors = np.array(
        [
            np.mean(shot[-1])
            for shot in results.collect_shot_data(
                "detectors", "all", strip_none_entries=True
            )
        ]
    )
    logical = [
        shot[-1]
        for shot in results.collect_shot_data(
            "logical_error", "all", strip_none_entries=True
        )
    ]
    return rate_and_error(detectors), rate_and_error(logical)


def twin_detection_and_logical(results):
    detectors = results["detectors"].mean(axis=1)
    return rate_and_error(detectors), rate_and_error(results["logical_error"])


print("(gamma, theta)  state   detection fraction   logical error rate")
for gamma, theta in [(0.02, 0.0), (0.0, 0.2), (0.02, 0.2)]:
    # 2,000 dense shots against 100,000 shots of the twin on the engine.
    dense = memory_program(
        code, dense_model(ideal, gamma, theta), NumpyStatevectorQuantumState
    ).run(2000, verbose=False)
    twin = StimEngine().run(
        memory_program(code, twin_model(ideal, gamma, theta), STIMQuantumState),
        100_000,
        outputs=["logical_error"],
    )
    for name, (det, ler) in [
        ("dense", detection_and_logical(dense)),
        ("twin ", twin_detection_and_logical(twin)),
    ]:
        print(
            f"({gamma}, {theta})".ljust(15)
            + f" {name}  {det[0]:.4f} +/- {det[1]:.4f}"
            + f"    {ler[0]:.4f} +/- {ler[1]:.4f}"
        )
```

The table shows three relations, and they're the point of the dense state.
Damping alone fires no detector on this memory: the data sit in the all-zeros
state, which damping leaves alone, while its twirl predicts some. The coherent
error alone fires more detectors than its twirl. With both, the twirl's logical
error rate comes out above the true one. The twirl gets the channels' average
effect, not what they do to the state.

The same recipe runs on a surface code:

```{code-cell} ipython3
# Distance 3, X basis, 17 qubits on the `(0.02, 0.2)` dense model.
surface_ideal = stim.Circuit.generated(
    "surface_code:rotated_memory_x", distance=3, rounds=5
)
surface_noisy = stim.Circuit.generated(
    "surface_code:rotated_memory_x", distance=3, rounds=5, **noise
)
surface_code = pad_idles(
    stimtools.build_stim_memory_code(surface_ideal, dem_circuit=surface_noisy)
)
surface_dense = memory_program(
    surface_code,
    dense_model(surface_ideal, 0.02, 0.2),
    NumpyStatevectorQuantumState,
)
# Sized for the docs build, not for statistics: it shows the recipe runs.
dense_shots = 30
start = time.perf_counter()
surface_results = surface_dense.run(dense_shots, verbose=False)
per_shot = (time.perf_counter() - start) / dense_shots
det, _ = detection_and_logical(surface_results)
print(f"detection fraction {det[0]:.4f} +/- {det[1]:.4f}")
print(f"{per_shot * 1e3:.0f} ms per shot")
```

## Feed-forward that Stim can't write

Stim's feed-forward is a Pauli controlled by one record bit, and a Stim circuit
has a fixed length. In LoQS an instruction can read everything measured so far
and decide what runs next. `Extract Until Quiet` repeats syndrome extraction
until two rounds in a row agree, so the number of rounds depends on the
outcomes.

```{code-cell} ipython3
from loqs.core import Frame, Instruction
from loqs.internal import Serializable


def extract_until_quiet(measurement_outcomes, stack, patch_label, max_rounds):
    # The frames that hold outcomes are the rounds so far.
    rounds = [frame for frame in measurement_outcomes if frame]
    # Two rounds agree, or the cap is hit: stop and record the count.
    if rounds[-1] == rounds[-2] or len(rounds) >= max_rounds:
        return Frame({"rounds_run": len(rounds)})
    # Otherwise push one more round and this check onto the stack.
    more = [("Syndrome Extraction", patch_label), ("Extract Until Quiet", patch_label)]
    return Frame({"stack": stack.insert_instructions(0, more)})


quiet = Instruction(
    extract_until_quiet,
    data={"max_rounds": 8},
    param_priorities={
        "measurement_outcomes": ["history[all]"],
        "stack": ["history[-1]"],
        "patch_label": ["label"],
    },
    name="Extract Until Quiet",
    serialized_apply_fn=Serializable.serialize_function(extract_until_quiet),
)
adaptive_code = QECCode(
    {**code.instructions, "Extract Until Quiet": quiet},
    code.template_qubits,
    code.template_data_qubits,
    name="adaptive",
)
middle = [("Extract Until Quiet", "L0")]
```

The program runs unchanged on both states, with section 7's `(0.02, 0.2)`
models.

```{code-cell} ipython3
# Prep, two rounds, then extract until quiet. The converted decoder still
# decodes every shot: it reads the round count from each shot's outcomes.
dense_program = memory_program(
    adaptive_code,
    dense_model(ideal, 0.02, 0.2),
    NumpyStatevectorQuantumState,
    rounds=2,
    middle=middle,
)
dense_ff_shots = 500
start = time.perf_counter()
dense = dense_program.run(dense_ff_shots, verbose=False)
dense_ff_time = time.perf_counter() - start

rounds_run = [
    shot[-1]
    for shot in dense.collect_shot_data("rounds_run", "all", strip_none_entries=True)
]
values, counts = np.unique(rounds_run, return_counts=True)
print("dense, rounds run:", dict(zip(values.tolist(), counts.tolist())))
_, ler = detection_and_logical(dense)
print(f"dense logical error rate {ler[0]:.4f} +/- {ler[1]:.4f}")
```

```{code-cell} ipython3
twin_program = memory_program(
    adaptive_code,
    twin_model(ideal, 0.02, 0.2),
    STIMQuantumState,
    rounds=2,
    middle=middle,
)

# The stack changes from shot to shot, so the engine takes its per-shot fast
# path: no `detectors`, and records of different lengths, read with `records`.
fast_shots = 2000
start = time.perf_counter()
fast = StimEngine().run(twin_program, fast_shots, outputs=["logical_error"])
fast_time = time.perf_counter() - start

lengths = [len(m) for m in fast.records("measurements")]
values, counts = np.unique(lengths, return_counts=True)
print("engine, record lengths:", dict(zip(values.tolist(), counts.tolist())))
rate, err = rate_and_error(fast["logical_error"])
print(f"engine logical error rate {rate:.4f} +/- {err:.4f}")

# The twin through `QuantumProgram.run` too, for its time per shot.
twin_shots = 500
start = time.perf_counter()
twin_program.run(twin_shots, verbose=False)
twin_time = time.perf_counter() - start

print()
print("run                               time per shot")
for name, seconds, n in [
    ("dense, QuantumProgram.run", dense_ff_time, dense_ff_shots),
    ("STIM state, QuantumProgram.run", twin_time, twin_shots),
    ("StimEngine (fast path)", fast_time, fast_shots),
]:
    print(f"{name:<32} {seconds / n * 1e6:10.1f} us")
```

The fast path runs each shot's own stack on a bare Stim simulator and each
classical step once per shot, so it sits between the batched path and
`QuantumProgram.run`. [Batched STIM
Runs](batchedstim.md#the-per-shot-fast-path) covers it.

## What LoQS refuses

Every Stim construct that LoQS can't run raises an error that says so, and none
is dropped silently. The main ones, with the way round each:

- **Joint measurements** (`MPP`, `MXX`, `MYY`, `MZZ`) on every per-shot state
  raise `NotImplementedError`. `StimEngine`'s batched path runs `MPP`, with
  `MXX`, `MYY` and `MZZ` written as `MPP`. On a noiseless circuit,
  `stim.Circuit.decomposed()` rewrites them into single-qubit gates; LoQS never
  applies it for you, since it drops the noise arguments.
- **`rec`-controlled Paulis** on the dense states and the engine's fast path
  raise `NotImplementedError`. The STIM state and the engine's batched path run
  them.
- **Inverted targets** (`M !0`), **circuit noise lines** and **measurement
  arguments** (`M(0.01)`) on the dense states raise `NotImplementedError`. The
  STIM state runs all three; for a dense state, move the noise into the model,
  as in the dense section above.
- **A memory circuit with no `REPEAT` block** raises `ValueError` from
  `build_stim_memory_code` (Stim's `generated` makes one from `rounds >= 3`).
  Run a short circuit as a single instruction, with
  [build_stim_decoder_instruction](api:build_stim_decoder_instruction).
- **A decoder for a noiseless circuit with no `dem_circuit`** raises
  `ValueError`: there is no noise to build the detector error model from, so
  pass the noisy circuit as `dem_circuit`.
- **`stim_record_from_outcomes`** on an outputs-only engine result, or on a
  circuit with `MPP`, raises an error. Read the engine's own arrays for the
  first.
- **A Pauli-target `OBSERVABLE_INCLUDE`** (`OBSERVABLE_INCLUDE(0) X1 X2 X3`)
  raises `NotImplementedError` from the converter, the decoder builders and
  `StimEngine`. LoQS rebuilds observables from the measurement record, which
  can't hold a Pauli term; write the observable with `rec` targets.

The [Batched STIM Runs](batchedstim.md) tutorial has a section on what the
engine refuses, with the cases that raise. [Stimflow Chunks in
LoQS](stimflow.md) turns stimflow chunks into LoQS instructions with
`build_stimflow_code`, `MPP` rounds included.
