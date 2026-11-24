# Model B — disposition of `qslc/tests/independent_sim/isa_sim.py`

This file records what "model B" is, why it diverged from every other leg on 410 of the 1143
executed instructions, and what was done about it. It is the answer to the standing instruction
*"Do not leave it silently wrong."*

## Verdict

**Live, and converged — not retired.** Retiring it was never an option (see "Who depends on
it"), and it was not a case of a model being on the wrong side of a semantic dispute. It was a
**missing implementation resting on a false premise about the reference simulator**.

## What it is

From its own docstring (`isa_sim.py:2-13`):

> `isa_sim.py - independent QIS-1 instruction semantics + execution model.`
> `1. INSTRUCTION SEMANTICS (execute_instruction).  Written from the semantic column of`
> `   docs/QIS_ISA_SPEC.md section 2.  Where the spec gives only a one-line gloss ... the exact`
> `   formula is not derivable from the document; for those instructions the reference source`
> `   qslc/src/sim.rs was consulted and the row is tagged source="spec+sim.rs" ... Nothing here`
> `   is a line-by-line transcription: every op is re-derived with explicit u32/u64/u16`
> `   wrapping, signed offsets and float rounding.`

So B's contract is *"re-derive from the spec; consult `sim.rs` only where the spec is a gloss"*.
It also ships two execution cores (`PipelinedCore`, `SequentialCore`) and an explicit coverage
table (`IMPLEMENTATION` / `SKIPPED` / `implemented()` / `skipped()`).

## Who depends on it — it is load-bearing

| consumer | dependency | consequence of removal |
|---|---|---|
| `qslc/tests/independent_sim/crosscheck.py` | `import isa_sim`; monkey-patches `isa_sim.execute_instruction`; calls `isa_sim.implemented()` / `.skipped()`; builds `PipelinedCore`/`SequentialCore` | breaks **gate 3** (240 scanned / 157 compared / 157 agree) |
| `qslc/tests/independent_sim/rtl_crosscheck.py` | `import isa_sim`; `_py_state()` is the Python leg of the three-way comparison | breaks **gate 4** (26 / 19 measured / 19 agreed) |
| `papers/OOPSLA2027R1_QSL/extern/run_external_validation.py` | `run_model_b()` — the `B` column of the pairwise matrix | loses a column of `EXTERNAL_VALIDATION*.json` |
| `docs/QIS_ISA_SPEC.md` appendix A | names it alongside `nostos/vqpu/qsyn.py` as where the QSYN 10 have executable semantics | the spec's own claim becomes false |

Two independent gates import it, so "retire it" would have meant deleting the Python leg of both.
That is why the disposition had to be convergence.

## The divergence, and its actual cause

`A_vs_B = 726/1143`, `B_vs_EXT = B_vs_RTL = 733/1143` in the frozen artifact. Per operation:

| op | vectors | B agreed | A agreed | B max abs diff |
|---|---|---|---|---|
| `qcos` | 39 | **0** | 39 | 65486 |
| `qexp` | 39 | **0** | 39 | 65486 |
| `qsin` | 39 | 3 | 39 | 65486 |
| `qload` | 12 | 1 | 12 | 4095 |
| `qfft` | 39 | 2 | 39 | 65535 |
| `qifft` | 39 | 2 | 11 | 65535 |
| `qrd` | 39 | 14 | 38 | 65535 |
| `qrn` | 234 | 86 | 234 | 65278 |
| `qenergy` | 39 | (gpr) 3 | (gpr) 39 | — |
| `qphase` | 39 | (gpr) 37 | (gpr) 39 | — |
| `wconv` | 156 | **156** | 156 | 0 |
| `watt` | 156 | **156** | 156 | 0 |
| `wpool` | 234 | **234** | 234 | 0 |
| `wnorm` | 39 | **39** | 39 | 0 |

The shape is the diagnosis: B is **perfect on the entire WOP family** (585/585) and wrong across
the QOP extension family. That is not the signature of an arithmetic disagreement; it is the
signature of an unimplemented opcode range.

The cause, in the file (`isa_sim.py:668-673`, before the fix):

```python
SEMANTICS.update({
    # QOP 扩展族：Rust 参考对其显式 no-op（见 sim.rs execute 臂）。
    0x01: ("qload", _noop), 0x02: ("qfft", _noop), 0x03: ("qifft", _noop),
    0x05: ("qsin", _noop), 0x06: ("qcos", _noop), 0x07: ("qexp", _noop),
    0x09: ("qenergy", _noop), 0x0A: ("qphase", _noop),
    0x0B: ("qrd", _noop), 0x0D: ("qrn", _noop),
```

The comment translates as *"QOP extension family: the Rust reference explicitly no-ops them (see
the `sim.rs` execute arm)."* **That is false.** `qslc/src/sim.rs` implements all ten:

| op | `sim.rs` lines | | op | `sim.rs` lines |
|---|---|---|---|---|
| QENERGY | 1040-1045 | | QSIN/QCOS | 1109-1118 |
| QRN | 1046-1053 | | QEXP | 1119-1126 |
| QFFT/QIFFT | 1055-1108 | | QPHASE | 1127-1134 |
| | | | QRD | 1136-1146 |

A second claim stood beside it, in `SKIPPED`: *"no encoding in the 45-instruction SSOT; the
reference decoder also rejects these opcodes (unknown opcode)"* — also false.
`qis_rtl/qis_pkg.vh` v3.4 allocates `0x01`-`0x0D` and `qis_rtl/qis_decoder.v` covers all 73
`OP_*` macros. The "45" is the v3.3 **documentation** surface; the **encoding** surface is 82
instructions / 18 families, now derived in `infra/ssot_check.py:derive_isa_counts()`.

So B was wrong for a reason that had nothing to do with semantics: it declined to implement ten
opcodes because it believed another artefact did not implement them either.

The `_noop` bodies also explain the accidental agreements. A no-op leaves the field untouched, so
B "agreed" whenever the reference happened to leave the state effectively unchanged — 141 of the
558 extension vectors, which is exactly `726 - 585`.

## What was changed

The ten opcodes are now implemented (`isa_sim.py`, the "v3.5 QOP extension family" block above
`SEMANTICS.update`), following the file's existing style: explicit 16-bit masking, a local `_s16`
reinterpretation helper, and one function per op. The readings are the **adjudicated** ones — what
`qis_rtl/qis_qext2.v:1-8` requires and what `qis_rtl_v35/qis_qext2.v` now realises. The three ops
whose as-coded v3.4 hardware contradicted that banner (`qifft`'s 12-bit slice, `qphase`'s unsigned
4-lane reduction, `qrd`'s wrapping metric) carry the clause citations in their docstrings; the full
arbitration is in `qis_rtl_v35/README.md`.

The two false claims are gone. `SKIPPED` is now empty, so the file's coverage table and its
behaviour finally agree: every opcode it declares `"status": "implemented"` has real semantics.

## Verification

| check | result |
|---|---|
| `.qsl_probe_model_b.py` — all ten ops on a field with signs, ties, wrap and the `0x8000` corner | 10/10 ops agree with the adjudicated reference |
| `EXTERNAL_VALIDATION_v35.json` → `pairwise_agreement.agreement_counts.B_vs_EXT` | 1143/1143 (was 733/1143 on the frozen pair) |
| `EXTERNAL_VALIDATION_v35.json` → `...B_vs_RTL` | 1143/1143 |
| gate 3 `indep/crosscheck.py` | 240 scanned / 157 compared / 157 agree / PASS |
| gate 4 `independent_sim/rtl_crosscheck.py --limit 40` | 26 total / 19 measured / 19 agreed / 0 disagreed / 7 unavailable |

Note on the frozen comparison: `B_vs_EXT` **falls** from 733 to 726 when the frozen artifact is
compared against the corrected `EXT`. That is expected and is not a regression in B: the as-coded
`EXT` reproduced three hardware defects, and B used to match 7 of those defective vectors by
accident. Once `EXT` is corrected, matching a defect is no longer possible. The relevant number
for B's correctness is `B_vs_EXT` against the corrected reference, and that is 1143/1143.
