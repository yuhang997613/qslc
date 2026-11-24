# Weave QSLC — the QSL → QIS compiler

[![CI](https://github.com/yuhang997613/weave-qslc/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/weave-qslc/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Part of the **WeaveSummer** research portfolio — [all repositories](https://github.com/yuhang997613?tab=repositories).

A standalone Rust compiler for **QSL**, the source language of the WeaveSummer
wave-domain compute stack. It lowers QSL through four intermediate
representations to **QIS2**, the binary container consumed by the reference
simulator and by the project's RTL, and it ships that simulator.

The crate is a single library (`qslc`) plus one binary (`qslc`). It has **no
third-party dependencies** — everything is built on `std` — so it compiles and
runs offline from a bare Rust toolchain.

```
QSL (.qs) ──► Lexer ──► Parser ──► HIR ──► MIR ──► LIR ──► Emitter ──► QIS2 (.qis2)
                                                    │
                                                    └──► Simulator (decode, pipeline, dump/VCD)
```

## Status at a glance

| Check | Result |
|---|---|
| `cargo metadata --no-deps` | **pass** (exit 0, 1 workspace package) |
| `cargo test` | **154 passed, 1 failed, 0 ignored** (155 total) |
| `cargo run -- --help` | **pass** (exit 0) |
| demo compile + simulate | **pass** (93-byte QIS2, 8 instructions, 12 cycles) |
| `python verify.py` | **PASS** (provenance, Python compile, README links) |
| `cargo fmt --check` | **fail** — not runnable on this toolchain (no `rustfmt` component); `cargo +nightly fmt --check` reports diffs in all 12 source files |

The single failing test is
`mir::tests::test_bennett_end_to_end_on_real_programs`: it reads
`<repo-root>/papers/*/qsl_gate_v3.qs`, a corpus file that lives in the
WeaveSummer monorepo and is **not** part of this slice. It is an environment
failure, not a compiler failure; every other test, including the end-to-end
compile → load-bytes-back → simulate witnesses, passes. Details and the exact
reproduction are in [docs/REVIEW.md](docs/REVIEW.md).

## What QSL and QIS are

**QSL** is a small, statement-oriented DSL. A program is a set of `fn`
definitions plus optional top-level statements. The grammar implemented in
`qslc/src/ast.rs` supports:

- `let name: type = expr;` bindings with optional type hints (`wave`, `wave2d`,
  `scalar`, `qubit`, `mem`, `float2/3/4`, `floatNxM`, textures, samplers, …),
- `if (cond) { … } else { … }`, `while (cond) { … }`, `loop { … }`,
- `return expr;`, `barrier;`, `discard;`, assignment and expression statements,
- a pipeline operator: `data |> watt(8) |> wpool(2)`,
- stage/attribute annotations: `@vertex`, `@fragment`/`@pixel`, `@compute`,
  `@raygen`, `@closesthit`, `@miss`, `@anyhit`, `@intersection`,
  `@builtin(position|uv|…)` on parameters or `let` declarations.

Builtin calls are the language's substance. They are grouped by the hardware
domain they touch, and the groups are visible throughout the pipeline:
quantum (`qq`, `qft`, `qwt`, `qent`, `qload`, `qfft`, `qifft`, `qsin`, `qcos`,
`qexp`, `qenergy`, `qphase`, `qrd`, `qrn`), photonic (`pop_poe`, `pop_ptr`,
`pop_pqc`), magnetic/MoE (`msp`, `mrt`, `mac`, `mma`), entropy tunnelling
(`ttc`, `ttm`, `ttq`), electromagnetic-quantum (`emq_rabi`, `emq_cpmg`), wave
field operations (`wconv`, `watt`, `wpool`, `wnorm`, `wshift`, `wsum`, `xacc`,
plus 2-D/EW variants), the graphics pipeline (`wtex`, `wgeo`, `wrt`, `wrop`,
`wdepth`, `wcb`, `wsync`, `wpres`, `wblt`), security/PQC (`sec_hmac`,
`sec_intent`, `sec_filter`, `pqc_kem`, `pqc_sign`, `qkd_detect`) and the hybrid
radix family (`hyb_hadd`, `hyb_hmul`, `hyb_hmac`, `hyb_hpack`, `hyb_hunpack`,
`hyb_h2log`).

**QIS-1** is the instruction set the compiler targets; **QIS2** is its binary
container (`QIS2` magic, version `0x0300`, 32-bit control words, optional
32-bit immediate payload words, a symbol table and a checksum). The container
is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#6-the-qis2-container).
The simulator in `qslc/src/sim.rs` executes QIS2 directly, which is how the
repository tests the compiler end to end without any hardware.

## Repository layout

| Path | What it is |
|---|---|
| `qslc/src/token.rs` | lexer, keyword/operator table, lexical diagnostics |
| `qslc/src/ast.rs` | AST, recursive-descent parser, attribute/stage validation |
| `qslc/src/hir.rs` | high-level IR: symbol resolution, arity checks, domain tracking |
| `qslc/src/mir.rs` | mid-level IR, lowering, reversible (Bennett) pass |
| `qslc/src/lir.rs` | low-level IR, register allocation, encoding-gap policy, QIS2 emitter |
| `qslc/src/sim.rs` | QIS2 decoder, pipelined simulator, disassembler, VCD/dump |
| `qslc/src/retreat.rs` | default-off retreat-network scheduler and audit (reached only from tests) |
| `qslc/src/vector_rep.rs` | identifies static-lane vs dynamic-register-file vector representation |
| `qslc/src/domain_fsm.rs` | 5-domain coupling FSM and per-domain energy budget |
| `qslc/src/lib.rs` | `QSLCompiler` facade: the six pipeline stages, plus 34 tests |
| `qslc/src/main.rs` | hand-rolled CLI (no clap): `compile`, `sim`, `run`, `bennett`, `--test`, `--simtest`, `--demo` |
| `qslc/tests/` | Python harnesses and fixtures (not Cargo test targets) — see below |
| `PROVENANCE.json` | SHA-256 + source path of all 268 imported files |
| `verify.py` | dependency-free repository self-check |

`qslc/tests/` is a **data and harness** tree, not a Rust integration-test
directory. It holds five corpora — `defect_contract`, `divergence_mutants`,
`frontend_reach`, `independent_sim`, `isa_gap_probe` — with `.qs`/`.qsl`
sources, committed `.qis2` artifacts and 31 Python scripts (an independent ISA
model, a QIS2 reader, cross-checkers and probe generators). Cargo does not run
them; they are invoked manually and are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#8-test-strategy).

## Build

Requirements: a Rust toolchain with Cargo and edition-2021 support. Verified
with `rustc 1.96.0` / `cargo 1.96.0` on Windows. There are no external crates,
so no network access and no registry mirror are needed.

```bash
cargo metadata --no-deps --format-version 1   # resolves the workspace manifest
cargo build                                    # debug build
cargo test                                     # unit tests (see status above)
cargo test -- --skip mir::tests::test_bennett_end_to_end_on_real_programs
python verify.py                               # provenance / Python / README checks
```

`make` wraps the same commands: `make verify`, `make build`, `make test`
(which applies the documented skip), `make test-full` (no skip), `make check`.

## CLI

The binary takes a subcommand as its first argument; a bare path is treated as
`compile` for backwards compatibility. `--help` prints the text below (exit 0).

```
qslc — QSL → QIS Production Compiler (Rust)
Usage:
  qslc compile <input.qs> [-o output.qis2] [-O<N>]  Compile QSL to QIS2
      --strict-encoding   无 QIS2 编码的运算一律硬失败 (自本版起为默认行为)
      --allow-encoding-gaps  显式接受缺口: 无编码运算降级为 NOP 并在摘要中列出 (默认拒绝)
  qslc sim <input.qis2> [--dump] [--vcd out.vcd]     Simulate QIS2 binary
  qslc run <input.qs> [-o out.qis2] [--dump]          Compile + Simulate
  qslc bennett <input.qs> [--metric r|rs] [--threshold T] [--json]
                [--emit-mir out.mir] [--emit-qis2 out.qis2] [--no-landmarks] [--r2]
                                                      Run the reversible pass on the
                                                      compiler's REAL MIR and report it
  qslc --test                                        Run compiler tests
  qslc --simtest                                      Run simulator tests
  qslc --demo                                        Write and compile demo
  qslc --help                                        Show this help
  …  (the remaining text explains --isa rev-ext, --isa v3.4, --no-landmarks, --r2)
```

Flag reference, as implemented in `qslc/src/main.rs`:

| Flag | Scope | Meaning |
|---|---|---|
| `-o <path>` | compile, run | output `.qis2` path; default replaces `.qs` → `.qis2` |
| `-O<N>` | compile, run, bennett | optimisation level, default `2`; currently selects whether `MIROptimizer::optimize` runs (it is an identity pass, see REVIEW) |
| `--strict-encoding` | compile, run | exit 1 if any operation had no QIS2 encoding |
| `--allow-encoding-gaps` | compile, run | accepted for compatibility; the lowering currently records gaps and emits `NOP` regardless |
| `--dump` | sim, run | register/PSI/ACC dump after the run |
| `--vcd <path>` | sim | write a VCD trace |
| `--json` | bennett | machine-readable Bennett report |
| `--metric r\|rs` | bennett | gate metric: R-only (default) or (R+S)/total |
| `--threshold <T>` | bennett | override the default gate threshold `0.70` |
| `--emit-mir <path>` | bennett | write the post-pass MIR as tab-separated text |
| `--emit-qis2 <path>` | bennett | lower and emit the post-pass MIR to QIS2 |
| `--no-landmarks` | bennett | suppress RevMarker / CheckpointBarrier / RevEnd words |
| `--r2` | bennett | R2 arm: 512-bit field snapshot + reverse-order undo |
| `--isa rev-ext` | compile, sim, run, bennett | opt-in inverse surface (`OP_SUB 0x93`, `OP_QFT_INV 0x96`, `OP_WSCALE_INV 0x15`, `OP_UNPOOL 0x19`) |
| `--isa v3.4` | sim, run | reproduce the frozen v3.4 QFFT twiddle table instead of the corrected default |

## Examples

Compile the checked-in demo program:

```console
$ cargo run -- compile qslc/demo.qs -o out.qis2
  Binary:  93 bytes
  HIR:     19 instructions
  MIR:     11 instructions (optimized, O2)
  LIR:     8 instructions (PCU-ready)
  Time:    0.93 ms
  Output:  out.qis2
  [OK] Compilation successful!
```

Simulate the result:

```console
$ cargo run -- sim out.qis2 --dump
Loaded 8 instructions from out.qis2
  [  0] wconv r0, r0, r0, #4
  [  1] watt r0, r1, r0, #8
  [  2] wpool r0, r1, r0, #2
  [  3] pass r1, r0, r0
  [  4] mrt r0, r1, r0, #2
  [  5] barrier
  [  6] pass r0, r0, r0
  [  7] pass r0, r0, r0
VecRep:       vec-rep=static-lanes dynamic_ops=0 reachable=false lane_scalars=3

── Simulation Complete ──
  Cycles:       12
  Retired:      8
  IPC:          0.667
  Stalls:       0
  Barriers:     1
  Status:       0xFF
── Register Dump ──
  r0=0x00000002  r1=0x00000000  …
  PC=0x0008  pipeline=0  status=0xFF  discard=false
  barrier=1  entropy=(64,64,64)
── Wavefield (PSI) ──
  psi[ 0]: re=0x0000  im=0x0000
  …
```

Other useful invocations:

```bash
cargo run -- run qslc/demo.qs --dump            # compile + simulate in one step
cargo run -- bennett qslc/demo.qs --metric rs --json
cargo run -- bennett qslc/demo.qs --isa rev-ext --emit-qis2 bennett.qis2
cargo run -- sim qslc/test_matmul.qis2 --vcd matmul.vcd
cargo run -- --test                             # in-binary compiler smoke suite
cargo run -- --simtest                          # in-binary simulator suite
```

`--test`, `--simtest` and `--demo` write `.qis2` files into the current
directory; several committed fixtures in `qslc/` were produced by these paths.

## Test status

`cargo test` runs **155 unit tests** (`#[cfg(test)]` modules inside `src/`,
counted per file: `sim` 68, `lib` 34, `mir` 27, `retreat` 15, `domain_fsm` 8,
`vector_rep` 3). There are no `tests/*.rs` integration targets, so
`cargo test --all-targets` runs exactly the library tests.

Result on this checkout:

- 154 passed, 1 failed, 0 ignored, 0 filtered out, finished in 0.04 s.
- Failing: `mir::tests::test_bennett_end_to_end_on_real_programs` —
  `panicked at qslc/src/mir.rs:2627: papers/ must be readable: NotFound`.
  The test is designed to compare the Bennett gate against the paper's worked
  example at `papers/*/qsl_gate_v3.qs`, which lives in the monorepo, not here.
- With that one test skipped, the suite is green: **154 passed, 0 failed,
  1 filtered out**.

Test side effect worth knowing: some tests compile into the package directory
(`control.qis2`, `test_*.qis2`). The compiler is deterministic, so the
committed fixtures were re-written byte-for-byte identically — all 27 SHA-256
hashes were unchanged after a full run (verified in REVIEW).

## Performance notes

No benchmarks are checked into the slice, and none were run for this review
(release builds were intentionally out of scope). The only measured numbers are
single-sample debug-build observations from the commands above: the demo
program (19 HIR instructions) compiles to a 93-byte container in 0.93 ms, and the simulator
retires its 8 instructions in 12 cycles at IPC 0.667. Treat them as smoke-test
observations, not as performance claims.

## Limitations

- One test requires the monorepo `papers/` corpus and cannot pass in this
  repository as split (see [docs/REVIEW.md](docs/REVIEW.md) finding F1).
- The sources are not rustfmt-formatted (all 12 files differ), and the stable
  toolchain here has no `rustfmt` component. Formatting was deliberately not
  applied, because the source files are provenance-locked.
- The compiler emits `NOP` for operations with no QIS2 encoding and reports
  them; the `--strict-encoding` escalation is opt-in despite the help text
  calling it the default.
- `MIROptimizer::optimize` is currently an identity pass, so `-O0`/`-O1`/`-O2`
  produce identical MIR; a test pins that behaviour.
- The Python harnesses under `qslc/tests/` are not wired into Cargo or CI; one
  of them (`independent_sim/rtl_crosscheck.py`) additionally needs the sibling
  `weave-os` / monorepo packages and cannot run from this repository alone.

## Provenance

This repository is one slice of the **WeaveSummer** monorepo, extracted at
commit `a68ec4a0ce57ee1e455592095faafa563aa9da41` on 2026-11-24. The imported
tree is `qslc/`: 268 files, 2,746,509 bytes, listed with SHA-256 in
[PROVENANCE.json](PROVENANCE.json). Those files are immutable here — the root
`Cargo.toml`, `Makefile`, workflow, `README.md`, `docs/ARCHITECTURE.md` and
`docs/REVIEW.md` are repository-level additions made during this standalone
review, and none of them shadow a provenance entry.

Build outputs (`target/`), the monorepo's `papers/`, `qis_rtl/`, datasets,
vendored toolchains and secrets were excluded by the export policy; the
monorepo remains the canonical integration tree. Cross-repository expectations
are listed in [DEPENDENCIES.md](DEPENDENCIES.md).

## Contributing, security, license

- [CONTRIBUTING.md](CONTRIBUTING.md) — run `python verify.py` before a PR; add
  tests next to the code; do not hand-edit `PROVENANCE.json`.
- [SECURITY.md](SECURITY.md) — research code; report vulnerabilities privately.
- [LICENSE](LICENSE) — MIT, Copyright (c) 2026 Weave Summer.

Architecture, invariants and the module-level API are documented in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The evidence log for this review
(command, exit code, output) is [docs/REVIEW.md](docs/REVIEW.md).