# QSL Compiler — `qslc`

[![CI](https://github.com/yuhang997613/qslc/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/qslc/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> One repository, one subproject — part of a [29-repository research portfolio](https://github.com/yuhang997613?tab=repositories).

A standalone Rust compiler for **QSL**, a small shader/wave/quantum DSL, plus a
cycle-level simulator for the machine it targets. One binary, zero dependencies,
no build scripts: lexer → parser → HIR → MIR → LIR → QIS2 container → simulation.

- **Version:** 0.4.0 · **Edition:** 2021 · **License:** MIT
- **Tests:** 154 of 155 pass; the one failure is documented and expected
  ([why](#build--test-status)).
- **Repository self-check:** `python verify.py` → PASS.

This repository is a standalone extraction of the QSL toolchain from the
WeaveSummer research monorepo; see [Provenance](#provenance).

---

## What it is

| Piece | What it does |
|---|---|
| `qslc compile` | QSL source (`.qs` / `.qsl`) → QIS2 binary container (`.qis2`) |
| `qslc sim` | Loads a QIS2 container and runs it on the reference simulator |
| `qslc run` | Compile then simulate in one invocation |
| `qslc bennett` | Runs the reversible (Bennett) pass over the **real** front-end MIR and reports R/S/I fractions, gate value and injection outcome (as text or `--json`) |
| `libqslc` | The same pipeline as a library: `qslc::QSLCompiler`, `qslc::mir`, `qslc::lir`, `qslc::sim` |

The language surface is deliberately narrow: `fn main()` plus optional `fn`
definitions, typed `let`, assignment, `if`/`else`, `loop`, bounded `while`,
`barrier`, `discard`, `return`, the pipeline operator `|>`, swizzles and
indexing, and a fixed table of hardware builtins (quantum `q*`, wave `w*`,
matrix/MoE `m*`, tunnelling `t*`, photonic `pop_*`, electromagnetic `emq*`,
scalar ALU, security `sec_*`/`pqc_*`/`qkd_*`, hybrid-log `hyb_*`, and the vector
builtins `dot`/`cross`/`normalize`/`lerp`/`saturate`/`clamp`/`mul`).

## Why it exists

The QIS2 target has no vector unit, no floating-point register file, and a
16-entry general register file with 4-bit operand fields. Most of the compiler's
interesting behaviour is therefore *refusal*: an operation that the ISA cannot
encode, a call with the wrong arity, an unencodable inverse, a vector that has no
lane bindings, a name that was never declared. The design rule throughout the
codebase is that every one of those must be a **diagnostic with a line number and
a non-zero exit code**, never a silent NOP, a silent truncation, or a "compiled
successfully" message on an empty program.

Concretely, the pipeline enforces:

- **Lexical hard-fail** — stray characters, unterminated strings and unterminated
  block comments are errors, not skips.
- **Attribute hard-fail** — only `@builtin` and the shader-stage attributes are
  known; anything else is rejected instead of silently dropped.
- **Arity checking** — each builtin has a legal argument range derived from the
  execution unit's real read ports, not from what the corpus happened to call.
- **Cross-domain discipline** — a value produced by one physical domain family
  (`P`, `E`, `M`, `Q`, `Th`) may not be combined with another without an explicit
  coupling operation.
- **Lowering hard-fail** — an unhandled HIR op, an unknown MIR op, or register
  exhaustion is a compile error, not a dropped instruction.
- **Write hard-fail** — if the output binary cannot be written, compilation fails
  (the binary is still returned in memory).
- **Binary integrity** — the container carries a version word that declares its
  checksum, so the loader verifies it; truncated or bit-flipped files are
  rejected.

## Pipeline

```
                       qslc/src/
  .qs source
      │
      │ token::Lexer                       token.rs
      ▼
  tokens ──────────────► ast::Parser        ast.rs        → Program (AST)
      │
      │ hir::HIRBuilder                   hir.rs        → HIRInst[]
      ▼                                                  (names, arity, attributes, domains)
  HIR
      │
      │ mir::MIRBuilder::lower            mir.rs        → MIRInst[]
      ▼                                                  (lane expansion, label merge,
      │                                                   literal→imm forwarding,
      │                                                   alias materialisation)
  MIR
      │ mir::MIROptimizer::optimize      mir.rs        (identity today — see docs/REVIEW.md)
      ▼
  MIR'
      │ lir::LIRBuilder::lower            lir.rs        → LIRInst[]
      ▼                                                  (16-GPR lifetime reuse, loop-aware
      │                                                   live ranges, opcode selection,
      │                                                   scaffold drop, encoding gaps)
  LIR
      │ lir::QISEmitter::emit             lir.rs        → QIS2 bytes
      ▼
  .qis2 container
      │ sim::load_qis_binary              sim.rs        → Vec<DecodedInst>
      ▼
  QISSimulator::run(max_cycles)           sim.rs        → cycles, retired, IPC, stalls,
                                                          barriers, register/PSI dump, VCD
```

Each stage returns its diagnostics instead of aborting, so one run reports every
error the source has — not just the first ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

## CLI

`--help` output is authoritative; this table was checked against the built
binary. Flags marked **inert** are accepted but currently have no effect — they
are listed because pretending they work is exactly the kind of defect this
repository documents against itself ([`docs/REVIEW.md`](docs/REVIEW.md)).

| Command | Flags | Effect |
|---|---|---|
| `qslc --help` | — | Print usage, exit 0 |
| `qslc compile <in>` | `-o <out>` | Output path. **If omitted, the default is a file named `compile` in the CWD** (see Limitations) |
| | `-O<N>` | Accepted; **inert**: O0 and O2 emit byte-identical streams |
| | `--strict-encoding` | Turn recorded encoding gaps into a hard failure (exit 1) |
| | `--allow-encoding-gaps` | **Inert**: the field it sets is never read |
| | `--isa rev-ext` | Opt in to the four proposed inverse encodings (default off) |
| `qslc sim <in.qis2>` | `--dump` | Print register file, PSI field, ACC |
| | `--vcd <file>` | Write a VCD trace |
| | `--isa rev-ext` | Decode the four proposed inverse opcodes |
| | `--isa v3.4` | Use the frozen v3.4 QFFT/QIFFT twiddle table (default is the corrected 16-entry table) |
| `qslc run <in>` | `-o`, `-O<N>`, `--dump`, `--strict-encoding`, `--allow-encoding-gaps`, `--isa` | Compile then simulate |
| `qslc bennett <in>` | `--metric r\|rs` | Gate metric (R only, or (R+S)) |
| | `--threshold <T>` | Gate threshold (default 0.70) |
| | `--json` | Machine-readable report |
| | `--emit-mir <f>` / `--emit-qis2 <f>` | Write the post-pass MIR (TSV) or the emitted container |
| | `--no-landmarks` | **Inert**: landmark emission was deleted in V-4 |
| | `--r2` | **Inert**: the R2 arm's emitter was deleted in V-4 |
| `qslc --test` | — | In-binary compiler smoke suite (7 programs) |
| `qslc --simtest` | — | In-binary simulator self-tests |
| `qslc --demo` | `-o <out>` | Write `demo_prod.qs` into the CWD and compile it. **Pass `-o`**: without it the image is named `--demo` (same default-output bug as `compile`) |
| `qslc <file.qs>` | any `compile` flag | Backwards-compatible: a bare path is treated as `compile <file.qs>` |

Opt-in environment variables (unset = shipped behaviour): `QSL_SIM_DMEM=lo:hi`,
`QSL_SIM_PSI=re:im,...`, `QSL_SIM_UNDO=1`, `QSL_CLOSE_MODEL=hlt|pc|never`,
`QSL_DEBUG_LANES=1`.

## Build & test status

Toolchain used for every number below: `cargo 1.96.0` / `rustc 1.96.0`, Windows,
`--offline`, no network. The crate has **zero dependencies**, so `--offline`
resolves instantly and nothing needs to be fetched.

| Command | Result |
|---|---|
| `cargo metadata --no-deps --offline` | exit **0** — workspace root is this directory; one member, `qslc` |
| `cargo build --offline` | exit **0** — 11 warnings (dead code, one `unused_parens`), no errors |
| `cargo build --release --offline` | exit **0** — 3.34 s |
| `cargo test --offline` | exit **101** — `154 passed; 1 failed` |
| `cargo test --offline -- --skip mir::tests::test_bennett_end_to_end_on_real_programs` | exit **0** — `154 passed; 1 filtered out` |
| `cargo run --offline -- --help` | exit **0** |
| `qslc compile demo.qs -o demo.qis2` then `qslc sim demo.qis2 --dump` | exit **0**, exit **0** — 8 LIR instructions, 93-byte image, 12 cycles, 8 retired |
| `python verify.py` | exit **0** — `ok provenance`, `ok python-compile`, `ok readme-links`, `PASS` |

### The one failing test (expected)

```
---- mir::tests::test_bennett_end_to_end_on_real_programs stdout ----
thread '...' panicked at qslc\src\mir.rs:2627:61:
papers/ must be readable: Os { code: 3, kind: NotFound, ... }
test result: FAILED. 154 passed; 1 failed
```

That test is a **cross-repository** witness: it discovers the worked example
`papers/*/qsl_gate_v3.qs` in the *monorepo* and asserts that the real front-end
MIR of that program does **not** clear the Bennett gate (the paper's 0.80
R-fraction came from synthesised instruction mixes, not from this compiler). The
`papers/` tree is not part of this standalone repository — the test's own
`expect("papers/ must be readable")` is the failure, not a compiler defect.

It is skipped, never silently deleted, in
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) and in the
`Makefile`'s `test-skip` target:

```bash
cargo test --offline -- --skip mir::tests::test_bennett_end_to_end_on_real_programs
```

Restoring the test requires the `papers/` tree at the repository root (one
directory level above `qslc/`), which is where `CARGO_MANIFEST_DIR`'s parent
points.

## Quick start

```bash
python verify.py                                     # repository self-check
cargo build --offline                                # build the binary
cargo test --offline -- \
  --skip mir::tests::test_bennett_end_to_end_on_real_programs
./target/debug/qslc --help
./target/debug/qslc run qslc/demo.qs -o /tmp/demo.qis2 --dump
```

## Documentation

| Document | Contents |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Crate and module map, the three IRs and their invariants, every lowering pass, the QIS2 container layout, the simulator model, test strategy |
| [`docs/REVIEW.md`](docs/REVIEW.md) | Review pass: every command with its exit code, findings with evidence, verdict |
| [`docs/LAYOUT.md`](docs/LAYOUT.md) | Where every file lives, and exactly where to add a builtin, a pass, a test, or a flag |
| [`PROVENANCE.json`](PROVENANCE.json) | Per-file source path, source hash and export hash for all 268 extracted files |
| [`Makefile`](Makefile) | `build`, `release`, `test`, `test-skip`, `verify`, `ci` |

## Limitations

1. **One test depends on a corpus that is not shipped.** See above. It is the
   only failing test, and it fails on a missing directory, not on an assertion
   about compiler behaviour.
2. **The MIR optimizer is a no-op.** `MIROptimizer::optimize` is
   `mir.to_vec()`, and `test_optimiser_preserves_behaviour_and_stream` asserts
   that O0 and O2 are byte-identical. `-O<N>` is therefore a reporting label,
   not an optimization level. Scaffolding elimination happens in the LIR
   builder and is counted (`scaffold_dropped`).
3. **Three flags are inert**: `--allow-encoding-gaps` (its field is read by
   nothing), `--no-landmarks` and `--r2` (the emitter halves were deleted in
   V-4). They are kept so existing callers and pinned artifacts still parse.
4. **`compile` without `-o` writes a file named `compile`.** The default-output
   helper reads `argv[1]`, which is the *subcommand* when one is present, so
   `qslc compile demo.qs` produces `./compile` rather than `demo.qis2`; `qslc
   --demo` likewise writes an image named `--demo`. Always pass `-o`. This is
   reported rather than fixed, because the review pass is not allowed to change
   `qslc/src/`.
5. **The Python evidence layer is not runnable here.** `qslc/tests/**/*.py`
   (differential cross-checks, defect contracts, mutant replay, RTL cross-check)
   load committed JSON evidence and drive `target/release/qslc.exe`, but they
   also reference sibling trees from the monorepo (`papers/`, `qis_rtl/`,
   `weave_summer_os/`). Their committed results are historical evidence, not a
   regression suite for this repository.
6. **The build is not warning-clean**: 11 warnings, mostly dead code left by the
   reversible-execution research line (`retreat.rs`, the V-4..V-7 machinery).
7. **The reversible/Bennett machinery is research code.** `retreat.rs` is
   default-off and nothing in the compile path calls it; the Bennett pass is only
   reachable through `qslc bennett`; after V-4 no compiler path emits a reverse
   operator at all. Treat those modules as an instrumented experiment, not as
   shipped optimisation.
8. **The simulator is a model, not RTL.** It models a 4-stage pipeline, branch
   flush, `dmem`, the PSI field, ACC and the undo-state file. There is no RTL in
   this repository to cross-check against, so "matches hardware" is not a claim
   this repository can make on its own.
9. **The trailing `HLT` is outside the header's word count.** The emitter
   computes `n_words` from the instruction list and appends the terminator
   afterwards, so the loader reads exactly `n_words` words and the default close
   model (`never`) makes the `HLT` arm unreachable on every emitted artifact.
   Consequence: programs terminate by running off the end of the loaded list,
   and no region close fires. This is a measured, documented disagreement in the
   source (`sim.rs`, `load_qis_binary_model`), reproduced here so it is not
   discovered twice.

## Provenance

Extracted from the WeaveSummer monorepo at commit
`a68ec4a0ce57ee1e455592095faafa563aa9da41` (export date `2026-11-25`). Every one
of the 268 exported files is recorded in [`PROVENANCE.json`](PROVENANCE.json)
with its source path, source SHA-256 and export SHA-256; `python verify.py`
re-hashes all of them on every run.

Files in this repository that are **not** covered by `PROVENANCE.json` (because
they are repository scaffolding rather than exported sources): `README.md`,
`docs/*.md`, `Makefile`, `Cargo.toml` (workspace root), `Cargo.lock`,
`.github/workflows/ci.yml`, `verify.py`. The exported `qslc/Cargo.toml` **is**
covered, and was not modified.

The review pass added the workspace-root `Cargo.toml` because without it `cargo`
walked up past this directory into the enclosing monorepo workspace and built
*that* — the compiler in this repository was never compiled or tested by a bare
`cargo test` run in this directory.

## License

MIT — see [`LICENSE`](LICENSE).
