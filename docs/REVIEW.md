# Review — `qslc` (standalone QSL compiler)

Review pass over the repository at `dist/repos-v2/qslc`, version `0.4.0`.
Objective: make the repository legible and make `cargo build` / `cargo test`
honest, without touching the compiler source.

**Verdict: PASS WITH FINDINGS.** The crate builds in debug and release, 154 of
155 unit tests pass, the CLI works end to end on a demo program, and
`python verify.py` passes. The one test failure is an environment dependency on a
corpus tree that is not shipped here, not a defect in compiler behaviour. Two
flags and the optimization level are inert, the optimizer is a declared no-op,
one CLI default writes to a surprising path, and the build is not warning-clean.
None of these are hidden by the documentation added in this pass; all are listed
below and in the README's Limitations.

## 1. Scope and method

Allowed to change: `README.md`, `docs/*.md`, root `Cargo.toml`, `Cargo.lock`,
`Makefile`, `.github/workflows/*.yml`. **Not** touched: any file under
`qslc/src`, `qslc/tests`, `PROVENANCE.json`, or the exported `qslc/Cargo.toml`
(which is hash-pinned by `PROVENANCE.json` — editing it would fail `verify.py`).

Environment: `cargo 1.96.0 (30a34c682 2026-05-25)`, `rustc 1.96.0
(ac68faa20 2026-05-25)`, Windows, `--offline`, no network. The crate declares
zero dependencies, so nothing had to be fetched or was found missing.

Pre-state: `git status --porcelain` clean, single commit `f81de9a chore: import
qslc from WeaveSummer monorepo`. No `Cargo.lock`, no root `Cargo.toml`, and
`docs/ARCHITECTURE.md` was a 3-line placeholder ("Starter document; deepened by
the per-repository review pass").

## 2. Commands run, with exit codes

Every command below was run in the repository root unless noted. Output excerpts
are quoted from the actual runs.

| # | Command | Exit | Observed |
|---:|---|---:|---|
| 1 | `cargo metadata --no-deps --format-version 1` *(before the root workspace existed)* | 0 | **Resolved to the enclosing monorepo**: `workspace_root = C:\...\WeaveSummer`, 12 members. The compiler in this directory was not a workspace member. Finding F5. |
| 2 | `cargo metadata --no-deps --offline` *(after adding root `Cargo.toml`)* | 0 | `workspace_root = ...\dist\repos-v2\qslc`; members `['qslc 0.4.0']`; targets `(['lib'], 'qslc'), (['bin'], 'qslc')` |
| 3 | `cargo build --offline` | 0 | `Finished dev profile`, 11 warnings + 1 summary line, 0 errors |
| 4 | `cargo build --release --offline` | 0 | `Finished release profile [optimized] target(s) in 3.34s` |
| 5 | `cargo test --offline` | **101** | `test result: FAILED. 154 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out` |
| 6 | `cargo test --offline -- --skip mir::tests::test_bennett_end_to_end_on_real_programs` | 0 | `test result: ok. 154 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out` |
| 7 | `cargo run --offline --quiet -- --help` | 0 | 45-line usage text, beginning `qslc — QSL → QIS Production Compiler (Rust)` |
| 8 | `target/debug/qslc.exe compile <temp>\demo.qs -o <temp>\demo.qis2 -O2` | 0 | `Binary: 93 bytes`, `HIR: 19`, `MIR: 11`, `LIR: 8`, `[OK]` |
| 9 | `target/debug/qslc.exe sim <temp>\demo.qis2 --dump` | 0 | `Loaded 8 instructions`, disassembly `wconv/watt/wpool/pass/mrt/barrier/pass/pass`, `Cycles: 12`, `Retired: 8`, `IPC: 0.667`, `VecRep: vec-rep=static-lanes dynamic_ops=0 reachable=false lane_scalars=3` |
| 10 | `target/debug/qslc.exe compile demo.qs` *(no `-o`, CWD = temp)* | 0 | `Output:  compile`; a 93-byte file literally named `compile` appears in the CWD. Finding F4. |
| 10b | `target/debug/qslc.exe --demo` *(no `-o`, CWD = temp)* | 0 | `Binary: 93 bytes -> --demo`; files created: `demo_prod.qs` and an image named `--demo`. Same root cause as F4. |
| 11 | `python verify.py` | 0 | `ok provenance` / `ok python-compile` / `ok readme-links` / `PASS` |

Warnings from (3), for the record: `unreachable pattern`, `associated functions
const_lane_in and capability_error are never used`, `field next_reg is never
read`, `function f32_to_u32 is never used`, `function u32_to_f32 is never used`,
`multiple methods are never used`, and one `unnecessary parentheses` at
`sim.rs:4786`.

## 3. Findings

### F1 — One test depends on a corpus tree that is not in this repository (high impact on `cargo test`)

**Evidence** (command 5):

```
---- mir::tests::test_bennett_end_to_end_on_real_programs stdout ----
thread 'mir::tests::test_bennett_end_to_end_on_real_programs' panicked at qslc\src\mir.rs:2627:61:
papers/ must be readable: Os { code: 3, kind: NotFound, message: "..." }
```

The test computes `repo = CARGO_MANIFEST_DIR/.parent()` and scans
`repo/papers/*/qsl_gate_v3.qs`. `papers/` belongs to the monorepo and is not
exported here. The test's purpose is legitimate and valuable — it asserts that
the *real* front-end MIR of the paper's worked example does **not** clear the
Bennett gate, because the paper's `r_frac = 0.80` came from synthesised
instruction mixes rather than from this compiler — but it cannot run in a
standalone checkout.

**Impact:** `cargo test` exits 101 on a fresh clone. Any consumer treating a
green `cargo test` as the gate will be blocked by an absent directory.

**Action:** documented in README and ARCHITECTURE; skipped by name in CI and in
`make test-skip`. Not deleted, not `#[ignore]`d — the source is out of scope for
this pass, and silently removing a witness is the failure mode the repository
keeps finding in its own history.

### F2 — The MIR optimizer is a no-op, so `-O<N>` does not optimize anything (medium)

**Evidence:** `mir.rs:1502`

```rust
pub fn optimize(mir: &[MIRInst]) -> Vec<MIRInst> {
    // 保守实现: MIR 层保持原序 ...
    mir.to_vec()
}
```

and `lib.rs:120` only calls it for `opt_level >= 1`. The in-crate test
`test_optimiser_preserves_behaviour_and_stream` asserts that O0 and O2 streams are
**byte-identical**. Scaffolding elimination does happen, but in the LIR builder,
where it is counted (`scaffold_dropped`).

**Impact:** `-O0` vs `-O2` is a label in the summary output, not a code
transformation. Reporting `MIR: N instructions (optimized, O2)` therefore
overstates what happened.

**Action:** documented in README (CLI table, Limitation 2) and ARCHITECTURE
(pass table, row 5). No source change.

### F3 — Three flags are inert and one help string is inaccurate (medium)

| Flag | Evidence | Consequence |
|---|---|---|
| `--allow-encoding-gaps` | `lib.rs:50` sets the field with the comment `无效果` ("no effect"); `lir.rs:230` marks the field `// DEAD: 无人读取` ("nobody reads it") | Gaps always degrade to `NOP`; the flag changes nothing |
| `--no-landmarks` | After V-4 no compiler path emits `RevMarker`/`CheckpointBarrier`/`RevEnd`; the tests assert their absence in *both* arms | Suppression is unfalsifiable |
| `--r2` | `lir.rs:1248` in `emit_mir_program_r2`: `let _ = r2;   // inert after V-4` | The R2 arm's emitter is gone |

Additionally, `qslc --help` says of `--strict-encoding`: *"无 QIS2 编码的运算一律
硬失败 (自本版起为默认行为)"* — "hard failure is the default as of this version".
It is not the default: without the flag, gaps are printed as a warning and the
process still exits 0 (`main.rs::report_encoding_gaps`). The paired
`--allow-encoding-gaps` help text ("default rejects") is equally not what the
code does.

**Impact:** a user reading `--help` will believe the compiler refuses
unencodable operations by default. It does not.

**Action:** all four documented in the README's CLI table with an explicit
**inert** column and in Limitation 3. Fixing the help text requires `main.rs`,
which is out of scope.

### F4 — `qslc compile <in>` without `-o` writes a file named `compile` (medium)

**Evidence:** command 10 produced `Output:  compile` and a 93-byte file named
`compile` next to the source; command 10b produced an image named `--demo` from
`qslc --demo`. Cause: `main.rs::find_output` reads `args[1]` for the default
name, but when a subcommand or a global switch is present `args[1]` is that
string, and `"compile".replace(".qs", ".qis2")` is still `"compile"`. The `run`
path does not have this bug (`output_for` uses `args[2]`).

**Impact:** silently writes into the caller's working directory under a name the
user did not ask for, and leaves the expected `demo.qis2` absent. Easy to miss
because the exit code is 0 and the summary looks correct.

**Action:** documented as Limitation 4 in the README with the workaround (always
pass `-o`). Not fixed: `qslc/src/main.rs` is out of scope for this pass.

### F5 — There was no workspace root, so `cargo` in this tree built a different repository (medium; fixed)

**Evidence:** command 1 — invoked from `dist/repos-v2/qslc`, `cargo metadata`
reported `workspace_root = C:\Users\lenovo\WorkBuddy\Claw\brain\WeaveSummer` and
listed 12 members of the enclosing monorepo. Cargo walks up the directory tree
for a `[workspace]`, and there was none here.

**Impact:** before this pass, `cargo build`/`cargo test` inside the standalone
repository compiled and tested the monorepo's own copies, so the claim "this
compiler builds and its tests pass" could not be established from this
directory at all.

**Action:** added a minimal root `Cargo.toml` (`[workspace] resolver = "2"
members = ["qslc"]`). Command 2 verifies the workspace root is now this
directory. `Cargo.lock` (zero packages) was generated by the first build and is
committed for reproducibility.

### F6 — The Python evidence layer cannot run in a standalone checkout (medium)

**Evidence:** `qslc/tests/defect_contract/run_contract.py` resolves
`EXE = ROOT / "target" / "release" / "qslc.exe"`; `isa_gap_probe/compare_gap.py`
reads `ROOT / "papers" / "Bennett_Compiler"`; `independent_sim/rtl_crosscheck.py`
imports `weave_summer_os.drivers.rtl_driver` and needs `iverilog`, `vvp` and
`qis_rtl/`; `divergence_mutants/run_mutants.py` rewrites
`qis_rtl_v35/qis_qext2.v`.

**Impact:** the committed `*_RESULTS.json` files are historical evidence and will
be misread as a live test signal. `python verify.py` only compiles these files —
it does not run them.

**Action:** documented as Limitation 5 and in the ARCHITECTURE test-strategy
table, with the exact external requirements per directory. `verify.py` was not
extended (out of scope, and it would fail by design).

### F7 — The build is not warning-clean (low)

**Evidence:** command 3 — 11 warnings, dominated by dead code from the
reversible-execution research line (`const_lane_in`, `capability_error`,
`next_reg`, `f32_to_u32`, `u32_to_f32`, several methods), plus one
`unused_parens` at `sim.rs:4786` and one unreachable pattern.

**Impact:** a genuine dead-code signal is lost in the noise, and `cargo build`
cannot be used as a clean gate.

**Action:** recorded in the README limitations. Not fixed: the warnings are in
`qslc/src`.

### F8 — The emitted container's `HLT` is outside the declared word count (low, but load-bearing for the reversible work)

**Evidence:** `lir.rs::emit` computes `n_words` from `insts`, then appends the
`HLT` word; `sim.rs::load_qis_binary_model` reads exactly `n_words` words. The
source states the consequence itself: *"`load_qis_binary_ext` reads `n_words`
words (the terminator is not among them), so on every emitted artefact the `HLT`
arm is unreachable and no region ever closes"* — and the default
`CloseModel::Never` is exactly that state.

**Impact:** programs end by running off the end of the loaded list; region closes
(the reversible-execution machinery's trigger) never fire on any emitted
artifact. This is why the `retreat`/Bennett line reports zero walked regions on
the corpus.

**Action:** documented in ARCHITECTURE §5 (container) and README Limitation 9, so
the next reader does not rediscover it. Byte layout unchanged.

### F9 — Stale cross-references in source comments (low)

**Evidence:** `lib.rs` says `retreat.rs` carries "its 14 tests" (it has 15);
`sim.rs` cites `cargo test -p qslc` scores of `145 / 0` and `140 / 0` from a
145-test tree, while this tree has 155. Those comments also name documents
(`DESIGN.md`, `BASELINE.md`, `V1_STANDALONE_ISA.md`, `HLT_UNREACHABLE.md`) that
are not in this repository.

**Impact:** a reader cannot follow the citations; the numbers no longer match the
tree they are supposed to describe.

**Action:** noted here; the documentation added in this pass cites the source
line and the current number, never the stale figure. Source comments untouched.

## 4. What this pass changed

| File | Change |
|---|---|
| `Cargo.toml` (new) | Workspace root pinning cargo to this checkout (F5) |
| `Cargo.lock` (new) | Generated by `cargo build`; zero packages |
| `README.md` | Rewritten: what/why, features, pipeline diagram, verified CLI table with inert flags marked, build & test status table with the 154/155 result, the expected failure explained, limitations, provenance |
| `docs/ARCHITECTURE.md` | Replaced the 3-line placeholder with the crate/module map, IR invariants, pass-by-pass lowering, the QIS2 container byte layout, the simulator model, the test strategy, and the invariants to preserve |
| `docs/REVIEW.md` | This file |
| `docs/LAYOUT.md` | New: file map and concrete edit points for a builtin, a pass, a test, a flag |
| `Makefile` | `build`, `release`, `test`, `test-skip`, `verify`, `ci` targets mirroring the verified commands |
| `.github/workflows/ci.yml` | Added the `rust` job (metadata + test with the documented skip); kept the existing `verify` job |

Nothing under `qslc/` was modified, so the compiled artifact, its behaviour and
every pinned number are unchanged. `PROVENANCE.json` was not modified, and all
268 of its hashes still verify (command 11).

## 5. Not verified (stated, not omitted)

- **CI runtime.** The workflow cannot be executed here (no network, no GitHub
  runner). The commands inside it are the ones verified in §2 — 2, 6 and 11 —
  but `ubuntu-latest` behaviour is inferred, not observed.
- **`make`.** Not installed on this host, so the Makefile targets are transcribed
  from verified commands, not executed. They use tabs and `.PHONY`.
- **`cargo test --release`.** Not run; only debug-mode tests were measured.
- **`cargo clippy` / `cargo fmt --check`.** Not run; neither is configured in the
  repository.
- **Python evidence harnesses.** Not run (F6); the release binary they need does
  build (command 4), but their sibling-tree dependencies do not exist here.
- **RTL correspondence.** No RTL in this repository; the simulator's fidelity is
  an internal claim of the codebase, not something this pass could check.

## 6. How to re-verify

```bash
cargo metadata --no-deps --offline            # exit 0, workspace root == this dir
cargo build --offline                         # exit 0, 11 warnings
cargo test --offline                          # exit 101 (154 passed, 1 failed: papers/)
cargo test --offline -- \
  --skip mir::tests::test_bennett_end_to_end_on_real_programs   # exit 0, 154 passed
python verify.py                              # exit 0, PASS
```

Expected results are exactly those; any deviation means either the tree moved or
the finding above was addressed without updating this document.
