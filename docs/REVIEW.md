# Review — weave-qslc standalone readiness

**Repository:** `C:\Users\lenovo\WorkBuddy\Claw\brain\WeaveSummer\dist\github-repos\weave-qslc`
**Commit at review start:** `f727fb5 chore: import weave-qslc from WeaveSummer monorepo`
(clean working tree; `PROVENANCE.json` source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`)
**Toolchain:** `cargo 1.96.0 (30a34c682 2026-05-25)`, `rustc 1.96.0 (ac68faa20 2026-05-25)`,
`rustup` with `stable-x86_64-pc-windows-msvc` (active), `nightly-x86_64-pc-windows-msvc`,
`python 3.13.5`. Windows, no network used; no release build run.

**Verdict: ready to publish as a readable, buildable standalone slice — with one
known test failure and three documentation/behaviour discrepancies that must be
carried into the issue tracker rather than hidden.**

## 1. Method

1. Read every repository-level document (`README.md`, `docs/ARCHITECTURE.md`,
   `PROVENANCE.json`, `CONTRIBUTING.md`, `SECURITY.md`, `DEPENDENCIES.md`,
   `Makefile`, `verify.py`, `.github/workflows/ci.yml`, `.gitignore`,
   `.gitattributes`, `LICENSE`).
2. Read the whole crate surface: `qslc/Cargo.toml`, `qslc/src/main.rs`,
   `qslc/src/lib.rs`, and all ten remaining module files — their headers,
   public items, algorithms and tests (`token`, `ast`, `hir`, `mir`, `lir`,
   `sim`, `retreat`, `vector_rep`, `domain_fsm`, `error`). Read the one
   `tests/` tree's layout (5 corpora, 31 Python scripts, 82 `.qs`/`.qsl`
   sources, 115 `.qis2` artifacts).
3. Created only the workspace manifest (`Cargo.toml`) allowed by the brief;
   touched no provenance-locked file.
4. Ran the required commands and captured exit code and output (`cargo metadata`
   → `cargo test` → `--help` → sample compile + simulate → fmt → `verify.py`).
5. Re-ran the checks after editing docs; confirmed the working tree contains
   only intentional changes.

The environment was constrained to the local registry cache; because the crate
has no dependencies, "offline" was never exercised in practice.

## 2. Files read

| Area | Files |
|---|---|
| Repository | `README.md`, `docs/ARCHITECTURE.md`, `PROVENANCE.json`, `CONTRIBUTING.md`, `SECURITY.md`, `DEPENDENCIES.md`, `Makefile`, `verify.py`, `.github/workflows/ci.yml`, `.gitignore`, `.gitattributes`, `LICENSE` |
| Crate | `qslc/Cargo.toml`, `qslc/src/{main,lib,token,ast,hir,mir,lir,sim,retreat,vector_rep,domain_fsm,error}.rs` |
| Tests / fixtures | `qslc/tests/` tree listing and headers (`defect_contract/`, `independent_sim/`, `frontend_reach/`, `isa_gap_probe/`, `divergence_mutants/`); `qslc/demo.qs`; committed `.qis2` fixtures |
| Monorepo context (read-only) | root `Cargo.toml`; `papers/Bennett_Compiler/qsl_gate_v3.qs` existence check |

## 3. Commands and results

All commands ran from the repository root unless stated. `2>&1` output was
captured to files to keep exit codes faithful (PowerShell pipelines can mask
them).

| # | Command | Exit | Result (short) |
|---:|---|---:|---|
| 1 | `cargo metadata --no-deps --format-version 1` | **0** | 1 package (`qslc 0.4.0`), `resolve: null`, `target_directory` = `<repo>/target` |
| 2 | `cargo test` | **101** | `running 155 tests` … `test result: FAILED. 154 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.04s`; failure `mir::tests::test_bennett_end_to_end_on_real_programs`, `panicked at qslc\src\mir.rs:2627: papers/ must be readable: Os { code: 3, kind: NotFound … }`; build finished in 4.59 s |
| 3 | `cargo test --all-targets -- --skip mir::tests::test_bennett_end_to_end_on_real_programs` | **0** | `154 passed; 0 failed; 0 ignored; 1 filtered out` (plus an empty bin-target run: `0 passed`) |
| 4 | `cargo run -- --help` | **0** | full usage text (see §5) |
| 5 | `cargo run -- compile qslc/demo.qs -o out.qis2` | **0** | `Binary: 93 bytes` / `HIR: 19` / `MIR: 11 (optimized, O2)` / `LIR: 8 (PCU-ready)` / `Time: 0.93 ms` / `[OK]`; `out.qis2` = 93 bytes |
| 6 | `cargo run -- sim out.qis2 --dump` | **0** | `Loaded 8 instructions`; disassembly `wconv, watt, wpool, pass, mrt, barrier, pass, pass`; `Cycles: 12`, `Retired: 8`, `IPC: 0.667`, `Stalls: 0`, `Barriers: 1`, `Status: 0xFF`; register/PSI/ACC dumps printed |
| 7 | `cargo fmt --check` | **1** | `error: 'cargo-fmt.exe' is not installed for the toolchain 'stable-x86_64-pc-windows-msvc'` — not runnable on this toolchain |
| 8 | `cargo +nightly fmt --check` | **1** | diffs in all 12 source files; 15,601 lines of diff output |
| 9 | `python verify.py` | **0** | `ok provenance` / `ok python-compile` / `ok readme-links` / `PASS` (run before and after the doc rewrite) |
| 10 | `cargo run -- sim` (no path) | **0** | prints `ERROR: No binary file specified for sim` but exits 0 |
| 11 | `cargo run -- bennett` (no path) | **0** | prints `ERROR: No input file specified for bennett` but exits 0 |
| 12 | `cargo run -- compile` (no path) | **1** | prints usage and `ERROR: No input file specified`; exits 1 |

Non-command evidence: `git status --porcelain` was empty before the review and
after the test run only showed untracked review artifacts; 27/27 committed
top-level `.qis2` SHA-256 hashes were identical before and after `cargo test`.

## 4. Test results in detail

- 155 unit tests; 154 pass, 1 fails.
- Failing test: `mir::tests::test_bennett_end_to_end_on_real_programs`
  (`qslc/src/mir.rs:2604–2671`). It locates the worked example by directory
  scan: `repo.join("papers")` where `repo = CARGO_MANIFEST_DIR/..`, then
  expects exactly one `papers/*/qsl_gate_v3.qs`. In this slice `papers/` does
  not exist, so the `expect("papers/ must be readable")` panics before any
  assertion runs.
- The file exists in the monorepo
  (`WeaveSummer/papers/Bennett_Compiler/qsl_gate_v3.qs`) and in the sibling
  `weave-papers` repository. It was deliberately **not** copied in: the brief
  permits only specific repository-level files, and importing paper material to
  turn a test green would change what the test certifies.
- Consequence: `cargo test` is red out of the box in this repository. The
  documented workaround (`--skip …`) is green and used by CI, but it is a
  documented exception, not a fix.

## 5. CLI as implemented

`--help` prints (verbatim excerpt):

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
  qslc --test / --simtest / --demo / --help
  … (--isa rev-ext, --isa v3.4, --no-landmarks, --r2 detailed paragraphs)
```

Subcommands: `compile`, `sim`, `run`, `bennett`; a first argument that is not a
subcommand is treated as an input file for `compile`. Flags parsed by scanning
`env::args()`: `-o`, `-O<N>`, `--strict-encoding`, `--allow-encoding-gaps`,
`--dump`, `--vcd`, `--json`, `--metric`, `--threshold`, `--emit-mir`,
`--emit-qis2`, `--no-landmarks`, `--r2`, `--isa <rev-ext|v3.4>`, `--test`,
`--simtest`, `--demo`, `--help`. There is **no clap and no `--version`**.

## 6. Findings

Severity: **S1** blocks a stated goal, **S2** misleading or fragile, **S3**
cosmetic/hygiene. Each finding states evidence, not opinion.

| ID | Sev | Finding | Evidence |
|---|---|---|---|
| F1 | S1 | One test cannot pass standalone: it requires the monorepo `papers/` corpus. | `cargo test` exit 101; panic at `qslc/src/mir.rs:2627`; `papers/` absent; file exists at `WeaveSummer/papers/Bennett_Compiler/qsl_gate_v3.qs` |
| F2 | S2 | `cargo fmt --check` is not runnable here (no `rustfmt` in the active stable toolchain), and the sources are not formatted. | command #7 exit 1 ("cargo-fmt.exe is not installed"); `cargo +nightly fmt --check` exit 1 with diffs in all 12 files (15,601 diff lines) |
| F3 | S2 | Help text contradicts behaviour: it says `--strict-encoding` is "自本版起为默认行为" (the default since this version), but gaps are lowered to `NOP` with exit 0 unless the flag is passed; `--allow-encoding-gaps` and both `allow_encoding_gaps` fields are dead. | `main.rs:176–203` (`strict_encoding` is opt-in; `report_encoding_gaps`); `lib.rs:30–31, 50–53` (field "无效果"); `lir.rs:230` (`// DEAD: 无人读取`); `lir.rs:1055` (gap → `LIROp::NOP`) |
| F4 | S2 | `-O0/-O1/-O2` do not differ: `MIROptimizer::optimize` returns the input unchanged, and a test pins O0 ≡ O2. `-O` only selects whether the identity pass runs. | `mir.rs` `optimize` body `mir.to_vec()`; `lib.rs` `test_optimiser_preserves_behaviour_and_stream` |
| F5 | S2 | The test suite writes into the source tree (`qslc/control.qis2`, `qslc/test_*.qis2`), i.e. it rewrites provenance-locked fixtures. Here the compiler is deterministic so all 27 hashes were unchanged, but a future codegen change would silently dirty a provenance file and make `verify.py` fail. | tests in `lib.rs` (e.g. `test_lexical_contract_positive_control` writes `control.qis2`); before/after SHA-256 comparison: 27/27 identical |
| F6 | S2 | `tests/` contains no Rust integration tests; `cargo test --all-targets` runs only inline unit tests. The 31 Python harnesses (including the independent ISA model and cross-checkers) are not wired to Cargo or CI, and the RTL leg needs sibling repositories. | `qslc/tests/` inventory; `ci.yml`; `independent_sim/rtl_crosscheck.py` imports `weave_summer_os.drivers.rtl_driver` |
| F7 | S3 | `qslc sim` and `qslc bennett` with a missing path print `ERROR:` but exit 0, so scripts cannot detect the failure. `compile` exits 1. | commands #10/#11 (exit 0) vs #12 (exit 1); `main.rs` `cmd_sim`/`cmd_bennett` return from `main` instead of `exit(1)` |
| F8 | S3 | Dead code and lint warnings: 11 library warnings (2 unnecessary parentheses, 1 unused import, 4 unreachable patterns, unused `next_reg`, unused `f32_to_u32`/`u32_to_f32`, unused `mmop`/`mtop`, unused `const_lane_in`/`capability_error`, "multiple methods never used"). | `cargo test` build log: `warning: \`qslc\` (lib) generated 11 warnings`; locations in §7 |
| F9 | S3 | Version drift between the slice and the monorepo: `qslc` is `0.4.0` while the monorepo `[workspace.package]` says `0.3.0`; comments quote stale test totals (e.g. "145 / 0" in `CloseModel`'s doc vs the current 155 tests). | `qslc/Cargo.toml:3`; monorepo root `Cargo.toml:24`; `sim.rs` `impl Default for CloseModel` |
| F10 | S3 | Imported documents were generated stubs and contained unverified claims: "246 test modules", "per-component README files" (none exist), and a "Quick start" that never mentioned Cargo. They have been replaced by this review's documents. | original `README.md` lines 22–35; `docs/ARCHITECTURE.md` lines 19–21 |
| F11 | S3 | Editing hazard: `qslc/Cargo.toml` is provenance-locked, so dependency/workspace changes cannot be made there without breaking `verify.py`; the root manifest is the only legal place (this is why `[workspace.dependencies]` lives at the root). | `PROVENANCE.json` entry `qslc/Cargo.toml`; `verify.py:check_provenance` |
| F12 | S3 | `lib.rs` contains five duplicated "ROUTE A2 END TO END" comment banners and repeated blank lines (lines ~864–907); harmless but a sign of editing churn. | `qslc/src/lib.rs` |

Not defects, recorded so they are not re-investigated:

- There is no `rust-toolchain.toml` and no MSRV; the crate builds on the
  toolchain used here. Adding one would risk a rustup download in offline
  environments, so none was added.
- `docs/ARCHITECTURE.md`, `README.md`, `Makefile`, `.github/workflows/ci.yml`
  and root `Cargo.toml` are **not** in `PROVENANCE.json`; they are
  repository-level additions, which is why editing them keeps `verify.py`
  green.
- CI previously would have failed for a second reason: it ran
  `cargo test --workspace --all-targets` while no workspace manifest existed.
  The root manifest now fixes that; the remaining failure is F1.

## 7. Warning inventory (from the `cargo test` build log)

| Warning | Location |
|---|---|
| unnecessary parentheses around assigned value (×2) | `qslc/src/sim.rs:4786`, `:4835` |
| unused import `crate::QSLCompiler` | `qslc/src/vector_rep.rs:130` (test module) |
| unreachable pattern (×4) | `qslc/src/mir.rs:1439`, `qslc/src/sim.rs:427`, `:451`, `:1894` |
| associated functions `const_lane_in`, `capability_error` never used | `qslc/src/mir.rs:463` |
| field `next_reg` never read | `qslc/src/lir.rs:222` (allocator now uses lowest-free-slot) |
| functions `f32_to_u32`, `u32_to_f32` never used | `qslc/src/sim.rs:1491`, `:1495` |
| multiple methods never used | `qslc/src/sim.rs:5241` |
| functions `mmop`, `mtop` never used | `qslc/src/mir.rs:2286`, `:2293` |

`unsafe` blocks: **0**. `TODO`/`FIXME`/`XXX`/`HACK` markers: **0** (the code's
caveats are written as prose comments and cross-references, not markers).

## 8. Changes made by this review

| File | Change |
|---|---|
| `Cargo.toml` (new) | workspace root: `members = ["qslc"]`, `resolver = "2"`, monorepo-matching `[workspace.package]` and `[workspace.dependencies]` (`anyhow`, `thiserror`, `clap`+derive, `serde`+derive, `serde_json`), dev/release profiles |
| `Cargo.lock` (new, generated) | lock for the one-package workspace (no external packages) |
| `README.md` | rewritten: what QSL/QIS are, pipeline diagram, layout, build, real CLI + flags, measured examples, test status, performance caveat, limitations, provenance/license |
| `docs/ARCHITECTURE.md` | rewritten: scope, module map with paths/lines/API, IR invariants, lowering-pass table, QIS2 container layout, simulator model, error handling, test strategy, invariants, known deviations |
| `docs/REVIEW.md` (new) | this document |
| `Makefile` | `verify` unchanged; `test` now runs Cargo with the documented skip; added `build`, `test-full`, `metadata`, `check` |
| `.github/workflows/ci.yml` | metadata + build + test (with documented skip) + informational full test + `verify.py` |

No provenance-locked file was modified or deleted. No git commit or push was
performed. `out.qis2` and temporary logs created during verification were
removed afterwards.

## 9. Readiness verdict

**Publishable as a research slice, with caveats stated.** The compiler builds
from a clean checkout with no network, resolves as a one-package workspace,
compiles and simulates a real program end to end, and 154 of 155 unit tests
pass. The repository-level self-check (`verify.py`) passes and the provenance
chain is intact.

It is **not** "green out of the box": `cargo test` fails until the `papers/`
dependency is either shipped with the slice or the test is re-scoped in the
monorepo, and the code is not rustfmt-clean. Both are documented in the README,
in this file, and in CI, so a reader is not misled. The three behaviour
discrepancies (F3 encoding-gap default, F4 no-op `-O`, F7 missing-argument exit
codes) should be filed where the code is maintained — the monorepo — because
fixing them here would mean editing provenance-locked sources.
