# Layout — where things live and where to change them

A map of the repository for someone about to make a change. Architecture and
invariants are in [`ARCHITECTURE.md`](ARCHITECTURE.md); the review with findings
is in [`REVIEW.md`](REVIEW.md).

## 1. Repository tree

```
qslc/
├── Cargo.toml                  workspace root (members = ["qslc"])
├── Cargo.lock                  generated; zero packages
├── README.md                   what/why/CLI/status/limitations  (not hash-pinned)
├── LICENSE                     MIT
├── Makefile                    build / release / test / test-skip / verify / ci
├── verify.py                   repository self-check (provenance, py-compile, links)
├── PROVENANCE.json             DO NOT MODIFY — 268 hash-pinned exported files
├── docs/
│   ├── ARCHITECTURE.md         crate map, IRs, passes, container, simulator, tests
│   ├── REVIEW.md               commands + exit codes, findings, verdict
│   └── LAYOUT.md               this file
├── .github/workflows/ci.yml    verify job + rust job (metadata, test with skip)
└── qslc/                       the exported project subtree
    ├── Cargo.toml              package manifest — hash-pinned, do not edit
    ├── .gitignore              /target
    ├── demo.qs                 the 14-line demo program used in the README
    ├── *.qis2                  committed fixtures / recorded artifacts
    ├── src/                    12 modules, 22,098 lines (below)
    └── tests/                  Python evidence harnesses + fixtures (below)
```

## 2. `qslc/src` — module map and "touch this when…"

| File | Lines | Role | Touch it when |
|---|---:|---|---|
| `main.rs` | 523 | CLI parsing, printing, exit codes; in-binary `--test`/`--simtest`/`--demo` | adding or renaming a flag, changing summary output |
| `lib.rs` | 967 | `QSLCompiler` stage driver; `CompileResult`; the end-to-end test suite (34 tests) | changing stage order or the failure contract |
| `token.rs` | 383 | Lexer: keywords, operators, attributes, literals; collects errors | adding a keyword or token type |
| `ast.rs` | 818 | Parser, `Program`/`Stmt`/`Expr`, `TypeHint`, attribute whitelist | adding syntax, a type, or an attribute |
| `hir.rs` | 788 | AST → HIR; name/arity/attribute/domain checks | adding a builtin (name table + arity) |
| `mir.rs` | 2,806 | HIR → MIR, lane expansion, label merge, alias materialisation, optimizer entry points, Bennett pass (27 tests) | adding a machine operation or a MIR-level pass |
| `lir.rs` | 1,417 | MIR → LIR, register allocation, opcode selection, QIS2 emitter, symbol table | adding an opcode encoding, changing widths, changing the container |
| `sim.rs` | 12,644 | Decoder, `RegFile`, 4-stage simulator, VCD, debugger, sim tests (68 tests) | adding an opcode's execution semantics or machine state |
| `retreat.rs` | 1,405 | Default-off reversible "retreat network" (A-4); 15 tests | research work on the reversible line only |
| `domain_fsm.rs` | 116 | Five-domain energy ledger + 12-step coupling FSM | changing the energy model |
| `vector_rep.rs` | 186 | Identifies static-lane vs dynamic-register-file representation | changing vector representation reporting |
| `error.rs` | 45 | `CompileError`, `CompileResult` | adding a diagnostic field |

### Data flow, one line per hop

```
token.rs → ast.rs → hir.rs → mir.rs → lir.rs → sim.rs
  tokens    AST      HIR      MIR      LIR      decoded words
```
`vector_rep.rs` reads `sim.rs`'s `DecodedInst`; `domain_fsm.rs` is read by
`sim.rs`'s `RegFile`. `retreat.rs` is declared in `lib.rs` but called by nothing
on the compile path.

## 3. `qslc/tests` — fixtures and evidence harnesses

| Path | What it is | Runnable here? |
|---|---|---|
| `defect_contract/probes/*.qs` | 28 probe programs (one per failure mode) + 1 recorded `.qis2` | fixture only |
| `defect_contract/*.py`, `*_EVIDENCE.json`, `baseline_hashes.json` | The layered-failure contract instrument and its recorded results | no — needs `target/release/qslc.exe` |
| `independent_sim/` | Independent Python decoder/simulator (`qis2.py`, `isa_sim.py`), `crosscheck.py`, `rtl_crosscheck.py`, committed `*_RESULTS.json` | partially — crosscheck needs the release binary; RTL needs `iverilog` + `qis_rtl/` |
| `frontend_reach/` | 9 `.qsl` programs + expected `.qis2` and the six mapping probes | no — needs the release binary |
| `divergence_mutants/` | Verilog mutants replaying the frozen v3.4 divergence | no — needs `qis_rtl_v35/` |
| `isa_gap_probe/` | Liveness / shape / attribution probes | no — needs `papers/` |

Rule of thumb: **anything under `qslc/tests` is committed evidence, not a CI
gate.** The only tests CI runs are the in-crate `#[cfg(test)]` modules.

## 4. Recipes

### 4.1 Add a builtin operation

A builtin is only "supported" when all six layers know about it. Miss one and
you get either a silent NOP or a refusal at a later stage — the exact defect
class the layer contracts exist to prevent.

1. **HIR name mapping** — `hir.rs::map_qis_op`: add the name → `HIROp` arm.
   The wildcard yields `HNop`, which `check_supported_call` reports as
   `[HIR] unsupported operation '<name>' for QIS2 backend`.
2. **HIR arity** — `hir.rs::builtin_arity_base`: add `"<name>" => (lo, hi)`.
   Set the range from the execution unit's real read ports. The structural upper
   bound is 3 (`src1`, `src2`, `imm`). Add the name to the immediate-carrying
   list in `builtin_arity` if a trailing literal is an encoding field.
3. **Domain** — `hir.rs::family_domain` if the family carries one of `P/E/M/Q/Th`.
   Wave (`WOP`) and security (`SEC`) deliberately carry none.
4. **MIR lowering** — `mir.rs::MIRBuilder::lower_one`: add the `HIROp` arm. Use
   `call_fields`/`literal_imm` for operand slots and immediate forwarding. An
   unhandled op falls into the wildcard that pushes `[MIR] unhandled HIR
   operation`, so a missing arm is loud rather than silent.
5. **LIR opcode** — `lir.rs`: add the variant with its byte to `LIROp`, add the
   opcode-selection arm in `LIRBuilder::lower`, and (if it needs a wide form) the
   subop in `long_subop` plus a case in `QISEmitter::inst_words`. If the ISA has
   no encoding, do **not** invent one: let it reach the `_ =>` arm that records an
   `encoding_gap` and lowers to `NOP`.
6. **Simulator** — `sim.rs`: add the `QISOp` variant, decode it in
   `from_opcode`/`from_opcode_ext` (the second only for opt-in encodings), and
   give it an execution arm in `execute` (usually `exec_<name>`). Add a
   `disasm` mnemonic so `--dump` prints it.
7. **Tests** — a compile-and-decode test in `lib.rs` (assert the mnemonic appears
   in the loaded stream) and, if it computes a value, a golden-value test in the
   style of `test_sec_hybrid_golden_values`. If it carries undo state, add a
   round-trip witness in `sim::integrity_contract_tests`.

### 4.2 Add a pass

- **MIR-level pass**: write it in `mir.rs`, take `&[MIRInst]` and return
  `Vec<MIRInst>` (plus a report if it makes decisions), and add an explicit
  entry point on `MIROptimizer` — do **not** splice it into `optimize()`. That
  method is deliberately the identity function and a test
  (`test_optimiser_preserves_behaviour_and_stream`) asserts O0 == O2 byte for
  byte; wiring a real pass in changes every baseline and is its own decision.
- **LIR-level pass**: same shape in `lir.rs`, but remember that word counts feed
  branch offsets (`inst_words`), so any change in instruction width moves every
  branch target.
- **New machine state**: add the field to `RegFile` (or `QISSimulator` if it is
  not architectural state), initialise it in the constructor, and print it only
  behind an opt-in (`--dump` or a `QSL_SIM_*` env var) so existing instruments'
  parsing does not move.

### 4.3 Add a test

- **Unit test**: inside the module it tests, in the existing `#[cfg(test)] mod
  tests`. Use inline source strings (see `lib.rs`'s `TEST_PROGRAMS`) and write
  artifacts to `std::env::temp_dir()`. Do not add a fixture file unless the test
  is *about* a file.
- **Failure-contract test**: use `compile_expect_fail(&compiler, src, &["needle"])`
  in `lib.rs`; assert both `!success` **and** the diagnostic text. A test that
  only asserts failure cannot tell a precise refusal from a crash.
- **Positive control**: whenever you add a refusal, add a case that must compile
  (the repository pairs `test_lexer_unknown_character_rejected` with
  `test_lexical_contract_positive_control` for exactly this reason).
- **Corpus-level test**: don't add one that reads outside this repository. The
  one existing cross-repository test is finding F1 in [`REVIEW.md`](REVIEW.md)
  and is skipped in CI; adding more of them makes `cargo test` fail for reasons
  that have nothing to do with the compiler.

### 4.4 Add a CLI flag

`main.rs`: parse it, thread it into the `QSLCompiler` builder (for compile-time
options) or the `run_simulation_ext` call (for run-time ones) —
`main.rs` already owns four such helpers (`no_landmarks`, `r2_enabled`,
`isa_rev_ext`, `isa_table_v34`). Then: add it to `print_usage`, to the README CLI
table, and to a test. If the flag is opt-in, make sure the default path's stdout
is byte-identical — several existing switches are written that way on purpose so
pinned artifacts stay reproducible.

### 4.5 Add a CI job or a Makefile target

CI must run only commands that a maintainer can run locally with the same
result. `cargo test` needs the documented skip; anything else (Python harnesses,
RTL cross-checks) does not belong in CI until its inputs are in the repository.
Mirror every CI command in the `Makefile` so both stay honest.

## 5. Conventions and pitfalls

1. **Diagnostics carry a stage tag and a line.** `[HIR]`, `[MIR]`, `[LIR]`, or a
   bare message with `line`/`col`. Never a silent skip.
2. **`label` is not `target`.** `label` = "this word is where that label lands";
   `target` = "jump to that label". Merging them deletes back edges.
3. **Label markers are folded into real instructions**, never appended — MIR
   length is an input to register live ranges.
4. **16 registers, 4-bit fields.** Allocation is lowest-free-slot with loop-aware
   live ranges. A new long-lived name can push a program over the limit; the
   result is a hard error, not a truncation.
5. **A word is not an instruction.** `LLI` and `EWOP` are always 2 words; any
   `imm > 0xFFF` op with a LONG form is 2 words. Branch offsets are in words.
6. **Immediates are exact.** Integer text is parsed as `i64` and admitted in
   `[-2^31, 2^32-1]` as a 32-bit pattern; fractional text is Q8.8. Never saturate
   or coerce to zero — out-of-range is a diagnostic.
7. **Encoding gaps are recorded, not swallowed.** If the ISA cannot encode an
   operation, push `(name, line)` into `encoding_gaps` and let the CLI report it.
8. **Default behaviour must stay byte-identical.** Opt-in switches exist so that
   a change can be measured against the shipped path; keep the default arm
   untouched and gate the new behaviour behind an explicit flag.
9. **The container is hash-fragile.** The checksum covers everything before the
   last 4 bytes; the version word must declare `>= 0x0300` or the loader skips
   verification entirely.
10. **`PROVENANCE.json` is read-only**, and `qslc/Cargo.toml` is hash-pinned by
    it. Editing either breaks `python verify.py`.

## 6. After any change

```bash
cargo build --offline
cargo test --offline -- \
  --skip mir::tests::test_bennett_end_to_end_on_real_programs
python verify.py
```

All three must exit 0. If the change adds or removes a test, update the counts in
[`README.md`](../README.md)'s status table and in
[`ARCHITECTURE.md`](ARCHITECTURE.md)'s test-strategy table — the current numbers
are 155 total, 154 passing, and 1 skipped by name.
