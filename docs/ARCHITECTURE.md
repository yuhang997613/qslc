# Architecture — Weave QSLC (QSL → QIS compiler)

This document is the deep map of the `qslc` crate as it exists in this
standalone repository. Every claim below is checkable against the files and
line numbers named; measured numbers come from the command log in
[docs/REVIEW.md](REVIEW.md).

## 1. Scope and shape of the slice

The slice contains exactly one Cargo package, `qslc` (lib + bin, edition 2021,
version 0.4.0), under `qslc/`. It is a **single crate with twelve modules**, not
a set of crates: the front end, all four IRs, the register allocator, the
emitter, the simulator and the CLI live in the same compilation unit and share
`crate::error::CompileError`.

What is **not** in the slice and must not be assumed present:

| Missing material | Consequence |
|---|---|
| the monorepo's `papers/` tree | `mir::tests::test_bennett_end_to_end_on_real_programs` cannot run (it reads `papers/*/qsl_gate_v3.qs`) |
| `qis_rtl/` (Verilog reference) | the simulator's compatibility claims with RTL are documented in comments but not executable here |
| `docs/QIS_ISA_SPEC.md`, `DESIGN.md`, `ACCEPTANCE.md` | referenced extensively from code comments; the documents themselves are monorepo material |
| `weave_summer_os` / `weave-os` | `qslc/tests/independent_sim/rtl_crosscheck.py` imports `weave_summer_os.drivers.rtl_driver` and cannot run |

The crate has **no external dependencies**: `qslc/Cargo.toml`'s
`[dependencies]` table is empty. The CLI is hand-rolled argument parsing in
`main.rs`; there is no clap, no anyhow, no thiserror, no serde. The root
`Cargo.toml` declares `[workspace.dependencies]` matching the monorepo root
(`anyhow`, `thiserror`, `clap` with `derive`, `serde` with `derive`,
`serde_json`) so that any crate added later inherits identical versions, but no
member currently resolves them.

## 2. Module map

Physical line counts measured with `Get-Content … | Measure-Object`; total
**21,768 lines**.

| File | Lines | Role | Key public items |
|---|---:|---|---|
| `qslc/src/token.rs` | 383 | Lexer. Keywords, operators, numbers, strings, `@attr`, comments; collects lexical errors instead of panicking. | `TokenType`, `Token`, `Lexer::{new, tokenize, take_errors}` |
| `qslc/src/ast.rs` | 818 | AST + recursive-descent parser with precedence climbing; attribute whitelist and shader-stage parsing; postfix calls, indexing, swizzles. | `Program`, `FnDef`, `Stmt`, `Expr`, `TypeHint`, `Attr`, `ShaderStage`, `BuiltinSemantic`, `Parser::{parse_program, parse_function, parse_stmt, parse_expr, is_known_attribute}` |
| `qslc/src/hir.rs` | 788 | High-level IR. Name resolution, `let`/assignment tracking, arity table, cross-domain discipline, vector-value marks, loop-carried registers, label generation. 34 `HIROp` variants. | `HIROp`, `HIRInst{op,args,result,line}`, `HIRBuilder::{new, build, errors}` |
| `qslc/src/mir.rs` | 2,649 | Mid-level IR. HIR→MIR lowering, literal materialisation, label/target split, and the reversible (Bennett) analysis/injection pass. 45 `MIROp` variants. | `MIROp`, `MIRInst` (9 fields), `MIRBuilder::lower`, `MIROptimizer::{optimize, optimize_with_bennett*, }`, `BennettPass`, `BennettResult`, `GateMetric`, `RevClass`, `BennettPhase`, `compile_mir_for_eval` |
| `qslc/src/lir.rs` | 1,364 | Low-level IR. 16-GPR lifetime allocator, dead-literal elimination, literal materialisation via existing encodings, `qft`/`qq` in-place coalescing, scaffolding elimination, encoding-gap policy, branch fix-up, retention copies, QIS2 emission. 80 opcode-valued `LIROp` variants. | `LIROp`, `LIRInst`, `LIRBuilder::{new, lower, errors, encoding_gaps, scaffold_dropped, in_place_coalesced, retention_words}`, `QISEmitter::emit`, `emit_mir_program{,_ext,_r2}`, `writes_the_wave_field` |
| `qslc/src/sim.rs` | 12,558 | QIS2 loader (magic/version/size/checksum validation), decoder, 87 `QISOp` variants, pipelined interpreter, disassembler, register/PSI dumps, VCD writer, undo-state bookkeeping, checkpoint records, close models, vector-representation probe, in-binary simulator tests. | `QISOp`, `DecodedInst`, `load_qis_binary{,_ext,_model}`, `QISSimulator::{new, step, run}`, `RegFile`, `CloseModel`, `run_simulation{,_ext}`, `run_sim_tests` |
| `qslc/src/retreat.rs` | 1,405 | Default-off retreat-network scheduler and re-execution audit (paper-④ A-4/S1 instrument). Parses/renders emitted text, schedules regions, compares two strategies, and can fail. **Not called by the compiler pipeline**; reachable only from tests and explicit callers. | `Strategy`, `Region`, `RetreatNetwork`, `RetreatPlan`, `Audit`, `audit_program`, `inline_re_executions`, `build_and_audit` |
| `qslc/src/vector_rep.rs` | 159 | Answers, for any artifact, which vector representation it uses: compile-time lane expansion (`StaticLanes`) or a runtime 4-lane register file (`DynamicRegisterFile`). Records that the dynamic path has no opcodes and is unreachable on this ISA. | `VectorRepresentation`, `VectorReport`, `identify`, `identify_after_run`, `DYNAMIC_VECTOR_OPS` |
| `qslc/src/domain_fsm.rs` | 112 | 5-domain (P/E/M/Q/Th) coupling FSM with the 12-step transition order and per-domain energy budgets; used by the simulator for coupling-triggered budget faults. | `DOMAINS`, `FSM_12`, `DomainEnergy`, `BudgetViolation` |
| `qslc/src/error.rs` | 43 | Shared diagnostics and the compile result. | `CompileError{message,line,col}`, `CompileResult{success,errors,binary,binary_size,compile_time_ms,hir_count,mir_count,lir_count,encoding_gaps}` |
| `qslc/src/lib.rs` | 967 | `QSLCompiler` facade wiring the six stages, plus the crate's end-to-end tests. | `QSLCompiler::{new, with_encoding_gap_policy, with_isa_rev_ext, compile, compile_file}` |
| `qslc/src/main.rs` | 522 | CLI: `compile`, `sim`, `run`, `bennett`, `--test`, `--simtest`, `--demo`, `--help`; flag parsing by scanning `env::args()`. | `main`, `print_usage`, `cmd_compile`, `cmd_sim`, `cmd_run`, `cmd_bennett` |

The `lib.rs` module list is `domain_fsm, error, token, ast, hir, mir, lir, sim,
vector_rep, retreat` — note that the order in the file is not the pipeline
order and that `retreat` was appended later (its comment explains why the
`mod` declaration matters: Rust does not compile a file no `mod` names).

## 3. The pipeline

```
                   qslc/src/lib.rs :: QSLCompiler::compile
                   ─────────────────────────────────────────
 .qs text
   │
   │ 1. token.rs  Lexer::tokenize
   ▼
 Vec<Token> ──── lexical errors ──┐
   │                              │  (all collected, not fail-fast:
   │ 2. lib.rs attribute check    │   one pass reports lexer + attribute errors)
   ▼                              ▼
 Parser (ast.rs)  ── parse error ──► CompileResult{success:false}
   │
   ▼ 3. hir.rs HIRBuilder::build   (semantic errors: undeclared, arity, domain, capability)
 HIRInst[]
   │
   ▼ 4. mir.rs MIRBuilder::lower   (virtual registers, labels, literal materialisation)
 MIRInst[]
   │
   ├─ 5. MIROptimizer::optimize (only when opt_level ≥ 1; currently identity)
   │
   ├─ 5'. BennettPass (opt-in via `qslc bennett`; never on the default path)
   ▼
   │ 6. lir.rs LIRBuilder::lower
   │      · lifetime allocation into 16 physical GPRs
   │      · dead literal elimination, MLi → TTC + MSP
   │      · qft/qq site coalescing to the in-place shape
   │      · scaffolding elimination (MLi/MJmp/MBranch/MRet with no QIS2 semantic)
   │      · encoding-gap recording (gap → NOP)
   │      · branch fix-up in instruction counts
   │      · §3.4 retention copies (OP_WSHIFT 0x11) at region closes
   ▼
 LIRInst[]
   │
   │ 7. lir.rs QISEmitter::emit
   ▼
 QIS2 bytes ──► written to the requested path (write failure = compile failure)
   │
   │ 8. sim.rs load_qis_binary + QISSimulator
   ▼
 decoded instruction stream → pipelined execution → dumps / VCD
```

The compiler stops at the first stage that produces an error and returns
`CompileResult { success: false, errors }`; the CLI turns that into exit code 1.
The one deliberate exception is that lexer errors and attribute errors are
collected together before the pipeline aborts, so a user sees both in one run.

## 4. IR levels and their invariants

### 4.1 HIR (`hir.rs`)

`HIRInst { op: HIROp, args: Vec<String>, result: String, line: usize }`.
Values are **names**, not registers. Invariants enforced by `HIRBuilder`:

- Every identifier read must be in the `declared` set (let targets, assignment
  targets, function parameters, the synthetic `default_sampler`). Violations
  produce `undeclared identifier '<name>'`.
- Every call must map to a known builtin; an unmapped name produces
  `unsupported operation '<name>' for QIS2 backend`.
- Calls are arity-checked against a builtin table (`wconv` 1–2 args, `mrt` 1–2,
  `qent`/`mac` 2, …). Wrong arity is a hard error, and branch mnemonics
  (`beq`, `bne`, `jmp`, `jal`) are rejected as calls.
- Cross-domain composition is checked: each value carries the physical domain
  of the family that produced it — Q (quantum/EMQ), P (photonic), M
  (magnetic/MoE/tunnelling), E (scalar core), Th (hybrid log-domain) — and
  combining two different domains is an error naming the conversion that is
  required. Wave operations are treated as a *medium* and security operations
  as *checks*, so neither carries a domain.
- Vector-valued names are marked, so `+`/`-`/`*` expand per lane later instead
  of being emitted as scalar operations.
- Loop-carried variables are pinned to a stable register name so the condition
  and the body read/write the same location (this is what makes `while` terminate
  in the E8 test).

### 4.2 MIR (`mir.rs`)

`MIRInst` has nine fields: `op, dest, src1, src2, imm: i32, label, target,
line, func` plus `epsilon: f64` (the Bennett S-class error bound; 0.0 for R and
non-inverse ops). Invariants:

- `label` means *"this instruction is where label L begins"*; `target` on
  `MJmp`/`MBranch` means *"jump to L"*. Keeping them separate is load-bearing:
  with a single field, a loop-head label could land after the condition and the
  back edge skipped the test (measured before the split: 332 iterations instead
  of 3).
- Literals are materialised as `MLi` instructions with temporary names, so a
  later stage never reads a register that was never written.
- Names are still virtual; nothing here knows about the 16-register file.
- Branch offsets are not yet resolved; labels are resolved by the LIR pass.

`MIROptimizer::optimize` is intentionally conservative and currently **returns
its input unchanged** — scaffolding elimination happens in LIR so that "how many
instructions were dropped" stays visible in `LIRBuilder::scaffold_dropped` and
a contract test can pin O0 ≡ O2 byte-for-byte.

### 4.3 LIR (`lir.rs`)

`LIRInst { op: LIROp, dest, src1, src2, imm: u32, line }` with 4-bit register
fields. Invariants:

- At most 16 GPRs; allocation is by **lowest free slot** with lifetime
  reclamation (`last_ref` pre-scan), extended across any loop interval that
  intersects the name's lifetime. Exhaustion is a hard
  `register overflow (max 16 GPRs)` error — never a silent drop.
- `LIROp`'s discriminant *is* the opcode byte (80 variants, `0x00`–`0xFF`,
  grouped by family: WOP `0x1x`, MOP `0x2x`, TOP `0x3x`, POP `0x4x`, EMQ `0x5x`,
  BRH `0x6x`, LSU `0x7x`, scalar `0x9x`, SEC/PQC `0xAx`/`0xBx`, WOPX `0xCx`,
  EWOP `0xDx`, MOPX `0xEx`, SYS `0xFx`, plus GWIDE `0x8x` and the opt-in
  inverse bytes `0x15/0x19/0x93/0x96`). Note the deliberate overlap: the HYBRID
  opcodes `0x92/0x95/0x99/0x9D/0x9E/0x9F` share the scalar high nibble, which is
  documented in the enum.
- Dead literals (`MLi` whose destination no instruction reads) are dropped, and
  a literal that is live is materialised with encodings the RTL and the
  independent simulator both decode: `TTC rd, #0` for zero, then `MSP rd, rd,
  #imm` when the value is non-zero. `LLI` (the narrow `0xB7` form) is never
  emitted: no consumer decodes it.
- `qft`/`qq` sites are bound **in place** (`rd == rs1`) or rejected, because the
  machine's arms serve only that shape.
- Branch labels and offsets are resolved **in instruction counts**, matching the
  RTL convention `pc + 1 + sign_extend(imm12)`; wide (2-word) instructions still
  count as one instruction.
- Scaffolding with no QIS2 meaning (`MLi` remnants, `MJmp`/`MBranch`/`MRet`
  forms that only exist to structure MIR) is eliminated and counted, not
  silently discarded.

### 4.4 The Bennett pass (in `mir.rs`, driven by the CLI)

A separate, **opt-in** analysis over real front-end MIR:

1. classify every instruction as R (reversible/lossless), S (soft-reversible
   with error bound ε), or I (irreversible);
2. compute `R/total` or `(R+S)/total` (`GateMetric::ROnly` / `RPlusS`) and
   compare against `BennettPass::DEFAULT_THRESHOLD = 0.70`;
3. if the gate is open, find destination-last-use sites and inject inverses
   where an ISA inverse exists and the effect is confined to the destination;
4. emit Bennett clock landmarks (`RevMarker`, `CheckpointBarrier`, `RevEnd`)
   unless `--no-landmarks`;
5. optionally take the R2 arm (`--r2`): a 512-bit field snapshot
   (`OP_PSI_SAVE 0x1E`) plus reverse-order undo, with `OP_PSI_RESTORE 0x1F`.

`BennettResult` reports counts, fractions, gate value, eligible/injected/
unencodable/in-place/skipped sites, coverage, extension inverses and
`post_injection_mir` length. The pass is *never* on the default compile path,
and a test asserts the default path's stream is unchanged.

## 5. Lowering passes, in execution order

| # | Pass | Input → output | Invariant it protects |
|---:|---|---|---|
| 1 | Lexing + attribute validation (`lib.rs`) | text → `Vec<Token>` | unknown `@attribute` and stray `@` are hard errors; all lexical diagnostics are returned at once |
| 2 | Parsing (`ast.rs`) | tokens → `Program` | attributes only on `let`/functions; right-parenthesis and type names validated |
| 3 | HIR construction (`hir.rs`) | `Program` → `HIRInst[]` | declaration, arity, branch-mnemonic, capability and cross-domain discipline |
| 4 | MIR lowering (`mir.rs`) | HIR → `MIRInst[]` | literals materialised; labels and jump targets separated; errors are hard failures |
| 5 | MIR optimisation (`mir.rs`) | MIR → MIR | currently identity; pinned by a byte-equality test |
| 6 | LIR lowering (`lir.rs`) | MIR → `LIRInst[]` | 16-GPR bound, in-place-only sites, deterministic encodings, gaps recorded |
| 7 | Encoding-gap policy (`lir.rs`) | LIR → LIR | an operation with no encoding becomes `NOP` **and** is reported as `(name, line)`; `--strict-encoding` turns that into exit 1 |
| 8 | Emission (`lir.rs`) | LIR → bytes | QIS2 header/checksums; write failure is a compile error |
| 9 | Simulation (`sim.rs`) | bytes → machine state | size/checksum validation, decode legality, faults surfaced as errors |

Two passes are deliberately outside the pipeline: `retreat.rs` (a scheduler and
audit for the design's retreat network, reachable only by explicit calls) and
`vector_rep.rs` (an analysis of emitted bytes, called by the simulator front
end).

## 6. The QIS2 container

`QISEmitter::emit` writes a little-endian container; `load_qis_binary_ext`
validates it. Layout:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `QIS2` |
| 4 | 2 | version `u16 = 0x0300` (the minimum version at which the checksum is verified) |
| 6 | 4 | `n_words` — instruction words, **excluding** the appended `HLT` terminator |
| 10 | 8 | `entry_point: u64 = 0` |
| 18 | `4·n_words` | instruction words (one 4-byte word each, plus payload words) |
| … | 1 | appended `HLT` word (opcode `0xFF`) |
| … | 4 | symbol count |
| … | var | symbols: `u8 name_len`, name bytes, `u32 offset`, `u8 kind` (0 fn, 1 global, 2 local, 3 label) |
| … | 4 | `debug_info_offset: u32 = 0` |
| … | 4 | checksum: wrapping `u32` sum of every preceding byte |

Two symbols are always emitted: `entry_point` (offset 0, function) and `_end`
(offset `(n_words + 1) · 4`, label).

**Instruction word layout** (control word):

```
bits  0..7   opcode
bits  8..11  dest
bits 12..15  src1
bits 16..19  src2
bits 20..31  imm12
```

Two wide forms exist:

- **GWIDE** (`0x80` opcode): `dest`, `src1`, a 4-bit sub-opcode in bits 16–19,
  followed by a second word carrying the full 32-bit immediate. Used for
  `LONG_*` operations and for `LLI` (which is always wide because the narrow
  `0xB7` byte has no decoder arm).
- **EWOP** (`EWADD 0xD0`, `EWMUL 0xD1`, `EWSUM 0xD2`): always **two words** — a
  control word plus a payload word. The reference core steps `PC+2` for this
  family and ignores the payload; emitting one word made the core swallow the
  following instruction (measured and documented in `encode_inst`).

Because the register fields are 4 bits, the register file is 16 GPRs by
construction; the emitter asserts this in debug builds.

## 7. The simulator

`load_qis_binary_ext(path, isa_rev_ext)` checks the magic, the version, the
declared word count against the file length and (from `0x0300`) the trailing
checksum; it returns `Err(String)` on any mismatch. `load_qis_binary` is the
defaults-only wrapper. A truncation, a bit flip or an unknown opcode is a load
error, not a warning.

`QISSimulator` is a **pipelined interpreter**: `step()` advances fetch, decode,
execute and write-back registers by one cycle, so one call does not necessarily
retire one instruction — a fact two tests explicitly encode (one asserts
`inst_retired == 1` after driving the pipeline to quiescence). `run(max_cycles)`
loops until halt or the cycle budget. The machine model includes:

- `RegFile`: 16 GPRs (`u32`), a 16-lane wave field with independent real and
  imaginary `u16` lanes, a 64-bit `ACC`, a status latch, entropy counters, a
  barrier counter, and the 5-domain energy ledger from `domain_fsm.rs`;
- a latency model (`QISOp::latency`) that inserts bubbles: e.g. `WCONV 4`,
  `WATT 8`, `WPOOL 3`, `MAC 12`, `MMA 16`, `QFT 8`, `SEC_* 8–10`,
  `HYB_H2LOG 2`, `PSI_SAVE/RESTORE 8`;
- `QISOp::family()` reporting the ISA family (WOP, GWIDE, CU, MOP, LSU, TOP,
  EMQ, QOP, POP, BRH, SYS, LW, SEC, HYB) — used by dumps and analysis;
- undo-state bookkeeping behind `arm_bookkeeping`: an 8-entry state stack
  (`PSI_STACK_DEPTH`), a 16-entry control-flow resume file (`CF_RESUME_DEPTH`),
  and 4 checkpoint slots of 1,152 bits each (`CKPT_RECORD_BITS`, payload
  `512 + 512 + 64 + 32 + 17`); `QISSimulator::new` arms it, and tests that only
  need the forward path disarm it explicitly;
- a close model (`CloseModel::{Never, OnHlt, OnPcExhausted}`, default `Never`)
  and the reason each was chosen is documented in the enum; the default means
  emitted artifacts (which exclude the terminator from `n_words`) never close a
  region, which is the shipped behaviour;
- `QSL_SIM_PSI` (seed 16 lanes pre-run), `QSL_SIM_UNDO=1` (print undo/close
  counters) and `QSL_CLOSE_MODEL` (select a close model) environment hooks;
- dump support (`--dump`) and a VCD writer (`--vcd`);
- `vector_rep::identify` on the loaded stream, printed as `VecRep:` so the
  chosen vector representation is never implicit.

Simulator faults (an inverse applied where the machine has none, an arm that
refuses its undo entry, an E7 domain-budget violation) set `sim.fault`; the CLI
prints it and exits 1 rather than reporting success.

## 8. Test strategy

### 8.1 Rust unit tests (what `cargo test` runs)

There are **155 `#[test]` functions**, all inline in `src/`; there is no
`tests/*.rs` file, so `cargo test --all-targets` runs only the library tests.

| Module | Tests | What they pin |
|---|---:|---|
| `sim` | 68 | executor semantics per opcode, decoder legality, checksum/truncation, pipeline behaviour, undo arms, checkpoints, close models, vector probe |
| `lib` | 34 | end-to-end compile → load bytes → simulate; lexical/attribute/arity/register-overflow failure contracts; golden binary size 93 B and wave-field op order; E8 loop back-edges; C35 if/else; C41 literal materialisation; SEC/HYBRID golden values; texture-refusal; graphics pipeline encodings |
| `mir` | 27 | classification (R/S/I), gate arithmetic, injection eligibility, in-place `qft`/`qq`, matrix/vector lowering, optimiser identity, Bennett error cases, paper cross-check (the one that needs `papers/`) |
| `retreat` | 15 | region scheduling, re-execution audit (can fail), snapshot/restore ordering |
| `domain_fsm` | 8 | 12-step transition order, per-domain budgets, rejection without state change |
| `vector_rep` | 3 | static-lane identification; dynamic family registered but unreachable |

Two tests are notable as *contract locks* rather than feature tests:

- `test_lexical_contract_positive_control` asserts the exact binary size
  (93 bytes) and the wave-field instruction order
  `WCONV, WATT, WPOOL, PASS, MRT, BARRIER`, plus that the return value lands in
  `r0` — a change to codegen must be adjudicated, not absorbed.
- `test_optimiser_preserves_behaviour_and_stream` asserts O0 and O2 produce
  identical streams, which is why MIR optimisation cannot be turned on without
  re-adjudicating that contract.

Tests write `.qis2` files into the package directory (`control.qis2`,
`test_*.qis2`). The compiler is deterministic and the committed fixtures are
byte-identical to what the tests produce (27/27 SHA-256 hashes unchanged across
a full run — measured, see REVIEW).

### 8.2 Python corpora (`qslc/tests/`, not run by Cargo)

Five corpora and 31 scripts, carried over from the monorepo:

| Directory | Contents | Purpose |
|---|---|---|
| `defect_contract/` | adjudicated baselines (`adjudicated.json`, `baseline_hashes.json`), evidence JSON, probe `.qs` | re-compile corpus and diff streams against adjudicated expectations |
| `independent_sim/` | `isa_sim.py` (independent QIS-1 semantics + two cores), `qis2.py` (second container implementation), `crosscheck.py`, `rtl_crosscheck.py`, vectors, results | second-implementation cross-check of the simulator; RTL leg needs `weave_summer_os` |
| `frontend_reach/` | `.qsl` programs + expected build artifacts + `run_frontend_reach.py` | proves each front-end feature is reachable from source to bytes |
| `isa_gap_probe/` | probe scripts + JSON evidence | locates and characterises ISA/encoding gaps |
| `divergence_mutants/` | mutant `.v` files, mutant definitions, large JSON artifacts | mutation-style divergence measurement |

These are manual instruments, not a CI gate. They need `python` and, for the
RTL leg, the monorepo packages; the repository's `verify.py` only checks that
they are syntactically valid Python.

### 8.3 In-binary self-tests and CI

`qslc --test` recompiles seven embedded programs and reports PASS/FAIL per
program; `qslc --simtest` runs six hand-built instruction sequences through the
simulator. Both write artifacts into the working directory and are useful as a
smoke test on a machine without Cargo test harnesses.

CI (`.github/workflows/ci.yml`) resolves the workspace, builds, runs the test
suite with the monorepo-dependent test excluded, runs the full suite as a
non-blocking informational step, and runs `python verify.py`.

## 9. Error handling

A single diagnostic type crosses all layers:

```rust
pub struct CompileError { pub message: String, pub line: usize, pub col: usize }
pub struct CompileResult {
    pub success: bool, pub errors: Vec<CompileError>, pub binary: Vec<u8>,
    pub binary_size: usize, pub compile_time_ms: f64,
    pub hir_count: usize, pub mir_count: usize, pub lir_count: usize,
    pub encoding_gaps: Vec<(String, usize)>,   // (operation name, source line)
}
```

Failure is **hard at every stage**: lexical errors, unknown attributes, parse
errors, undeclared identifiers, unknown calls, wrong arity, cross-domain
composition, register overflow, in-place-only site violations, unencodable
inverses, and output-write failures all set `success = false` (or return
`Err`) instead of silently degrading. The one intentional "soft" failure is an
operation with no QIS2 encoding: it is lowered to `NOP`, recorded in
`encoding_gaps`, printed by the CLI, and only becomes a non-zero exit under
`--strict-encoding`.

CLI exit codes, measured:

| Situation | Exit |
|---|---|
| successful `compile` / `sim` / `run` / `bennett` | 0 |
| compile failure (parse, semantic, register overflow, write failure) | 1 |
| simulator load/run fault | 1 |
| `--strict-encoding` with a gap | 1 |
| `compile` with no input file | 1 |
| `sim` / `bennett` with no input file | **0** — the message is printed but `main` returns normally (see REVIEW F7) |

## 10. Invariants worth keeping

1. Every stage's error path returns diagnostics; no stage panics on user input
   (the crate has **zero `unsafe` blocks**).
2. Registers are 4-bit; more than 16 live values is an error, never a silent
   spill.
3. Branch offsets are in instruction counts, not bytes or words.
4. EWOP instructions are two words; `PC+2` is the reference behaviour.
5. The appended `HLT` is not counted in `n_words`, and the loader stops at
   `n_words`.
6. The checksum is the wrapping byte sum and is verified for version ≥ `0x0300`.
7. The default path is byte-stable: opt-ins (`--isa rev-ext`, `--isa v3.4`,
   `--no-landmarks`, `--r2`) are the only ways to change the stream, and each
   has a documented default-off justification in the code.
8. Compilation is deterministic; fixtures can be regenerated and compared.
9. `qslc/src/**` and `qslc/Cargo.toml` are provenance-locked: changes belong in
   the monorepo and must flow back through the export tool.

## 11. Known deviations and open ends

Summarised here, evidenced in [docs/REVIEW.md](REVIEW.md):

- one test depends on the monorepo's `papers/` corpus and cannot run standalone;
- `MIROptimizer::optimize` is an identity pass, so `-O` levels are currently
  cosmetic for MIR (the flag still gates whether the pass is invoked);
- the `--allow-encoding-gaps` / `allow_encoding_gaps` plumbing is dead: the
  lowering records gaps and emits `NOP` regardless, and `--strict-encoding` is
  opt-in although the help text calls it the default;
- the crate is not rustfmt-formatted (all 12 files differ);
- several comments carry monorepo paths and stale counts (e.g. `CloseModel`
  quotes "145 / 0" tests where the current suite is 155), which are harmless to
  the build but misleading to a reader;
- `lib.rs` contains five duplicated "ROUTE A2 END TO END" comment banners and
  repeated blank lines — an editing artifact, not code.
