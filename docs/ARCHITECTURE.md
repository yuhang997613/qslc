# Architecture — `qslc`

Standalone QSL → QIS2 compiler and simulator. One crate, zero dependencies,
22,098 lines of Rust across 12 modules. This document maps the crate, states the
invariants each IR carries, walks every lowering pass, specifies the emitted
container byte-for-byte, describes the simulator model, and records the test
strategy.

Everything here was read from the source at version `0.4.0`; commands and their
exit codes are in [`REVIEW.md`](REVIEW.md). Where the code and its own comments
disagree, the disagreement is reported here rather than smoothed over.

---

## 1. Crate and module map

`qslc` builds both a library (`lib.rs`) and a binary (`main.rs`) with the same
name. The library owns the whole pipeline; the binary is argument parsing,
printing and exit codes.

| Module | Lines | Responsibility | Key types |
|---|---:|---|---|
| `lib.rs` | 967 | Compile driver: stage sequencing, error aggregation, `CompileResult` | `QSLCompiler`, `compile()`, `compile_file()` |
| `main.rs` | 523 | CLI: subcommand dispatch, flags, printing, exit codes | `print_usage`, `cmd_compile`, `cmd_sim`, `cmd_run`, `cmd_bennett` |
| `token.rs` | 383 | Lexer with error collection | `TokenType`, `Token`, `Lexer` |
| `ast.rs` | 818 | Parser → AST; attribute whitelist; type hints | `Program`, `FnDef`, `Stmt`, `Expr`, `TypeHint`, `Attr`, `Parser` |
| `hir.rs` | 788 | HIR construction + semantic checks (names, arity, attributes, domains) | `HIROp` (34), `HIRInst`, `HIRBuilder` |
| `mir.rs` | 2,806 | MIR lowering, lane expansion, label merge, optimizer entry points, Bennett pass | `MIROp` (45), `MIRInst`, `MIRBuilder`, `MIROptimizer`, `BennettPass` |
| `lir.rs` | 1,417 | Register allocation, opcode selection, QIS2 emission | `LIROp` (80), `LIRInst`, `LIRBuilder`, `QISEmitter`, `SymbolTable` |
| `sim.rs` | 12,644 | Decoder, machine state, 4-stage simulator, VCD, debugger, sim tests | `QISOp` (86), `DecodedInst`, `RegFile`, `QISSimulator`, `CloseModel` |
| `retreat.rs` | 1,405 | Default-off "retreat network" (A-4) reversible-execution experiment | `retreat::*` |
| `domain_fsm.rs` | 116 | Five-domain energy ledger and the 12-step coupling FSM | `DOMAINS`, `FSM_12`, `DomainEnergy` |
| `vector_rep.rs` | 186 | Identifies which vector representation an artifact uses | `VectorRepresentation`, `VectorReport`, `identify` |
| `error.rs` | 45 | Diagnostics and result types | `CompileError`, `CompileResult` |

Dependency direction is strictly downward and acyclic:

```
main ──► lib ──► token ──► error
             ├─► ast ──► token, error
             ├─► hir ──► ast, error
             ├─► mir ──► hir, error
             ├─► lir ──► mir, error
             ├─► sim ──► lir, domain_fsm
             ├─► vector_rep ──► sim
             └─► retreat (default-off; not called by the driver)
```

`main.rs` never reaches into a stage directly except through `qslc::` public
items; `bennett` is the one command that drives `mir` and `lir` itself.

## 2. Compile driver and the error contract

`QSLCompiler::compile(&self, source, filename)` is a straight line of six
stages. Each stage returns its own diagnostics into `CompileResult`; the driver
short-circuits only after a stage has failed, and every failure sets
`success = false` and leaves `binary` empty.

```rust
let tokens = Lexer::new(source).tokenize();          // token.rs
result.errors = lexer.take_errors();                 // hard fail, do not parse
// attribute whitelist check over tokens              // ast::Parser::is_known_attribute
let program = Parser::new(tokens).parse_program()?;  // ast.rs
let hir     = HIRBuilder::new().build(&program);     // hir.rs
let (mut mir, mir_errors) = MIRBuilder::lower(&hir); // mir.rs
if opt_level >= 1 { mir = MIROptimizer::optimize(&mir); }
let lir     = LIRBuilder::new().lower(&mir);         // lir.rs
let binary  = QISEmitter::emit(&lir, filename)?;     // lir.rs
```

Stage contracts, all of them test-enforced:

| Stage | Failure is | Diagnostic shape |
|---|---|---|
| Lexer | unknown character, unterminated string, unterminated block comment | `CompileError { message, line, col }`; parsing is skipped entirely |
| Attribute scan | `@foo` that is neither `@builtin` nor a shader stage | `unknown attribute '@foo'` |
| Parser | syntax | first parse error returned, with line/col |
| HIR | undeclared identifier, unknown call, branch mnemonic used as a call, wrong arity, cross-domain combination, unsupported builtin | `[HIR] ...` prefixed messages |
| MIR | unhandled HIR op, literal out of range | `[MIR] ...` |
| LIR | unknown MIR op / register overflow | `[LIR] ...` |
| Emitter | write failure or unencodable wide immediate | `cannot write output binary '<path>': <err>` |

`CompileResult` also reports `hir_count`, `mir_count`, `lir_count`,
`binary_size`, `compile_time_ms` and `encoding_gaps: Vec<(String, usize)>` — the
last being the list of operations that had no QIS2 encoding and were lowered to
`NOP` (name, source line). Gaps are *recorded*, not swallowed: the CLI prints
them, and `--strict-encoding` converts them into exit code 1.

## 3. The three IRs and their invariants

### 3.1 HIR — name-level, pre-allocation

`HIRInst { op: HIROp, args: Vec<String>, result: String, line }`, 34 ops. A HIR
program is a flat instruction list produced by walking the AST; nested
expressions become temporary names.

Invariants:

1. **Every value has a name.** Locals keep their source names; temporaries are
   `%rN` (from `new_reg("r")`). Functions are emitted as `HConst` aliases whose
   argument is `fn.<name>`.
2. **Scaffolding is explicit.** `let x = <expr>` emits an `HConst` that aliases
   `x` to the expression's name; the alias is not a copy and is resolved later
   (MIR `materialise_aliases`).
3. **Declaration is tracked.** `declared` holds every `let` target, assignment
   target and function parameter; reading a name not in it is a hard error.
   `%`-prefixed temporaries are exempt; `default_sampler` is pre-seeded because
   `tex2D(tex, uv)` synthesises it in the parser.
4. **Vector-ness is tracked.** `vec_regs` marks names holding vector values, so
   `+`, `-`, `*` on vectors take the lane path instead of scalar ALU.
5. **Domain is tracked.** `domains` maps a name to `P`/`E`/`M`/`Q`/`Th` by the
   family of the instruction that produced it; combining two names with
   different domains is a hard error. `WOP` (wave) is a medium and `SEC` is a
   check, so neither carries a domain.
6. **Arity is checked against the execution unit's ports**, not against the
   corpus (`builtin_arity_base`): `qent`/`mac` take exactly 2, `qq`/`emq_cpmg`
   exactly 1, `qft`/`wconv` 1..2, `wconv2d`/`wpool2d`/`wnorm2d`/`ewadd`/`ewmul`/
   `ewsum` exactly 1, `wrop`/`wcb`/`wdepth` exactly 3, unknown names fall back to
   1..3. The hard upper bound of 3 is structural: a MIR instruction has only
   `src1`/`src2`/`imm`.
7. **Labels** are `L1`, `L2`, … and are attached to branch/loop scaffolding for
   the MIR label-merge pass.

### 3.2 MIR — machine-shaped, names still symbolic

`MIRInst { op, dest, src1, src2, imm: i32, label, target, line, func, epsilon }`,
45 ops: 23 computational (`MLi`, `MQop`, `MWop`, `MMop`, `MTop`, `MBarrier`,
`MJmp`, `MBranch`, `MRet`, `MNop`, 13 `MWv*`/`MWtex` vector ops), 10 `*Reverse`
R-class inverses, 9 `*Reverse` S-class (bounded-error) inverses, and 3 Bennett
clock landmarks (`RevMarker`, `CheckpointBarrier`, `RevEnd`).

Invariants:

1. **Three operand slots.** `dest`, `src1`, `src2` carry MIR value names; `imm`
   carries either a literal forwarded from the source or a family-specific
   encoding field. No instruction reads more than `src1`, `src2`, `imm`.
2. **`label` and `target` are different things.** `label` means "this word is
   where that label lands"; `target` means "jump to that label". Merging them
   (the historical bug) made back edges disappear, because a branch could not
   both name its own landing site and carry the jump destination.
3. **Labels are merged into real instructions, never appended.** Label markers
   (`MNop` with a label and no target) are folded onto the next real instruction
   so the MIR length — and therefore register live ranges — does not move.
4. **Literals become immediates, not registers** for the immediate-carrying
   families (`wconv`, `watt`, `wpool`, `msp`, `mrt`, `mma`, `ttc`, `qft`, `qwt`,
   `emq`, `emq_rabi`, `pop_poe`, `pop_ptr`, `qrn`). Integer text is parsed as
   `i64` and admitted in `[-2^31, 2^32-1]` as a 32-bit pattern; fractional text
   is Q8.8. Out-of-range is a diagnostic — never saturation, never zero.
   Non-immediate families keep the historical `imm = args.len()` convention.
5. **Aliases are materialised after lowering.** Every `HConst` alias is resolved
   in a post-pass, so a name bound to a literal or to another name gets a real
   defining instruction. Skipping this is the C20 defect: reads of
   never-initialised registers with no diagnostic.
6. **Vectors become lane bindings.** `lanes: name → [lane names]`. Construction
   and swizzle vanish at compile time; arithmetic expands into encoded scalar
   instructions. The target has no vector unit, so this is not an optimization —
   it is the only representation available.

### 3.3 LIR — encoded, registers assigned

`LIRInst { op: LIROp, dest: u8, src1: u8, src2: u8, imm: u32, line }`, 80
opcode-assigned variants. Opcode bytes are the *encoding*, spelled out in the
enum (`QQ = 0x00`, `WCONV = 0x10`, `BARRIER = 0xF0`, `HLT = 0xFF`, …), and four
inverse encodings (`SUB 0x93`, `QFT_INV 0x96`, `WSCALE_INV 0x15`, `UNPOOL 0x19`)
exist only under `--isa rev-ext`.

Invariants:

1. **`dest`/`src1`/`src2` are 4-bit** (< 16). `encode_inst` asserts this in debug
   builds and masks in release builds.
2. **16 registers, lifetime reuse.** Allocation takes the lowest free slot.
   `last_ref` is pre-scanned; a name whose last reference is before the current
   index is released first. The historical "allocate monotonically" version
   overflowed at 16 live names and silently truncated the program.
3. **Live ranges are loop-aware.** A name whose live range intersects any loop
   interval (a back edge `target ≤ i`) has its range extended to cover the loop,
   transitively. Without this, a register freed at the end of a loop body is
   read with someone else's value on the next iteration.
4. **A word, not an instruction, is the unit of address.** `inst_words()`:
   `LLI` is always 2 words, `EWOP` (`0xDD0/0xD1/0xD2`) is always 2 words, any
   other op with `imm > 0xFFF` that has a LONG form is 2 words, everything else
   is 1. Branch offsets are counted in *words*.
5. **Scaffolding is dropped and counted.** `MLi`, `MJmp`, `MBranch`, `MRet` with
   no QIS2 semantics increment `scaffold_dropped` instead of disappearing
   silently.
6. **Encoding gaps are recorded, not hidden.** A MIR op with no encoding path
   appends `(func, line)` to `encoding_gaps` and lowers to `NOP`.
7. **In-place coalescing for `qft`/`qq`.** Where the destination may be bound to
   the source's register without changing the answer, it is — because the
   machine only serves those sites in the `op rd, rd` shape. Counted in
   `in_place_coalesced`. It is a register choice, not an inverse choice.

## 4. Lowering passes

| # | Pass | Where | What it does | Notable rule |
|---|---|---|---|---|
| 1 | Lexing | `token::Lexer` | chars → tokens, collecting errors | never silently skips a character |
| 2 | Parsing | `ast::Parser` | tokens → `Program` | attribute whitelist; `\|>` becomes a call with the piped value as first operand |
| 3 | HIR build | `hir::HIRBuilder::build` | AST → flat HIR | one shared diagnostics vector; all errors reported in one pass |
| 4 | MIR lowering | `mir::MIRBuilder::lower` | HIR → MIR | alias collection, lane map, literal→imm, then label merge and alias materialisation |
| 5 | "Optimization" | `mir::MIROptimizer::optimize` | **identity** (`mir.to_vec()`) | see REVIEW finding F2; the pass exists as a named seam with a behaviour-preservation test |
| 6 | LIR lowering | `lir::LIRBuilder::lower` | MIR → LIR | pre-scan live ranges, loop-interval extension, lowest-free-slot allocation, opcode selection, word accounting |
| 7 | Emission | `lir::QISEmitter::emit` | LIR → bytes | header, words, symbol table, checksum; write failure is an error |

### 4.1 Vector lane expansion (inside pass 4)

`hint_lanes(TypeHint)` maps `float2/int2/uint2 → 2`, `float3 → 3`, `float4 → 4`,
`float2x2 → 4`, `float3x3 → 9`, `float4x4 → 16`. A vector declaration without an
initializer becomes correctly-arity zero lanes. `MWvconstruct`/`MWvswiz` are
erased; `MWvadd`/`MWvmul`/`MWvneg` expand into `MAC`/`MUL`/`ADD` sequences;
`dot`, `cross`, `normalize`, `lerp`, `saturate`, `clamp` lower onto the same
scalar surface. Uninitialized lanes, mismatched lane counts and missing lane
bindings are diagnostics.

### 4.2 The Bennett pass (available, not on the default path)

`BennettPass` (in `mir.rs`) implements dest-last-use liveness, R/S/I
classification, a threshold gate (`DEFAULT_THRESHOLD = 0.70`, metrics `ROnly`
and `RPlusS`), and reverse-operator injection. It is reachable only via
`qslc bennett` and the `MIROptimizer::optimize_with_bennett*` family; it is
**not** wired into `compile()`. After V-4 the injector emits no reverse operator
at all — the tests assert exactly that (`test_v4_emits_the_forward_program_and_
nothing_else`), which is why `--r2` and `--no-landmarks` are inert.

## 5. The QIS2 container

Emitted by `QISEmitter::emit`; parsed by `sim::load_qis_binary_model`. All
integers are little-endian.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `QIS2` (`0x51 0x49 0x53 0x32`) |
| 4 | 2 | version, currently `0x0300` (declares "has checksum") |
| 6 | 4 | `n_words` — code words, including LONG payload words |
| 10 | 8 | entry point (always 0) |
| 18 | 4 × `n_words` | instruction stream, one or two words per instruction |
| … | 4 | **trailing `HLT` word** (see deviation below) |
| … | 4 | `symbol_count` |
| … | var | symbol records: `u8 name_len`, name bytes, `u32 offset`, `u8 kind` (0 function, 1 global, 2 local, 3 label) |
| … | 4 | `debug_info_offset` (always 0) |
| … | 4 | checksum = `sum(bytes[0 .. len-4]) mod 2^32` |

Symbol table always contains `entry_point` (offset 0, function) and `_end`
(offset `(words + 1) * 4`, label).

**Word layout** (32-bit):

```
bits  0..7   opcode
bits  8..11  dest   (rd)
bits 12..15  src1   (rs1)
bits 16..19  src2   (rs2)
bits 20..31  imm    (12-bit)
```

**Wide forms.** If `imm > 0xFFF` and the op has a LONG form — or the op is `LLI`
— the instruction is two words: control word `0x80 | opcode-subop<<16 | rd<<8 |
rs1<<12`, followed by a full 32-bit immediate payload. A second wide form,
`0x81`, declares a payload count `K` in `imm[31:28]` and folds `Σ payload` into
`imm`; `0x80` subop 6 (`LONG_ADD2`) carries two payloads and folds their sum.
`EWOP` (`0xD0/0xD1/0xD2`) is always two words, because the RTL advances `PC` by 2
for that family; the second word is padding the execution unit never reads.

**Integrity.** The loader rejects: files shorter than 18 bytes, a bad magic, a
truncated instruction stream (explicitly *not* "program ends here"), a wide
instruction whose payload is missing, an unknown wide subop, `K = 0`, and — for
`version >= 0x0300` — a checksum mismatch.

**Documented deviation.** `emit()` computes `n_words` from the LIR list and
appends the `HLT` word afterwards, so the terminator sits *outside* the declared
code length. The loader reads exactly `n_words` words, so on every emitted
artifact the `HLT` is not loaded and the `HLT` decode arm is unreachable. The
source calls this out explicitly in `sim.rs::load_qis_binary_model`, and the
default `CloseModel::Never` is the state in which neither named close event
(`HLT` or `pc` exhaustion) fires. Consequences are measured in the repository's
own history: 0 of 108 corpus rows ever run an undo walk. Programs terminate by
running off the end of the loaded list.

## 6. The simulator

`QISSimulator` is a cycle-stepped model: `step()` advances one cycle and returns
`false` when the machine is done; `run(max_cycles)` loops until then or until the
cap. The pipeline is 4 stages — fetch / decode / execute / writeback — each
holding an `Option<DecodedInst>` (plus the instruction index, which the branch
arms need as a base address).

**Per-cycle order** (as written in `step`):

1. If halted and nothing is in writeback → stop.
2. `cycle += 1`; retire the writeback word (and latch `status = 0xFF` unless it
   is `HLT`/`NOP`/`BARRIER`).
3. Execute the word in execute — through the **undo leg** (`walk_word`) instead
   of its body when `rev && rev_backward`, i.e. while walking a closed region
   backwards.
4. Advance decode→execute, fetch→decode.
5. Apply a pending branch flush: the two younger words are squashed and 2 stall
   cycles are charged.
6. Fetch the next word (forward at `pc`, or backwards `pc-1`/resume point while
   walking).
7. Classify the word for §3.3 capability 2, publish the pipeline-stage label and
   push a `SimSnapshot` onto the trace.

**Machine state** (`RegFile`): `gpr[16]`, `vreg[16][4]` (f32 — a dynamic vector
register file that **no opcode can currently reach**, see `vector_rep.rs`),
`psi_re[16]`/`psi_im[16]` (the 512-bit wave field), `acc: u64`, `status`,
`barrier_cnt`, `entropy_s/t/m`, `pc`, `discard`, `dmem[4096]` on the simulator,
plus the reversible-execution file: `h_stack` (undo-state entries, capacity
`PSI_STACK_DEPTH = 8`, tagged 528-bit entries), `ckpt[4]` (pebble records),
`rev`/`rev_backward`/`region_base`/`arm_bookkeeping`, and counters
`undo_pops`, `s1`, `retained_writes_skipped`, `field_out_written`.

**Five-domain budget.** A wide `TTC` (`LONG_TTC`) is a coupling trigger: it
charges `imm & 0xFF + 1` through all twelve steps of the coupling FSM
(`domain_fsm::FSM_12`), and a budget violation sets `status = 0xE7` and halts.
Narrow `TTC` is exempt because it is used as a zero-seed materialisation carrier.

**Faults.** Every arm follows one convention: record the reason in
`sim.fault`, set `status = 0xEE`, halt. `run_simulation_ext` turns a recorded
fault into `Err`, so a refused inverse is a non-zero exit and never a quietly
different answer.

**Observability.** `--dump` prints GPRs, PC/pipeline/status, barrier count,
entropy, ACC and the sixteen PSI lanes. `--vcd` writes a value-change dump.
`QSL_SIM_UNDO=1` adds close model, undo pops, `S1` re-executions, retained skips,
field-out and the step-4 claim. `QSL_SIM_DMEM`, `QSL_SIM_PSI` and
`QSL_CLOSE_MODEL` are opt-in observers with zero effect when unset. `QISDebugger`
adds breakpoints, stepping and snapshot inspection for library users.

Cycle accounting is not the RTL's: 8 instructions produced 12 cycles for the
demo program (4-stage fill plus drain), IPC 0.667.

## 7. Test strategy

Three layers, only one of which runs in CI.

### 7.1 In-crate unit tests — 155 tests, no fixtures on disk

| Module | Tests | What it pins |
|---|---:|---|
| `sim.rs` | 68 | decoder/loader integrity, per-family arithmetic (qexp, qsqrt, WCONV/WATT/WPOOL/WNORM round trips), undo-state stack discipline, close-model differences, energy budget, VCD |
| `lib.rs` | 34 | end-to-end compile of every language feature; every failure contract (lexer, attributes, arity, unknown calls, undeclared names, register overflow, unwritable output); SEC/HYBRID emission + 14 golden arithmetic values; shader stages; vectors and matrices |
| `mir.rs` | 27 | lowering rules (sub/div have no encoding, lane expansion, matrix-vector), literal→imm, wide immediates, refusals, Bennett pass classification/gate/coverage/injection |
| `retreat.rs` | 15 | the default-off retreat network on real corpus sources (no-op on the shipped path by construction) |
| `domain_fsm.rs` | 8 | 12-step FSM shape, no self-coupling, budget accounting |
| `vector_rep.rs` | 3 | the dynamic vector register file has no opcode; compiler output is static-lanes |

Tests use inline source strings and write artifacts to `std::env::temp_dir()`,
so they are hermetic apart from the one cross-repository test below.

### 7.2 The one cross-repository test

`mir::tests::test_bennett_end_to_end_on_real_programs` walks
`<CARGO_MANIFEST_DIR>/../papers/*/qsl_gate_v3.qs` and asserts the real MIR does
not clear the 0.70 gate. The `papers/` tree is not part of this repository, so
the test panics at its own `expect("papers/ must be readable")`. It is skipped in
CI and in the `Makefile`; see [`REVIEW.md`](REVIEW.md) finding F1.

### 7.3 Committed evidence harnesses (Python, not wired to CI)

`qslc/tests/` holds the differential and contract instruments from the research
program and their committed result JSON:

| Directory | Instrument | Needs |
|---|---|---|
| `independent_sim/` | `crosscheck.py` (Rust vs an independent Python decoder/simulator), `isa_sim.py`, `vectors.py`, `rtl_crosscheck.py` | `target/release/qslc.exe`; RTL cross-check needs `iverilog`, `qis_rtl/`, `weave_summer_os/` |
| `defect_contract/` | `run_contract.py` + 28 probe programs: every layer's failure must be a diagnostic with exit 1, and accepted programs must be byte-identical to the pre-contract baseline | `target/release/qslc.exe` |
| `frontend_reach/` | `run_frontend_reach.py`: the six front-end mappings that were previously refused | `target/release/qslc.exe` |
| `divergence_mutants/` | `run_mutants.py`: replay the frozen v3.4 divergence defect by defect | `qis_rtl_v35/` RTL sources |
| `isa_gap_probe/` | liveness/shape/attribution probes against `papers/Bennett_Compiler` | `papers/` |

These scripts resolve the binary as `<repo>/target/release/qslc.exe` and read
sibling monorepo trees, so **they cannot run in this standalone checkout**. Their
JSON files are historical evidence and must not be read as a live regression
signal.

### 7.4 Repository self-check and CI

`python verify.py` (no third-party imports) checks: every one of the 268
`PROVENANCE.json` entries exists and re-hashes to the recorded SHA-256 (CRLF and
CR are normalised for known text suffixes); every Python file compiles; every
relative link in `README.md` resolves. Exit 0 on success.

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs two jobs:
`verify` (`python verify.py`) and `rust` (`cargo metadata --no-deps --offline`,
then `cargo test --offline -- --skip mir::tests::test_bennett_end_to_end_on_real_programs`).

## 8. Invariants to preserve when changing anything

- A stage must return diagnostics, not abort, and must never drop an input
  instruction silently.
- `label` ≠ `target` in MIR. Merging them breaks back edges.
- Label markers are folded, never appended: MIR length is a live-range input.
- Registers are 4 bits wide; 16 of them; allocation must stay lowest-free-slot
  with loop-aware ranges, or previously-working loop programs start reading
  stale values.
- Word counts (`inst_words`) feed branch offsets, the header, and the symbol
  table. Changing a family's width changes every branch target.
- The container's checksum covers everything before the last 4 bytes, and the
  version word must keep declaring `>= 0x0300`.
- Emission defaults must stay byte-identical: `--isa rev-ext` off, corrected
  QFFT table on, `CloseModel::Never`.
- A new builtin is not "supported" until it has: an arity entry, a HIR name
  mapping, a MIR lowering, an LIR opcode (or a recorded gap), a simulator
  decode/execute arm, and a test that exercises the bytes.

See [`LAYOUT.md`](LAYOUT.md) for the concrete edit points.
