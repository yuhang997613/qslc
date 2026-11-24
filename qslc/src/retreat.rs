// ===============================================================================================
//  retreat.rs -- THE RETREAT NETWORK (paper (4), criterion A-4 / S1)
// ===============================================================================================
//
// WHAT A RETREAT NETWORK IS
// -------------------------
// Bennett uncomputation can be paid for in two different currencies:
//
//   * RE-EXECUTION -- run the forward code again (from a retained checkpoint) so the intermediate
//     values the inverses need exist once more, then undo.  Cheap in state, expensive in time, and
//     it is what Bennett's original construction does.  In an emitted program it shows up as
//     instructions in the uncompute leg whose (opcode, operands) duplicate a forward instruction
//     the program already ran.
//
//   * A RETREAT NETWORK -- a scheduled backward traversal that undoes what was done WITHOUT
//     re-running any forward instruction: the region's inverses, in the reverse of the order the
//     forward operations ran, bracketed by the 512-bit region snapshot that makes the traversal
//     exact even where a forward operation has no inverse function (`wconv` is quadratic; `watt` at
//     an even scale is lossy; `wpool` at stride > 1 discards lanes).
//
// A-4 / S1 is exactly the claim that the design pays in the second currency:
//
//     "no re-execution on the corpus -- re-executed instructions == 0"
//
// This module is the retreat network itself, and the audit that decides the criterion.
//
// WHY THE AUDIT IS NOT A FORMALITY
// --------------------------------
// `ACCEPTANCE.md` records A-4 as `NOT-ARMED` for a reason that still applies to any audit which can
// only ever return zero: *"there is no uncompute leg to count: a number here would describe the
// shipped pass, not the design.  Measuring 0 would be vacuous rather than reassuring."*
//
// So the audit here is built to be able to FAIL, and four things make that checkable:
//
//   1. `Strategy::ForwardReplay` is the re-executing arm, implemented in this module.  Both
//      strategies are scheduled by the same code from the same region, so the audit is measured
//      against a leg that really does re-execute and really does report a nonzero count
//      (`test_the_audit_fires_on_a_forward_replay_leg`), and the corpus-level instrument builds the
//      same control out of each program's own emitted words.
//   2. `Audit::leg_forward_opcodes` is a SECOND, STRICTLY STRONGER test than the registered rule:
//      not "does a leg instruction duplicate a forward instruction" (which a register allocator
//      could evade by re-targeting registers) but "does the leg contain an instruction whose
//      opcode is a FORWARD opcode at all".  A pass must pass both.
//   3. `inline_re_executions` asks the question of the MIR, where an emitted instruction's ROLE is
//      decidable, and so catches the one inline inverse whose encoding is its own forward opcode
//      (the `qq` self-copy) -- a shape the disassembly cannot see.  The first version of this audit
//      claimed to cover the inline case by comparing disassembled tuples, which was provably
//      incapable of firing: the mnemonic is part of the tuple, so an instruction with an inverse
//      opcode can never equal a forward instruction's tuple.  A check that cannot fail is not a
//      check, and its own test proved it before it was removed.
//   4. `passes_a4` also fails on an UNCLASSIFIED leg instruction, so a leg the audit does not
//      understand is not silently treated as a clean one.
//
// WHAT IS MEASURED, AND BY WHOM
// -----------------------------
// `papers/Bennett_Native_ISA/scripts/a4_reexecution.py` is the corpus-level instrument: it emits
// every corpus program with `qslc bennett --r2`, disassembles the WHOLE program with
// `qslc sim --dump`, and applies this same audit to the disassembly.  `build_and_audit` below is the
// same pipeline in-process, so the mechanism has a unit-testable entry point of its own instead of
// existing only inside a script.  The two are required to agree; the tests below state the same
// invariants the script scores.
//
// DEFAULT OFF -- and after V-4 there is no compiler-side producer at all
// --------------------------------------------------------------------
// Nothing here is reachable from the shipped path until a caller asks for it: the module adds no
// opcode and changes no table.  **V-4 removed the last producer**: the pass no longer builds a
// `Region` (the region close in `mir.rs` is deleted), and the per-site leg emitters that reproduced
// the R2 arm's leg are deleted with it -- they were a SECOND producer of per-site inverse words.
// What survives is the planner (`Region::plan`), its witnesses, and the A-4 audit: the
// specification the machine's own retreat driver (`DESIGN.md` §3.2/§3.3) has to satisfy.

use crate::lir::LIRBuilder;
use crate::mir::{BennettPass, MIRInst, MIROp};

// -----------------------------------------------------------------------------------------------
// names
// -----------------------------------------------------------------------------------------------

/// `OP_PSI_SAVE 0x1E` -- the 512-bit snapshot taken at a region close.
pub const SNAPSHOT_SAVE: &str = "psi_save";
/// `OP_PSI_RESTORE 0x1F` -- the snapshot written back.
pub const SNAPSHOT_RESTORE: &str = "psi_restore";
/// The **zero-cost** snapshot marker: one instruction word, no 512-bit state.
///
/// Used when the region's undo is carried entirely by register-local inverses, so no site ever
/// reads a saved field.  The pass emits this instead of `psi_save` for exactly that case, which is
/// how "pays a cost and buys nothing" (acceptance criterion A-6's falsifier) is impossible by
/// construction rather than by a guard.
pub const SNAPSHOT_SAVE_MARKER: &str = "psi_save_marker";

/// The ISA's inverse operators, by the mnemonic the disassembler prints.
///
/// An instruction whose mnemonic is in this list is an INVERSE: it undoes a forward operation and
/// is therefore not re-execution, even where it takes the operands the forward operation took.
/// `psi_restore` is in the list because it is the exact inverse of every non-injective forward
/// operation this design admits (`DESIGN_V2.md` 1, column 2).
pub const INVERSE_OPERATORS: [&str; 5] = ["qifft", "sub", "wscale_inv", "unpool", "psi_restore"];

/// True for the mnemonics of `INVERSE_OPERATORS`.
pub fn is_inverse_operator(mnemonic: &str) -> bool {
    INVERSE_OPERATORS.contains(&mnemonic)
}

/// True for an instruction in an UNCOMPUTE position: the snapshot pair, or an inverse operator.
///
/// This is the complement of "forward code", and the distinction is load-bearing for A-4.  The
/// criterion counts a leg instruction that duplicates **a forward instruction the program already
/// ran**; an undo step that repeats an earlier undo step is redundant uncompute, not re-execution,
/// and counting it as re-execution would fail a program for something A-4 does not measure.
/// Measured, not hypothesised: on `papers/PAPERS_2027/workloads/test_builtins.qs` the R2 arm emits
/// `psi_restore` inline at index 52 (the inverse of a `wnorm`) and again at the region close, and
/// the first version of this audit reported the second as a re-execution of the first.
pub fn is_uncompute_step(mnemonic: &str) -> bool {
    mnemonic == SNAPSHOT_SAVE || mnemonic == SNAPSHOT_RESTORE || is_inverse_operator(mnemonic)
}

// -----------------------------------------------------------------------------------------------
// the emitted instruction: the atom the audit reasons about
// -----------------------------------------------------------------------------------------------

/// One instruction of an EMITTED program, in exactly the form `qslc sim --dump` prints it.
///
/// The audit's unit is `(mnemonic, dest, src1, src2, imm)` -- "opcode + operands" -- and this type
/// exists so that the Rust audit and the Python instrument cannot disagree about what that is:
/// `render` produces the disassembler's line, `parse` consumes it, and the two round-trip.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EmittedInst {
    pub mnemonic: String,
    pub dest: u8,
    pub src1: u8,
    pub src2: u8,
    pub imm: u32,
}

impl EmittedInst {
    pub fn new(mnemonic: &str, dest: u8, src1: u8, src2: u8, imm: u32) -> Self {
        EmittedInst { mnemonic: mnemonic.to_string(), dest, src1, src2, imm }
    }

    /// The identity A-4 counts on: opcode plus every operand.
    pub fn key(&self) -> (String, u8, u8, u8, u32) {
        (self.mnemonic.clone(), self.dest, self.src1, self.src2, self.imm)
    }

    /// The disassembler's line, byte for byte (`sim.rs::QISOp::disasm`).
    pub fn render(&self) -> String {
        match self.mnemonic.as_str() {
            "barrier" | "nop" | "hlt" => self.mnemonic.clone(),
            _ => {
                if self.imm != 0 {
                    format!("{} r{}, r{}, r{}, #{}", self.mnemonic, self.dest, self.src1,
                            self.src2, self.imm)
                } else {
                    format!("{} r{}, r{}, r{}", self.mnemonic, self.dest, self.src1, self.src2)
                }
            }
        }
    }

    /// Inverse of `render`.  Returns `None` for anything the disassembler could not have printed,
    /// so a malformed dump is an error rather than a silently empty instruction.
    pub fn parse(line: &str) -> Option<EmittedInst> {
        let s = line.trim();
        if s.is_empty() {
            return None;
        }
        let mut parts = s.splitn(2, ' ');
        let mnemonic = parts.next()?.to_string();
        if mnemonic.is_empty() {
            return None;
        }
        let rest = parts.next().unwrap_or("").trim();
        if rest.is_empty() {
            return Some(EmittedInst::new(&mnemonic, 0, 0, 0, 0));
        }
        let mut regs = [0u8; 3];
        let mut imm = 0u32;
        for (i, tok) in rest.split(',').map(|t| t.trim()).enumerate() {
            if i < 3 {
                let t = tok.strip_prefix('r')?;
                regs[i] = t.parse::<u8>().ok()?;
            } else if let Some(h) = tok.strip_prefix('#') {
                imm = h.trim().parse::<u32>().ok()?;
            } else {
                return None;
            }
        }
        Some(EmittedInst::new(&mnemonic, regs[0], regs[1], regs[2], imm))
    }
}

// -----------------------------------------------------------------------------------------------
// the audit
// -----------------------------------------------------------------------------------------------

/// One instruction in an uncompute position that repeats an instruction the program already ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReExecution {
    /// index in the whole emitted program
    pub at: usize,
    /// index of the earlier instruction it duplicates
    pub duplicates_at: usize,
    pub rendered: String,
}

/// Everything the A-4 audit observed, including what it did not recognise.
#[derive(Clone, Debug, Default)]
pub struct Audit {
    /// false when the program took no snapshot, i.e. it has no region-close uncompute leg
    pub leg_present: bool,
    /// instructions before the leg (the forward computation)
    pub forward_len: usize,
    /// instructions in the leg, from `psi_save` onward
    pub leg_len: usize,
    pub leg_start: Option<usize>,
    pub snapshot_saves: usize,
    pub snapshot_restores: usize,
    /// leg instructions that are inverse operators (undo, not re-execution)
    pub inverse_operators: usize,
    /// THE REGISTERED A-4 COUNT: leg instructions whose (opcode, operands) duplicate a FORWARD one
    pub re_executed: Vec<ReExecution>,
    /// STRICTLY STRONGER than the registered rule: leg instructions whose opcode is a forward
    /// opcode at all (not an inverse operator, not the snapshot pair)
    pub leg_forward_opcodes: Vec<usize>,
    /// REPORTED, NOT SCORED: an instruction with an INVERSE opcode that repeats an earlier
    /// instruction.  A-4 counts the FORWARD code being run again, so this does not fail the
    /// criterion -- but a reader must look at it, for two reasons:
    ///
    ///   * it is how redundant undo shows up (measured: on the build `exe D9B4F58A / pass
    ///     3A8A2871`, `test_builtins.qs` carried an inline `psi_restore` and the region close's
    ///     pairing restore, which are the same instruction twice);
    ///   * a program-authored forward instruction whose mnemonic happens to be an inverse operator
    ///     (a program that calls `qifft` itself, say) would land here rather than in
    ///     `re_executed`.
    ///
    /// Note what an audit over the DISASSEMBLY cannot do, and why the inline case is audited at the
    /// MIR level instead (`inline_re_executions`): the tuple compared is (opcode, operands), so an
    /// instruction with an inverse opcode can never be found "duplicating a forward instruction" by
    /// an opcode-plus-mnemonic comparison.  The one inverse row whose ENCODING is a forward opcode
    /// was the `qq` self-copy (the pre-V-4 encodability table admitted `qq` as its own inverse
    /// exactly at `rd == rs1`), and only the MIR knows that an emitted `qq` was an inverse rather
    /// than forward code.  **V-4 closes that row** -- the lowering now allocates no reverse operator
    /// an encoding other than the QFFT/QIFFT pair -- so the hole this field reports is empty on the
    /// emitted path and the field stays as the record of the shape and of the audit that closed it.
    pub repeated_uncompute_steps: Vec<ReExecution>,
    /// REPORTED, NOT SCORED: indices of `psi_restore` instructions that come BEFORE the first
    /// `psi_save`.  `exec_psi_restore` does not check `snapshot_valid`, so such an instruction
    /// writes an uninitialised slot into the field.  Measured on the build `exe D9B4F58A / pass
    /// 3A8A2871`: `test_builtins.qs`, whose emitted R2 program had `psi_restore` at index 52 and
    /// its only `psi_save` at 137.
    pub restores_before_the_first_save: Vec<usize>,
    /// THE INLINE AUDIT, at the level where it is decidable: a `MIR` uncompute instruction whose
    /// LOWERED tuple duplicates a forward instruction the program already ran.  This is the check
    /// the disassembly cannot make (see `repeated_uncompute_steps`), and it is the one that catches
    /// an inline `qq` self-copy re-running its own forward instruction.
    pub inline_re_executed: Vec<ReExecution>,
    /// leg instructions that are neither the snapshot pair, nor an inverse operator, nor a
    /// duplicate of a forward instruction.  Reported, never silently accepted.
    pub unclassified: Vec<(usize, String)>,
    pub mnemonic_histogram: Vec<(String, usize)>,
    /// lowering gaps encountered on the way (an inverse the lowering refused, say)
    pub encoding_gaps: Vec<String>,
}

impl Audit {
    pub fn re_executed_count(&self) -> usize {
        self.re_executed.len()
    }

    /// The A-4 verdict for one program, in one line.
    pub fn verdict_line(&self) -> String {
        if !self.leg_present {
            return format!(
                "NO-LEG: no {} in the emitted program, so there is no region-close uncompute leg \
                 to count ({} forward instructions; {} uncompute instruction(s) outside a leg, \
                 {} of them inline re-execution)",
                SNAPSHOT_SAVE, self.forward_len, self.inverse_operators,
                self.inline_re_executed.len());
        }
        format!(
            "leg={} (save {} / restore {} / inverse {} / unclassified {}) | re_executed={} | \
             inline_re_executed={} | forward_opcodes_in_leg={} | repeated_undo={} | \
             restores_before_the_first_save={}",
            self.leg_len, self.snapshot_saves, self.snapshot_restores, self.inverse_operators,
            self.unclassified.len(), self.re_executed.len(), self.inline_re_executed.len(),
            self.leg_forward_opcodes.len(), self.repeated_uncompute_steps.len(),
            self.restores_before_the_first_save.len())
    }

    /// True when the program satisfies A-4 under BOTH the registered rule and the stronger ones.
    ///
    /// `repeated_uncompute_steps` and `restores_before_the_first_save` are deliberately NOT in the
    /// conjunction: they are not re-execution, and a criterion that failed for something it does not
    /// measure would be mis-scored.  `inline_re_executed` IS in it -- it is re-execution, at the
    /// level where the question is decidable.
    pub fn passes_a4(&self) -> bool {
        self.re_executed.is_empty() && self.leg_forward_opcodes.is_empty()
            && self.unclassified.is_empty() && self.inline_re_executed.is_empty()
    }
}

/// Split an emitted program into `(forward, leg)`.
///
/// The leg is the maximal suffix that begins at the FIRST `psi_save`: that instruction is the
/// region close, and everything after it is the retrograde traversal.  `None` means no snapshot was
/// taken, which is a measurement result (no region closed) and not a failure.
pub fn split_uncompute_leg(insts: &[EmittedInst]) -> Option<(&[EmittedInst], &[EmittedInst])> {
    let at = insts.iter().position(|i| i.mnemonic == SNAPSHOT_SAVE)?;
    Some((&insts[..at], &insts[at..]))
}

/// The A-4 audit over one emitted program.
pub fn audit_program(insts: &[EmittedInst]) -> Audit {
    let mut a = Audit::default();

    let mut hist: Vec<(String, usize)> = Vec::new();
    for i in insts {
        match hist.iter_mut().find(|(m, _)| *m == i.mnemonic) {
            Some((_, c)) => *c += 1,
            None => hist.push((i.mnemonic.clone(), 1)),
        }
    }
    hist.sort();
    a.mnemonic_histogram = hist;

    match split_uncompute_leg(insts) {
        Some((forward, leg)) => {
            a.leg_present = true;
            a.forward_len = forward.len();
            a.leg_len = leg.len();
            a.leg_start = Some(forward.len());
            // "a forward instruction the program already ran": forward CODE, i.e. the prefix minus
            // the undo steps the pass emitted inline.  An undo step is not forward code.
            let forward_keys: Vec<(String, u8, u8, u8, u32)> = forward.iter()
                .filter(|i| !is_uncompute_step(&i.mnemonic))
                .map(|i| i.key())
                .collect();

            for (j, inst) in leg.iter().enumerate() {
                let at = forward.len() + j;
                if inst.mnemonic == SNAPSHOT_SAVE {
                    a.snapshot_saves += 1;
                    continue;
                }
                if inst.mnemonic == SNAPSHOT_RESTORE {
                    a.snapshot_restores += 1;
                } else if is_inverse_operator(&inst.mnemonic) {
                    a.inverse_operators += 1;
                } else {
                    a.leg_forward_opcodes.push(at);
                    a.unclassified.push((at, inst.render()));
                }
                if let Some(k) = forward_keys.iter().position(|k| *k == inst.key()) {
                    a.re_executed.push(ReExecution {
                        at,
                        duplicates_at: k,
                        rendered: inst.render(),
                    });
                }
            }
        }
        None => {
            // No region closed, so there is no leg to count.  Any inverse the program carries was
            // emitted inline, and the wider net below still audits it.
            a.forward_len = insts.len();
        }
    }

    // The first `psi_save`, for the soundness observation below; `usize::MAX` when there is none.
    let first_save = insts.iter().position(|i| i.mnemonic == SNAPSHOT_SAVE).unwrap_or(usize::MAX);
    for (i, inst) in insts.iter().enumerate() {
        if inst.mnemonic == SNAPSHOT_RESTORE && i < first_save {
            a.restores_before_the_first_save.push(i);
        }
    }

    // The wider net, over the whole program: every instruction with an INVERSE opcode that repeats
    // an earlier instruction.  A repeat of a forward instruction cannot appear here (the opcode is
    // part of the tuple), so this list is REPORTED rather than scored -- the inline case is scored
    // by `inline_re_executions`, which lowers the MIR and can therefore see an inverse that carries
    // its forward operation's own encoding.
    let mut seen: Vec<((String, u8, u8, u8, u32), usize)> = Vec::new();
    for (i, inst) in insts.iter().enumerate() {
        if is_uncompute_step(&inst.mnemonic) {
            if !a.leg_present {
                if inst.mnemonic == SNAPSHOT_RESTORE {
                    a.snapshot_restores += 1;
                } else if inst.mnemonic != SNAPSHOT_SAVE {
                    a.inverse_operators += 1;
                }
            }
            if let Some((_, k)) = seen.iter().find(|(key, _)| *key == inst.key()) {
                a.repeated_uncompute_steps.push(ReExecution {
                    at: i,
                    duplicates_at: *k,
                    rendered: inst.render(),
                });
            }
        }
        seen.push((inst.key(), i));
    }
    a
}

/// The A-4 assertion for one emitted program: `Err` when anything was re-executed.
///
/// Pass `inline` the result of `inline_re_executions` for the same program when the MIR is at hand;
/// without it the disassembly-only checks are still made, and the inline hole described on
/// `Audit::repeated_uncompute_steps` stays open.
pub fn audit_no_re_execution(insts: &[EmittedInst], inline: &[ReExecution]) -> Result<Audit, String> {
    let mut a = audit_program(insts);
    a.inline_re_executed = inline.to_vec();
    if a.passes_a4() {
        return Ok(a);
    }
    let mut why = Vec::new();
    for r in &a.re_executed {
        why.push(format!("RE-EXECUTED at {} (duplicates forward {}): {}", r.at,
                         r.duplicates_at, r.rendered));
    }
    for r in &a.inline_re_executed {
        why.push(format!("RE-EXECUTED inline at MIR index {} (duplicates forward {}): {}",
                         r.at, r.duplicates_at, r.rendered));
    }
    for at in &a.leg_forward_opcodes {
        why.push(format!("FORWARD OPCODE in the leg at {}", at));
    }
    for (at, s) in &a.unclassified {
        why.push(format!("UNCLASSIFIED leg instruction at {}: {}", at, s));
    }
    Err(why.join("; "))
}

/// Is this MIR instruction an UNCOMPUTE step -- a Bennett reverse operator, or one of the two
/// snapshot markers?
pub fn is_uncompute_mir(inst: &MIRInst) -> bool {
    BennettPass::is_reverse_op(&inst.op)
        || ((inst.op == MIROp::MWop) && (inst.func == SNAPSHOT_SAVE || inst.func == SNAPSHOT_RESTORE))
}

/// ★ THE INLINE AUDIT, at the level where it is DECIDABLE.
///
/// An inline inverse is emitted immediately after the forward operation it undoes, and for every
/// row of the inverse table except one its *encoding* differs from the forward operation's -- so a
/// disassembly cannot tell whether an emitted `qifft` was an inverse or a program-authored forward
/// call.  The exception was the `qq` self-copy, whose inverse IS `OP_QQ` with the same operands:
/// the pre-V-4 encodability table admitted that row only at `rd == rs1`, where the forward is a
/// self-copy and its inverse is the same instruction.  Re-running it is re-execution, and neither
/// the leg rule (it is not in the leg) nor the opcode rule (the opcode is a forward opcode, so it is
/// not "an inverse operator") could see it from the stream.  **After V-4 the lowering admits no such
/// row** -- the only reverse operator it encodes is `MQftReverse`, as `qifft` -- so this question is
/// asked of a surface that can no longer produce the shape; it is kept because it is the audit's own
/// witness and because the shape must not come back unnoticed.
///
/// So the question is asked where the answer exists: each MIR uncompute instruction is LOWERED, and
/// its emitted tuple is compared with the tuples of the forward instructions that precede it.  The
/// return value is one `ReExecution` per inline re-execution, with the MIR index it happened at.
pub fn inline_re_executions(mir: &[MIRInst], isa_rev_ext: bool, r2: bool) -> Vec<ReExecution> {
    let mut forward: Vec<(String, u8, u8, u8, u32)> = Vec::new();
    let mut out = Vec::new();
    for (i, inst) in mir.iter().enumerate() {
        if is_uncompute_mir(inst) {
            let (lowered, _gaps) = lower_emitted(std::slice::from_ref(inst), isa_rev_ext, r2);
            for e in &lowered {
                if let Some(k) = forward.iter().position(|k| *k == e.key()) {
                    out.push(ReExecution {
                        at: i,
                        duplicates_at: k,
                        rendered: format!("{} (MIR {:?} {})", e.render(), inst.op, inst.func),
                    });
                }
            }
        } else {
            let (lowered, _gaps) = lower_emitted(std::slice::from_ref(inst), isa_rev_ext, r2);
            for e in &lowered {
                forward.push(e.key());
            }
        }
    }
    out
}

// -----------------------------------------------------------------------------------------------
// MIR -> the emitted instruction stream (the same lowering the toolchain uses)
// -----------------------------------------------------------------------------------------------

fn qisop_is_wide(op: crate::sim::QISOp) -> bool {
    use crate::sim::QISOp::*;
    matches!(op, LONG_MSP | LONG_QFT | LONG_QWT | LONG_TTC | LONG_RABI | LONG_WATT | LONG_ADD2
                 | LONG_LI)
}

/// Lower MIR to the instruction stream `qslc sim --dump` would print for the emitted binary.
///
/// This is the toolchain's own lowering (`LIRBuilder::lower`) plus the toolchain's own mnemonics
/// (`QISOp::disasm`), so an audit taken here and an audit taken from the disassembly of the emitted
/// `.qis2` are audits of the same thing.
pub fn lower_emitted(mir: &[MIRInst], isa_rev_ext: bool, r2: bool)
    -> (Vec<EmittedInst>, Vec<String>)
{
    let mut b = LIRBuilder::new();
    b.isa_rev_ext = isa_rev_ext;
    let _ = r2;   // inert after V-4: the snapshot arm's emitter is gone
    let lir = b.lower(mir);
    let mut out = Vec::new();
    for l in &lir {
        let op = crate::sim::QISOp::from_lir(l.op);
        // the loader zeroes rs2 for the wide forms (`sim.rs::load_qis_binary_ext`)
        let src2 = if qisop_is_wide(op) { 0 } else { l.src2 };
        let rendered = op.disasm(l.dest, l.src1, src2, l.imm);
        match EmittedInst::parse(&rendered) {
            Some(e) => out.push(e),
            None => out.push(EmittedInst::new(&rendered, l.dest, l.src1, src2, l.imm)),
        }
    }
    let gaps = b.encoding_gaps.iter().map(|(n, i)| format!("{}@{}", n, i)).collect();
    (out, gaps)
}

// -----------------------------------------------------------------------------------------------
// the network
// -----------------------------------------------------------------------------------------------

/// How a closed region is unwound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// THE DESIGN'S ANSWER.  Snapshot the field, then the region's inverses in the reverse of the
    /// order the forward operations ran, then the snapshot written back.  No forward instruction is
    /// re-run: the placement and the order are the whole mechanism.
    Retreat,
    /// BENNETT'S BASELINE, kept here so the audit can be shown to fail on a leg that really does
    /// re-execute.  The region's forward instructions are RE-RUN, and only then undone.
    ForwardReplay,
}

impl Default for Strategy {
    fn default() -> Self {
        Strategy::Retreat
    }
}

/// One undoable site of a closed region: the forward instruction and the inverse that undoes it.
#[derive(Clone, Debug)]
pub struct RegionOp {
    pub forward: MIRInst,
    /// `None` when the site has no encodable inverse; the region snapshot answers it instead.
    pub inverse: Option<MIRInst>,
}

impl RegionOp {
    pub fn new(forward: MIRInst, inverse: Option<MIRInst>) -> Self {
        RegionOp { forward, inverse }
    }
}

/// A closed region: the sites the retreat must undo, in FORWARD order.
#[derive(Clone, Debug, Default)]
pub struct Region {
    pub ops: Vec<RegionOp>,
    /// the region holds a field writer the inverse table cannot invert (a register-confined one
    /// such as `qfft`), so one `psi_restore` at the innermost point covers it
    pub needs_full_restore: bool,
    /// an inline snapshot-derived inverse was emitted: it reads the snapshot, so a save must exist
    pub inline_restore: bool,
    /// ── THE PASS'S OWN RECORDED OBLIGATION, when it has one ──
    ///
    /// `None` means "the planner derives it", which is right for a region reconstructed from an
    /// emitted leg.  `Some(true)` means **the pass saw a field write the region owes an undo for**,
    /// and `Some(false)` means it did not.
    ///
    /// This field exists because deriving and recording **disagree**, and the disagreement was a
    /// real 5-row regression when it was left implicit.  The pass records the obligation as "a
    /// **field-changing** site was collected" (`r2_saw_obligation`, set only when the site is not
    /// resource-dead-after).  The planner cannot reconstruct that from the site list alone, because
    /// a site's *inverse* lowering does not say whether the *forward* operation changed the field:
    /// a **dead-register** `qft` site lowers to `OP_PSI_RESTORE` yet changes nothing, so deriving
    /// "owed" from the lowering takes a snapshot and writes it straight back -- the `PURE_COST`
    /// shape A-6 exists to forbid, and measured as **+3 words** per such region.
    pub obligation: Option<bool>,
}

fn snapshot_marker(func: &str) -> MIRInst {
    let mut m = MIRInst::new(MIROp::MWop);
    m.func = func.to_string();
    // no destination: the snapshot slot is machine-owned (`DESIGN_V2.md` 3)
    m.dest = String::new();
    m.line = 0;
    m
}

/// Which reverse operators this machine answers by restoring the **whole field**
/// (`OP_PSI_RESTORE`) rather than by a register-local inverse.
///
/// This is the MACHINE's classification, not a compiler selection: `DESIGN.md` §2.2's arms that
/// carry no inverse *function* (WCONV's quadratic map) or whose state the forward did not record
/// are the ones the field image answers.  It reproduces, row for row, what the deleted
/// `inverse_lir_r2` returned `Some(LIROp::PSI_RESTORE)` for -- `("watt", MWattReverse)` only at an
/// EVEN immediate, everything else unconditionally -- so every witness in this module keeps the
/// leg it was written against.
///
/// **After V-4 no compiler path constructs a `Region`** (the region close that did is deleted), so
/// this predicate is reachable only from these tests and from `RetreatNetwork::schedule`; it is what
/// keeps the retreat module's own witnesses meaningful rather than vacuous.
fn inverse_restores_the_field(func: &str, op: MIROp, imm: i32) -> bool {
    matches!((func, op),
        ("wconv", MIROp::MWconvReverse)
        | ("wpool", MIROp::MWpoolReverse)
        | ("wnorm", MIROp::MWnormReverse)
        | ("wvnorm", MIROp::MWnormReverse)
        | ("wvadd", MIROp::MWvaddReverse)
        | ("qft", MIROp::MQftReverse)
        | ("qq", MIROp::MQqReverse))
        || (func == "watt" && op == MIROp::MWattReverse && imm % 2 == 0)
}

impl Region {
    /// The region's retreat leg, or `None` when there is nothing to undo.
    ///
    /// `None` is the A-6 invariant at the level of the network: a snapshot is never taken without
    /// something to undo, because that is cost paid for nothing.
    pub fn plan(&self, strategy: Strategy, isa_rev_ext: bool) -> Option<Vec<MIRInst>> {
        if self.ops.is_empty() && !self.needs_full_restore && !self.inline_restore {
            return None;
        }
        // ── THE UNIFIED-PREDICATE LEG SHAPE ──
        //
        // The pass's leg is uniform, and this planner reproduces it word for word:
        //
        //     [psi_save | psi_save_marker]      exactly one word, at the region's chosen position
        //     inverse(s), in REVERSE order      only those whose lowering is NOT `OP_PSI_RESTORE`
        //     [psi_restore]                     one word, LAST, iff a snapshot is owed
        //
        // Three rules, each measured against the pass rather than assumed:
        //
        //   1. a snapshot-derived inverse is **not** emitted per site.  `OP_PSI_RESTORE` writes the
        //      whole field back, so one of them covers every such site at once -- emitting one per
        //      site was the older shape and is what made the leg longer than the pass's;
        //   2. the single restore comes **last**, because a field write after it would survive it;
        //   3. the snapshot is owed iff some site's inverse is snapshot-derived, or a writer needs a
        //      wholesale restore -- i.e. `needs_full_restore` or `inline_restore`, which the pass
        //      sets for exactly the sites it routes through the replay for that reason.
        // The pass's record wins where it exists; otherwise derive from the region's own recorded
        // facts.  **V-4: the third disjunct is gone** -- it asked the deleted encodability table
        // whether a site's inverse lowers to `OP_PSI_RESTORE`.  After V-4 nothing in the compiler
        // constructs a `Region`, so the only question left is the one the region itself answers.
        let _ = isa_rev_ext;   // inert after V-4: the planner reads the region's recorded facts
        let owed = self.obligation.unwrap_or(self.needs_full_restore || self.inline_restore);
        let mut out = vec![snapshot_marker(if owed { SNAPSHOT_SAVE } else { SNAPSHOT_SAVE_MARKER })];
        if strategy == Strategy::ForwardReplay {
            // Bennett's baseline: the forward instructions are re-run.  This is the shape A-4
            // exists to exclude, and it is emitted on purpose so the audit can be shown to catch it.
            for op in &self.ops {
                out.push(op.forward.clone());
            }
        }
        // ── DE-DUPLICATED, and losing this line was a REAL regression with no witness ──
        //
        // The pass de-duplicates its undo leg on
        // `(reverse op, forward function, immediate, destination)`, because undoing one site twice
        // is not a second undo -- it **RE-APPLIES the first**.  Measured in the pass: without it the
        // leg replayed the same inverse more than once and A-4's instrument counted **11**
        // `repeated_uncompute_steps`.
        //
        // This planner once lacked the rule, so on any region holding two same-key sites it produced
        // a **longer** leg than the arm -- while the test that re-planned the arm's leg (deleted with
        // the leg emitters in V-4) still passed, and while the 108-row byte baseline stayed
        // **identical**, because no corpus region contains two same-key sites.  The rule was then
        // restored, and **silently lost again**
        // by a snapshot restore that replayed the later patches but not this one.  **A fix with no
        // witness that can fail is not a fix**; `test_the_plan_deduplicates_its_undo_leg` is that
        // witness, and it was sabotage-tested.
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        for op in self.ops.iter().rev() {
            if let Some(inv) = &op.inverse {
                if !seen.insert(format!("{:?}|{}|{}|{}", inv.op, inv.func, inv.imm, inv.dest)) {
                    continue;
                }
                // rule 1: the single trailing restore covers every snapshot-derived inverse
                let snapshot_derived = inverse_restores_the_field(&inv.func, inv.op, inv.imm);
                if !snapshot_derived {
                    out.push(inv.clone());
                }
            }
        }
        if owed {
            out.push(snapshot_marker(SNAPSHOT_RESTORE));
        }
        Some(out)
    }
}

/// A scheduled network: the program's closed regions.
#[derive(Clone, Debug)]
pub struct RetreatNetwork {
    pub strategy: Strategy,
    /// regions in PROGRAM order; the network closes them last-first
    pub regions: Vec<Region>,
    pub isa_rev_ext: bool,
}

/// A network's plan: the legs in the order they are emitted, each tagged with its region.
#[derive(Clone, Debug, Default)]
pub struct RetreatPlan {
    pub strategy: Strategy,
    pub legs: Vec<(usize, Vec<MIRInst>)>,
}

impl RetreatPlan {
    /// The whole retrograde traversal, in emission order.
    pub fn to_mir(&self) -> Vec<MIRInst> {
        self.legs.iter().flat_map(|(_, l)| l.iter().cloned()).collect()
    }

    /// Region indices in the order the network closes them.
    pub fn region_order(&self) -> Vec<usize> {
        self.legs.iter().map(|(i, _)| *i).collect()
    }
}

impl RetreatNetwork {
    pub fn new(strategy: Strategy, isa_rev_ext: bool) -> Self {
        RetreatNetwork { strategy, regions: Vec::new(), isa_rev_ext }
    }

    pub fn push(&mut self, r: Region) {
        self.regions.push(r);
    }

    /// Schedule the network.  Regions close LAST FIRST: a region that ran later must be unwound
    /// before the region it was built on, or the earlier region's inverses run against a field the
    /// later region already changed.
    pub fn schedule(&self) -> RetreatPlan {
        let mut plan = RetreatPlan { strategy: self.strategy, legs: Vec::new() };
        for (i, r) in self.regions.iter().enumerate().rev() {
            if let Some(leg) = r.plan(self.strategy, self.isa_rev_ext) {
                plan.legs.push((i, leg));
            }
        }
        plan
    }
}

// -----------------------------------------------------------------------------------------------
// the in-process A-4 pipeline
// -----------------------------------------------------------------------------------------------

/// One program, driven end to end through the real pass and the real lowering.
#[derive(Clone, Debug)]
pub struct PipelineReport {
    pub mir_instructions: usize,
    pub post_injection_mir: usize,
    pub injected: usize,
    pub eligible: usize,
    pub emitted_instructions: usize,
    pub encoding_gaps: Vec<String>,
    pub audit: Audit,
}

impl PipelineReport {
    pub fn re_executed(&self) -> usize {
        self.audit.re_executed_count()
    }
}

/// `source -> front-end MIR -> the R2 retreat arm -> the emitted instruction stream -> the audit`.
///
/// The operating point is the one A-4 is registered at: gate forced open, `rs` metric, `-O1`.
pub fn build_and_audit(source: &str, opt_level: u8, isa_rev_ext: bool)
    -> Result<PipelineReport, String>
{
    let mir = crate::mir::compile_mir_for_eval(source, opt_level)?;
    let (out, rep) = crate::mir::MIROptimizer::optimize_with_bennett_r2(
        &mir, 0.0, crate::mir::GateMetric::RPlusS, isa_rev_ext, false, true);
    let rep = rep.map_err(|e| format!("{:?}", e))?;
    let (insts, gaps) = lower_emitted(&out, isa_rev_ext, true);
    let mut audit = audit_program(&insts);
    audit.inline_re_executed = inline_re_executions(&out, isa_rev_ext, true);
    Ok(PipelineReport {
        mir_instructions: mir.len(),
        post_injection_mir: out.len(),
        injected: rep.injected_count,
        eligible: rep.eligible_count,
        emitted_instructions: insts.len(),
        encoding_gaps: gaps,
        audit,
    })
}

// ===============================================================================================
//  tests
// ===============================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Real corpus sources, verbatim, so the retreat network is tested on programs of the kind A-4
    /// is scored on rather than on shapes invented here.
    const CORPUS: &[(&str, &str)] = &[
        ("demo.qs", "fn main() {\n    let psi: wave;\n    let conv: wave;\n    let attn: wave;\n    \
                      let pool: wave;\n\n    psi = wconv(4);\n    conv = watt(psi, 8);\n    \
                      attn = wpool(conv, 2);\n    pool = mrt(attn);\n\n    barrier;\n    \
                      return pool;\n}\n"),
        ("test_hello_wave.qs", "let x: wave = wconv(4);\nlet y: wave = watt(8);\n\
                                let z: wave = wpool(2);\nbarrier;\nreturn z;\n"),
        ("test_pipe_chain.qs", "let data: wave = wconv(4);\n\
                                data |> watt(8) |> wpool(2) |> wnorm();\nbarrier;\n"),
        ("spectral_reduce_two.clean.qs", "fn main() {\n    let x: wave = qload(5);\n    \
                                          let y: wave = qfft(x);\n    let e: int = qenergy(y);\n\n\n    \
                                          barrier;\n    return e;\n}\n"),
        // The program on which the inline-restore-before-its-save shape was MEASURED (see the
        // module docs and `test_a_restore_before_its_save_is_reported_and_is_not_re_execution`):
        // its `normalize(a)` lowers to `wnorm`, whose R2 inverse is `PSI_RESTORE`.  It is in the
        // list because a 136-instruction program with a long straight-line body is a useful shape
        // for the audit, not because the arm still emits that leg -- the pass is being edited
        // alongside this module, and no test here pins another file's in-flight behaviour.
        ("test_builtins.qs", "let a: float4 = float4(1.0, 0.0, 0.0, 0.0);\n\
                              let b: float4 = float4(0.0, 1.0, 0.0, 0.0);\n\
                              let d: scalar = dot(a, b);\n\
                              let c: float3 = cross(float3(1.0,0.0,0.0), float3(0.0,1.0,0.0));\n\
                              let n: float4 = normalize(a);\n\
                              let l: float4 = lerp(a, b, 0.5);\n\
                              let s: float4 = saturate(a);\n\
                              let cl: float4 = clamp(b, 0.0, 1.0);\n\
                              let m: float4 = mul(a, b);\nbarrier;\n"),
    ];

    fn mirop(op: MIROp, dest: &str, src1: &str, func: &str) -> MIRInst {
        let mut m = MIRInst::new(op);
        m.dest = dest.to_string();
        m.src1 = src1.to_string();
        m.func = func.to_string();
        m
    }

    fn ei(s: &str) -> EmittedInst {
        EmittedInst::parse(s).unwrap_or_else(|| panic!("cannot parse {:?}", s))
    }

    /// A three-site region: `wconv` (no inverse function), `watt` at an even scale (lossy) and
    /// `wpool` at stride 2 (discards lanes).  Every one of them is answered by the snapshot.
    ///
    /// **`obligation` is RECORDED, not derived, and that is V-4's change to this fixture.**  The
    /// derived form used to ask the encodability table whether a site's inverse lowers to
    /// `OP_PSI_RESTORE`; V-4 removes that disjunct, so the derived form now reads the region's own
    /// flags only.  A hand-built region has to carry what the pass records for it -- three
    /// field-changing sites, hence `Some(true)` -- exactly as `mir.rs`'s region close did.
    fn three_site_region() -> Region {
        Region {
            ops: vec![
                RegionOp::new(mirop(MIROp::MWop, "%r1", "psi", "wconv"),
                              Some(mirop(MIROp::MWconvReverse, "%r1", "psi", "wconv"))),
                RegionOp::new(mirop(MIROp::MWop, "%r3", "psi", "watt"),
                              Some(mirop(MIROp::MWattReverse, "%r3", "psi", "watt"))),
                RegionOp::new(mirop(MIROp::MWop, "%r5", "psi", "wpool"),
                              Some(mirop(MIROp::MWpoolReverse, "%r5", "psi", "wpool"))),
            ],
            needs_full_restore: false,
            inline_restore: false,
            obligation: Some(true),
        }
    }

    // ---------------------------------------------------------------------------------------
    // 1. the schedule itself
    // ---------------------------------------------------------------------------------------

    /// The retreat leg is the region's inverses in the REVERSE of the order the forward
    /// operations ran, and it is bracketed by the snapshot pair.
    ///
    /// **Updated for the unified-predicate leg shape.** A snapshot-derived inverse is no longer
    /// emitted per site: `OP_PSI_RESTORE` writes the whole field back, so ONE of them would cover
    /// every such site at once, and the pass emits exactly one -- last.  So this test now asserts
    /// the order of the inverses that survive as *per-site* instructions, which is what "reverse of
    /// the forward order" is actually about, and the closing write-back separately.  The earlier
    /// version asserted all three site names appear, which was true only while each site emitted its
    /// own inverse.
    #[test]
    fn test_the_retreat_leg_reverses_the_forward_order() {
        let leg = three_site_region().plan(Strategy::Retreat, false)
            .expect("a region with three sites has a leg");
        assert_eq!(leg[0].func, SNAPSHOT_SAVE, "the leg opens with the region snapshot");
        let undone: Vec<String> = leg[1..].iter()
            .filter(|i| BennettPass::is_reverse_op(&i.op))
            .map(|i| i.func.clone())
            .collect();
        // Every site in `three_site_region` is one whose inverse IS the snapshot write-back, so
        // there are no per-site inverses to order -- and the leg must say so rather than emit
        // three copies of the same restore.  The assertion is therefore "no per-site inverse is
        // emitted where the snapshot covers it", which is the property that matters.
        assert!(undone.is_empty(),
                "a snapshot-derived inverse must not be emitted per site, got {:?}", undone);
        // The leg closes by writing the snapshot back.  That write-back is either the explicit
        // `psi_restore` marker or the last reverse operator, whose own classification IS the field
        // write-back (`inverse_restores_the_field`: `wconv` has no inverse function, so the
        // snapshot answers it).
        let last = leg.last().unwrap();
        let closes_with_restore = last.func == SNAPSHOT_RESTORE
            || inverse_restores_the_field(&last.func, last.op, last.imm);
        assert!(closes_with_restore,
                "the leg must close by writing the snapshot back, got {:?} {:?}", last.op,
                last.func);
    }

    /// No forward instruction is re-run by the retreat strategy -- checked at the MIR level, where
    /// register allocation cannot hide it.
    #[test]
    fn test_the_retreat_strategy_does_not_re_emit_a_forward_instruction() {
        let region = three_site_region();
        let retreat = region.plan(Strategy::Retreat, false).unwrap();
        let replay = region.plan(Strategy::ForwardReplay, false).unwrap();
        for op in &region.ops {
            let f = &op.forward;
            let in_retreat = retreat.iter().any(|m| m.op == f.op && m.func == f.func
                                                     && m.dest == f.dest && m.imm == f.imm);
            assert!(!in_retreat, "the retreat leg re-emitted forward operation {:?}", f);
            let in_replay = replay.iter().any(|m| m.op == f.op && m.func == f.func
                                                    && m.dest == f.dest && m.imm == f.imm);
            assert!(in_replay, "the replay arm must actually re-run {:?}", f);
        }
    }

    /// A region with nothing to undo produces NO leg -- not even the snapshot.
    #[test]
    fn test_a_region_with_nothing_to_undo_emits_no_snapshot() {
        let empty = Region::default();
        assert!(empty.plan(Strategy::Retreat, false).is_none());
        assert!(empty.plan(Strategy::ForwardReplay, false).is_none());
    }

    /// Regions close LAST FIRST: unwinding an earlier region before the later one would run its
    /// inverses against a field the later region already changed.
    #[test]
    fn test_the_network_closes_regions_in_reverse_program_order() {
        let mk = |name: &str| Region {
            ops: vec![RegionOp::new(mirop(MIROp::MWop, "%r1", "psi", name),
                                    Some(mirop(MIROp::MWconvReverse, "%r1", "psi", name)))],
            needs_full_restore: false,
            inline_restore: false,
            // derived: a region reconstructed by hand has no pass record to carry
            obligation: None,
        };
        let mut net = RetreatNetwork::new(Strategy::Retreat, false);
        net.push(mk("a"));
        net.push(mk("b"));
        net.push(mk("c"));
        let plan = net.schedule();
        assert_eq!(plan.region_order(), vec![2, 1, 0]);
        // Two words per leg, not three.  A leg is now `[snapshot marker]` + `[psi_restore]` when
        // every site's inverse is the snapshot write-back: the per-site restore copies are gone
        // because ONE `OP_PSI_RESTORE` writes the whole field back and covers them all.  The old
        // count of three was the pre-unified-predicate shape, where each site emitted its own
        // inverse.  The per-leg word count is exactly what changed, so it is asserted rather than
        // loosened: 3 legs x 2 = 6.
        assert_eq!(plan.to_mir().len(), 6,
                   "three legs of two instructions each (snapshot marker + the single restore)");
    }

    // ---------------------------------------------------------------------------------------
    // 2. the audit, and the proof that it can fail
    // ---------------------------------------------------------------------------------------

    /// ★ THE POSITIVE CONTROL.  On a program whose uncompute leg is a FORWARD REPLAY the audit must
    /// report a nonzero count.  Without this, "re_executed == 0" would be a property of the counter
    /// rather than of the program.
    #[test]
    fn test_the_audit_fires_on_a_forward_replay_leg() {
        let forward = vec![
            ei("nop"), ei("wconv r0, r0, r0, #4"), ei("nop"), ei("watt r0, r1, r0, #8"),
            ei("nop"), ei("wpool r0, r1, r0, #2"), ei("mrt r0, r1, r0, #2"), ei("barrier"),
            ei("pass r0, r0, r0"),
        ];
        let replay_leg = vec![
            ei("psi_save r0, r0, r0"),
            ei("wconv r0, r0, r0, #4"),     // <- the forward code, re-run
            ei("watt r0, r1, r0, #8"),      // <- the forward code, re-run
            ei("psi_restore r0, r0, r0, #4"),
        ];
        let prog: Vec<EmittedInst> = forward.iter().chain(replay_leg.iter()).cloned().collect();
        let a = audit_program(&prog);
        assert_eq!(a.re_executed_count(), 2,
                   "the audit must count both re-executed forward instructions, got {:?}",
                   a.re_executed);
        assert_eq!(a.leg_forward_opcodes.len(), 2);
        assert!(!a.passes_a4());
        let err = audit_no_re_execution(&prog, &[]).expect_err("a replay leg must fail A-4");
        assert!(err.contains("RE-EXECUTED"), "the failure must name the instruction: {}", err);

        // ...and the SAME forward program with a retreat leg instead must pass.
        let retreat_leg = vec![
            ei("psi_save r0, r0, r0"),
            ei("psi_restore r0, r0, r0, #8"),
            ei("psi_restore r0, r0, r0, #4"),
        ];
        let prog2: Vec<EmittedInst> = forward.iter().chain(retreat_leg.iter()).cloned().collect();
        let a2 = audit_no_re_execution(&prog2, &[]).expect("the retreat leg must pass A-4");
        assert_eq!(a2.snapshot_saves, 1);
        assert_eq!(a2.snapshot_restores, 2);
        assert_eq!(a2.inverse_operators, 0);
    }

    /// The INLINE audit, after V-4: the shape it exists for **can no longer be lowered**, and that
    /// is now the assertion.
    ///
    /// The hole this audit was built for was the one `qq` self-copy row, whose inverse's ENCODING was
    /// the *forward* opcode -- invisible to both the leg rule and the opcode rule, hence a question
    /// asked of the MIR rather than of the disassembly.  V-4 deletes the compiler's inverse selection
    /// outright: the lowering encodes exactly one reverse operator (`MQftReverse` -> `QIFFT`, a
    /// *distinct* opcode) and refuses every other, so there is no longer an emitted word that could
    /// re-execute its own forward instruction.  The test is kept -- and kept **able to fail** --
    /// because the hole must not come back unnoticed: give `MQqReverse` an encoding again and this
    /// goes red.
    ///
    /// **Recorded while applying V-4:** the original form of this test (`found.len() == 1`) is the
    /// ONE test in this module that `V4_CHANGESET.md` §2.2's one-row decision breaks.  §2.3(5) lists
    /// it under "audit-level tests ... build `EmittedInst` streams directly", which it does not: it
    /// builds MIR and lowers it, so it depends on the deleted `("qq", MQqReverse)` row.  The
    /// expectation is updated here rather than the decision weakened there.
    #[test]
    fn test_the_inline_audit_finds_no_re_execution_after_v4() {
        let mir = vec![
            mirop(MIROp::MQop, "%r1", "%r1", "qq"),       // forward: a self-copy
            mirop(MIROp::MQqReverse, "%r1", "%r1", "qq"), // the word that used to be its inverse
            mirop(MIROp::MRet, "", "%r7", ""),
        ];
        // V-4: `MQqReverse` has no encoding in EITHER mode, so nothing is emitted for it and there is
        // nothing that could duplicate the forward `qq`.
        for isa_rev_ext in [false, true] {
            assert!(inline_re_executions(&mir, isa_rev_ext, false).is_empty(),
                    "V-4: the `qq` inverse row has no encoding (isa_rev_ext = {}), so the lowering \
                     cannot emit a word that re-executes the forward instruction", isa_rev_ext);
        }

        // ...and the surviving reverse row still lowers, to a DIFFERENT opcode, so the audit above is
        // not passing because the lowering emits nothing at all.
        let qft = vec![
            mirop(MIROp::MQop, "%r1", "%r0", "qfft"),
            mirop(MIROp::MQftReverse, "%r1", "%r0", "qfft"),
            mirop(MIROp::MRet, "", "%r7", ""),
        ];
        let (lowered, _) = lower_emitted(&qft[1..2], false, true);
        assert_eq!(lowered.len(), 1,
                   "V-4: the QFFT/QIFFT pair is still encoded, so the lowering is not silent");
        assert!(inline_re_executions(&qft, false, true).is_empty(),
                "`qifft` is not the forward `qfft`, so this is not a re-execution");

        // ...and a chain of ordinary forward operations is not flagged.
        let mut clean = Vec::new();
        let mut conv = mirop(MIROp::MWop, "%r1", "psi", "wconv");
        conv.imm = 4;
        clean.push(conv);
        let mut att = mirop(MIROp::MWop, "%r3", "psi", "watt");
        att.imm = 8;
        clean.push(att);
        clean.push(mirop(MIROp::MRet, "", "%r7", ""));
        assert!(inline_re_executions(&clean, false, true).is_empty());
    }

    /// A repeated UNDO step is redundant uncompute, not re-execution: A-4 counts the forward code
    /// being run again, and must not fail a program for something it does not measure.
    #[test]
    fn test_a_repeated_inline_undo_step_is_reported_not_scored() {
        let prog = vec![
            ei("qfft r1, r0, r0, #2"),
            ei("qifft r1, r0, r0"),   // the inline inverse the arm emits
            ei("qifft r1, r0, r0"),   // ...and the same inverse run a second time
            ei("barrier"),
        ];
        let a = audit_program(&prog);
        assert!(!a.leg_present);
        assert_eq!(a.repeated_uncompute_steps.len(), 1,
                   "the repeated undo step must be reported: {:?}", a.repeated_uncompute_steps);
        assert!(a.re_executed.is_empty(),
                "an undo step is not a forward instruction: {:?}", a.re_executed);
    }

    /// ★ An inline uncompute step is NOT a forward instruction, so a later undo step that repeats it
    /// is not re-execution.  This is the `test_builtins.qs` shape, and the first version of this
    /// audit got it wrong and reported the program as re-executing.
    #[test]
    fn test_an_inline_undo_step_is_not_a_forward_instruction() {
        // wnorm at 1, the arm's INLINE psi_restore at 2, more forward code, then the region close.
        let prog = vec![
            ei("add r1, r2, r3"),
            ei("wnorm r11, r10, r0"),
            ei("psi_restore r0, r0, r0"),   // inline: emitted BEFORE any save
            ei("mul r4, r5, r6"),
            ei("barrier"),
            ei("psi_save r0, r0, r0"),
            ei("psi_restore r0, r0, r0"),   // the region close's pairing restore
        ];
        let a = audit_program(&prog);
        assert_eq!(a.leg_len, 2);
        assert_eq!(a.re_executed_count(), 0,
                   "the leg's restore repeats an UNDO step, not a forward instruction: {:?}",
                   a.re_executed);
        assert!(a.re_executed.is_empty());
        assert!(a.leg_forward_opcodes.is_empty());
        assert_eq!(a.repeated_uncompute_steps.len(), 1,
                   "the repeat must still be reported: {:?}", a.repeated_uncompute_steps);
        assert_eq!(a.restores_before_the_first_save, vec![2],
                   "a restore before the first save is reported (it reads an uninitialised slot)");
        assert!(audit_no_re_execution(&prog, &[]).is_ok(),
                "redundant undo is not re-execution, and A-4 must not be failed for it");
    }

    /// The emitted-instruction type round-trips through the disassembler's own line format.
    #[test]
    fn test_emitted_instruction_round_trips_the_disassembler_format() {
        for s in ["psi_save r0, r0, r0", "psi_restore r0, r0, r0, #8", "wconv r0, r0, r0, #4",
                  "qifft r1, r0, r0", "barrier", "nop", "hlt", "wscale_inv r0, r1, r0, #3"] {
            let e = EmittedInst::parse(s).unwrap();
            assert_eq!(e.render(), s, "parse/render must round-trip");
        }
        assert!(EmittedInst::parse("").is_none());
        assert!(EmittedInst::parse("wconv rX, r0, r0").is_none());
    }

    // ---------------------------------------------------------------------------------------
    // 3. the network against the REAL arm
    // ---------------------------------------------------------------------------------------

    /// ★ THE REGISTERED A-4 TEST.  Every corpus source is driven through the real pass and the real
    /// lowering, and the emitted uncompute leg must contain no forward re-execution.  The test fails
    /// if a leg instruction duplicates a forward instruction, if a forward OPCODE appears in the
    /// leg at all, if an INLINE uncompute step re-runs its own forward instruction, or if a leg
    /// instruction cannot be classified.
    #[test]
    fn test_no_corpus_program_re_executes_a_forward_instruction() {
        let mut with_leg = 0usize;
        for (name, src) in CORPUS {
            let rep = build_and_audit(src, 1, false)
                .unwrap_or_else(|e| panic!("{} must run through the R2 arm: {}", name, e));
            assert_eq!(rep.audit.re_executed_count(), 0,
                       "{}: {} re-executed instruction(s): {:?}", name,
                       rep.audit.re_executed_count(), rep.audit.re_executed);
            assert!(rep.audit.leg_forward_opcodes.is_empty(),
                    "{}: a forward opcode appears in the uncompute leg at {:?}", name,
                    rep.audit.leg_forward_opcodes);
            assert!(rep.audit.unclassified.is_empty(),
                    "{}: unclassified leg instruction(s): {:?}", name, rep.audit.unclassified);
            assert!(rep.audit.inline_re_executed.is_empty(),
                    "{}: an inline uncompute step re-runs a forward instruction: {:?}", name,
                    rep.audit.inline_re_executed);
            if rep.audit.leg_present {
                with_leg += 1;
            }
        }
        // ── V-4: the leg is GONE, and the non-vacuity guard moves with the finding ──
        // The compiler emits no undo at all, so no corpus program has a leg.  The four assertions in
        // the loop above are therefore satisfied by construction, and it is the ABSENCE that has to
        // be asserted -- otherwise this test would pass while proving nothing (the failure mode the
        // old guard existed to prevent, inverted).
        assert_eq!(with_leg, 0,
                   "V-4: no corpus program has a leg at all -- the compiler emits no undo");
    }

    /// ★ V-4's corpus-wide snapshot witness: **no corpus program takes a snapshot any more.**
    ///
    /// Before V-4 this test asserted the *shape* of the pair on every program that had one: a save is
    /// always written back, and a save is never taken with an empty undo leg.  The pass emits no leg
    /// at all now, so the invariant that survives is the stronger one -- the pair is absent
    /// everywhere, and `seen` counts the programs that had a leg, which must be zero.  The inner
    /// assertions are kept (they say what a reader must check when a leg does appear again) and now
    /// assert the post-V-4 values, so the test is a witness in both directions.
    #[test]
    fn test_the_snapshot_pair_is_well_formed_on_the_corpus() {
        let mut seen = 0usize;
        for (name, src) in CORPUS {
            let rep = build_and_audit(src, 1, false).unwrap();
            let a = &rep.audit;
            if !a.leg_present {
                continue;
            }
            seen += 1;
            assert_eq!(a.snapshot_saves, 0, "{}: V-4: no region close carries a snapshot", name);
            assert_eq!(a.snapshot_restores, 0,
                       "{}: V-4: nothing is written back, because nothing was saved", name);
            assert_eq!(a.inverse_operators + a.snapshot_restores, 0,
                       "{}: V-4: the undo leg is empty -- the compiler emits no undo", name);
        }
        assert_eq!(seen, 0, "V-4: no program takes a snapshot any more");
    }

    /// ★ THE `test_builtins.qs` FINDING, stated so that it does not rot.
    ///
    /// On the build `exe D9B4F58A / pass 3A8A2871` that program's R2 arm emitted a snapshot-derived
    /// `psi_restore` INLINE (index 52 of 139, the inverse of a `wnorm`) while its only `psi_save`
    /// was emitted at the region close (index 137).  `exec_psi_restore` does not check
    /// `snapshot_valid`, so that instruction writes the never-initialised slot into the field; it
    /// was invisible in the corpus observables only because no wave operation had written the field
    /// at that point, which is why the differential harness could not see it and the emitted
    /// program could.
    ///
    /// The pass is being edited while this module is written, so the test asserts the INVARIANT
    /// rather than that build's indices: whatever the arm emits, the audit reports a restore that
    /// precedes its save, and A-4 does not fail on it.
    ///
    /// ★ **After V-4 this witness is VACUOUS, and that is recorded rather than repaired.**  The pass
    /// emits no snapshot pair and no reverse operator, so `restores_before_the_first_save` is empty
    /// for every program and `passes_a4()` holds trivially.  It is kept because the property it
    /// asserts -- "a restore before its save is reported, and is not scored as re-execution" -- must
    /// still hold when the machine's own retreat driver (`DESIGN.md` §3.2/§3.3) makes the shape
    /// reachable again; deleting the witness would be deleting the safety property with it.
    #[test]
    fn test_a_restore_before_its_save_is_reported_and_is_not_re_execution() {
        let src = CORPUS.iter().find(|(n, _)| *n == "test_builtins.qs").map(|(_, s)| *s)
            .expect("the corpus list carries test_builtins.qs");
        let rep = build_and_audit(src, 1, false).unwrap();
        assert_eq!(rep.audit.re_executed_count(), 0,
                   "an inline undo step is not a forward re-execution: {:?}", rep.audit.re_executed);
        assert!(rep.audit.passes_a4());
        // The observation is reported with its indices, and every one of them really is before the
        // program's first save -- that is the whole content of the finding.
        let first_save = rep.audit.leg_start;
        for at in &rep.audit.restores_before_the_first_save {
            match first_save {
                Some(s) => assert!(*at < s,
                                   "a restore reported as preceding the save is at {} but the \
                                    save is at {}", at, s),
                None => {}
            }
        }
        // The hand-built test above is what pins the mechanism; this one pins the real program.
        assert!(rep.audit.leg_present || rep.audit.restores_before_the_first_save.is_empty(),
                "a program with a restore but no save at all would be a new, worse shape");
    }

    /// ★ THE `Region::obligation` WITNESS — the second defect the wiring exposed.
    ///
    /// **The bug this prevents, measured.** When `mir.rs`'s region close was routed through this
    /// module, the planner *derived* "a snapshot is owed" from the site list while the pass
    /// *recorded* it from a different fact, and the two disagree on exactly one shape:
    ///
    /// * the pass records the obligation as **"a FIELD-CHANGING site was collected"**
    ///   (`r2_saw_obligation`, set only where the site is not resource-dead-after);
    /// * this module derived it from **the site's INVERSE lowering** -- a derivation V-4 deletes
    ///   with the encodability table, so the derived form now reads the region's own flags
    ///   (`needs_full_restore` / `inline_restore`) and the disagreement this witness pins is
    ///   *recorded `Some(false)`* against *derived "a wholesale restore is needed"*.
    ///
    /// A **dead-register** `qft` site lowers to `OP_PSI_RESTORE` and yet changes **no field**, so the
    /// derived form owed a snapshot, took it, and wrote it straight back -- A-6's `PURE_COST` shape,
    /// **+3 words per region**. Measured live as a **5-row byte regression** (`qsl_gate_v2`,
    /// `qsl_gate_v3`, `test_builtins` at two operating points).  That is history after V-4 (the
    /// sites are gone with the pass's emitters), and it is kept here because the *shape* -- recorded
    /// beats derived -- is the invariant, not the row that produced it.
    ///
    /// The witness pins both directions, so the field cannot silently stop being used:
    ///   * `obligation = Some(false)` ⇒ the **zero-cost marker**, one word, no snapshot, no restore,
    ///     even though the region's own flags would derive a snapshot;
    ///   * `obligation = Some(true)` ⇒ a real save and a restore.
    #[test]
    fn test_the_recorded_obligation_beats_the_derived_one() {
        // a `qft`-shaped site: its inverse is the snapshot write-back, but the forward op changes
        // no field when its destination is dead.
        let site = || RegionOp::new(
            mirop(MIROp::MQop, "%r3", "x", "qft"),
            Some(mirop(MIROp::MQftReverse, "%r3", "x", "qft")));

        // ── derived: nothing is RECORDED, and the region's own fact says a writer needs a
        //    wholesale restore -- so the planner owes a snapshot ──
        //
        // **V-4 changed what "derived" can be.**  It used to be derived from the site's inverse
        // lowering (`OP_PSI_RESTORE`), which is the deleted table; the derived form now reads the
        // region's own flags (`needs_full_restore` / `inline_restore`), which is the second half of
        // the disagreement this witness pins.
        let derived = Region {
            ops: vec![site()],
            needs_full_restore: true,
            inline_restore: false,
            obligation: None,
        };
        let dleg = derived.plan(Strategy::Retreat, false).expect("derived leg");
        assert!(dleg.iter().any(|m| m.func == SNAPSHOT_SAVE),
                "the derived form must owe a snapshot where a writer needs a wholesale restore");
        assert!(dleg.iter().any(|m| m.func == SNAPSHOT_RESTORE),
                "and it must write it back -- the pair is what the derived form produces");

        // ── recorded: the pass saw no FIELD change, so the region owes nothing ──
        let recorded = Region { obligation: Some(false), ..derived.clone() };
        let rleg = recorded.plan(Strategy::Retreat, false).expect("recorded leg");
        assert_eq!(rleg.len(), 1,
                   "a recorded 'nothing owed' region is ONE word, got {}: {:?}",
                   rleg.len(), rleg.iter().map(|m| m.func.clone()).collect::<Vec<_>>());
        assert_eq!(rleg[0].func, SNAPSHOT_SAVE_MARKER,
                   "and that word is the ZERO-COST marker, not a 512-bit snapshot");
        assert!(!rleg.iter().any(|m| m.func == SNAPSHOT_RESTORE),
                "nothing was saved, so nothing may be written back (the restore-before-save shape)");

        // ── recorded the other way: a field-changing site DOES owe one ──
        let owes = Region { obligation: Some(true), ..derived.clone() };
        let oleg = owes.plan(Strategy::Retreat, false).expect("owing leg");
        assert!(oleg.iter().any(|m| m.func == SNAPSHOT_SAVE), "owed must emit a real save");
        assert!(oleg.iter().any(|m| m.func == SNAPSHOT_RESTORE), "owed must write it back");
    }

    /// The pass's own A-6 invariant, at the level of THIS module: a real `psi_save` is never emitted
    /// with an empty undo leg.
    #[test]
    fn test_a_real_snapshot_is_never_taken_with_nothing_to_undo() {
        // nothing to undo at all ⇒ no leg, so no snapshot
        let empty = Region { ops: vec![], obligation: Some(false), ..Region::default() };
        assert!(empty.plan(Strategy::Retreat, false).is_none(),
                "an empty region must produce no leg, hence no snapshot");

        // (b) a LONE snapshot-derived site with nothing owed ⇒ exactly ONE word: the marker.
        //     No per-site inverse (the trailing restore would cover it) and no snapshot (nothing
        //     owed).  **Writing this corrected a belief I held while writing it:** the first version
        //     asserted a two-word leg for a lone `wconv` and failed with `["psi_save_marker"]` --
        //     the planner was right and the test's premise was wrong.
        let only_derived = Region {
            ops: vec![RegionOp::new(
                mirop(MIROp::MWop, "%r1", "psi", "wconv"),
                Some(mirop(MIROp::MWconvReverse, "%r1", "psi", "wconv")))],
            obligation: Some(false),
            ..Region::default()
        };
        let leg = only_derived.plan(Strategy::Retreat, false).expect("leg");
        assert_eq!(leg.len(), 1, "one word: {:?}",
                   leg.iter().map(|m| m.func.clone()).collect::<Vec<_>>());
        assert_eq!(leg[0].func, SNAPSHOT_SAVE_MARKER, "and it is the zero-cost marker");
        assert_eq!(leg.iter().filter(|m| m.func == SNAPSHOT_SAVE).count(), 0,
                   "no obligation means no 512-bit state is taken");
        assert_eq!(leg.iter().filter(|m| m.func == SNAPSHOT_RESTORE).count(), 0,
                   "nothing was saved, so nothing may be written back");

        // (c) a region that OWES a snapshot: the pair appears, and the snapshot-derived site is
        //     STILL not emitted per site -- one restore covers it.  That rule is what `plan`'s rule 1
        //     is for, and it is the half of this invariant a marker-only region cannot show.
        let owes = Region { obligation: Some(true), ..only_derived.clone() };
        let ol = owes.plan(Strategy::Retreat, false).expect("leg");
        assert_eq!(ol.iter().filter(|m| m.func == SNAPSHOT_SAVE).count(), 1, "one save");
        assert_eq!(ol.iter().filter(|m| m.func == SNAPSHOT_RESTORE).count(), 1, "one restore");
        assert_eq!(ol.len(), 2,
                   "save + restore and NOTHING per site: {:?}",
                   ol.iter().map(|m| m.func.clone()).collect::<Vec<_>>());
    }

    /// ★ THE DE-DUPLICATION WITNESS — and it exists because the rule was lost twice unnoticed.
    ///
    /// Undoing one site twice is not a second undo: it **re-applies the first**.  Measured in the
    /// pass, A-4 counted **11** `repeated_uncompute_steps` without the rule.
    ///
    /// **Why nothing caught its loss:** no corpus region contains two same-key sites, so the 108-row
    /// byte baseline is *identical* either way, A-4 reports `repeated undo = 0` either way, and the
    /// test that re-planned the arm's leg (deleted with the leg emitters in V-4) passed either way
    /// (an un-deduplicated leg is still *a* leg the flag combinations can produce).  **Behaviour
    /// preservation was vacuously true**, which is why the original "verification" proved nothing.
    ///
    /// This witness therefore constructs the case the corpus does not have -- two sites with the same
    /// `(reverse op, func, imm, dest)` -- and asserts the leg carries the inverse **once**.
    /// It was sabotage-tested: with the de-dup removed it FAILS.
    #[test]
    fn test_the_plan_deduplicates_its_undo_leg() {
        use crate::mir::{MIROp, MIRInst};

        // two sites, identical in every key component the de-dup uses
        let mk_site = || {
            let mut fwd = MIRInst::new(MIROp::MWop);
            fwd.func = "watt".to_string();
            fwd.imm = 7;
            fwd.dest = "%r3".to_string();
            fwd.src1 = "psi".to_string();
            let mut inv = MIRInst::new(MIROp::MWattReverse);
            inv.func = "watt".to_string();
            inv.imm = 7;
            inv.dest = "%r3".to_string();
            inv.src1 = "psi".to_string();
            RegionOp { forward: fwd, inverse: Some(inv) }
        };
        let region = Region {
            ops: vec![mk_site(), mk_site()],
            needs_full_restore: false,
            inline_restore: false,
            obligation: Some(true),
        };

        let leg = region.plan(Strategy::Retreat, false).expect("leg");
        let watt_reverses = leg.iter()
            .filter(|m| format!("{:?}", m.op) == "MWattReverse")
            .count();
        assert_eq!(watt_reverses, 1,
                   "the same inverse must appear ONCE, not once per duplicate site -- undoing a \
                    site twice re-applies the first undo. leg = {:?}",
                   leg.iter().map(|m| format!("{:?}/{}", m.op, m.func)).collect::<Vec<_>>());

        // and the control: two DIFFERENT sites must both survive, or the de-dup is over-broad and
        // would silently drop a real undo.
        let mut other = mk_site();
        other.inverse.as_mut().unwrap().imm = 9;   // a different key
        let two_distinct = Region {
            ops: vec![mk_site(), other],
            needs_full_restore: false,
            inline_restore: false,
            obligation: Some(true),
        };
        let leg2 = two_distinct.plan(Strategy::Retreat, false).expect("leg");
        let n2 = leg2.iter().filter(|m| format!("{:?}", m.op) == "MWattReverse").count();
        assert_eq!(n2, 2,
                   "two DISTINCT sites must both be undone; the de-dup must not swallow a real \
                    undo. leg = {:?}",
                   leg2.iter().map(|m| format!("{:?}/{}", m.op, m.func)).collect::<Vec<_>>());
    }
}
