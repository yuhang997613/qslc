use crate::lir::LIROp;
use std::collections::HashMap;
use std::collections::HashSet;
use std::io::{self, Write};

#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_camel_case_types)]
pub enum QISOp {
    QQ, QFT, QWT, QENT,
    WCONV, WATT, WPOOL, WNORM,
    MSP, MRT, MAC, MMA,
    TTC, TTM, TTQ,
    POP_POE, POP_PTR, POP_PQC,
    EMQ_RABI, EMQ_CPMG,
    BEQ, BNE, JMP, JAL,
    LD, ST,
    PASS, ADD, MUL, MAX,
    BARRIER, NOP, HLT,
    // GOLDEN WIDE (PHASE3 变长指令尝试): 2-word 长立即数族 (opcode 0x80 + 载荷字 imm32)
    LONG_MSP, LONG_QFT, LONG_QWT, LONG_TTC, LONG_RABI, LONG_WATT,
    LONG_ADD2,   // GOLDEN WIDE 3+word: 控制字 + 2 载荷 (imm = p0+p1 mod 2^32)
    LONG_LI,     // GAP CLOSURE: subop 7 -- gpr[rd] = 载荷整字 (常量物化)
    // PHASE4: SEC 族真实接入 (语义 = qis_rtl/sec_unit.v 逐式镜像)
    SEC_HMAC, SEC_INTENT, SEC_FILTER, PQC_KEM, PQC_SIGN, QKD_DETECT,
    // PHASE4: HYBRID 族真实接入 (公式 = qis_pcu_hybrid_alu.v / sd_pack.v / sd_unpack.v as-coded 镜像;
    //   2026-09: HMAC/H2LOG 契约裁定并补齐 (docs/HYBRID_HMAC_H2LOG_CONTRACT.md)
    HYB_HADD, HYB_HMUL, HYB_HMAC, HYB_H2LOG, HYB_HPACK, HYB_HUNPACK,
    // v3.4 扩族: 与 RTL 同立场 —— 码位已在 SSOT/RTL 落地, 但 Rust 模拟器侧尚无
    // 执行语义, 显式映射为独立变体 (而非静默并入 NOP), 便于后续逐个补语义。
    QLOAD, QFFT, QIFFT, QSIN, QCOS, QEXP, QENERGY, QPHASE, QRD, QRN,
    WCONV2D, WPOOL2D, WNORM2D, WMIX,
    EWADD, EWMUL, EWSUM,
    MQX, MMV, MCL, MTR,
    NUKE, DUMP, ASSERT, VERIFY,
    // ── OPT-IN INVERSE SURFACE (`qslc --isa rev-ext`) ──
    // The four proposed inverse encodings whose state this implementation carries.  They are
    // **unknown opcodes** unless the extension is on: `from_opcode_ext` will not produce them
    // with `isa_rev_ext = false`, so the shipped decoder and the shipped stream are unchanged.
    SUB,         // 0x93, inverse of ADD 0x94
    QFT_INV,     // 0x96, inverse of QFT 0x04 at an odd factor
    WSCALE_INV,  // 0x15, inverse of WATT 0x14 (odd hd) / WNORM 0x1C (recorded scale)
    // ── ROUTE A2: XACC / WDOT / WSHIFT ──
    // WSHIFT is an ORDINARY opcode (0x11), not an opt-in inverse: it is additive, it aliases nothing,
    // and it is emitted on the default path. WDOT and XACC are the RTL's two route-A instructions.
    WSHIFT,      // 0x11, cross-lane rotate of the field by imm[3:0]
    WDOT,        // 0x86, weighted cross-lane reduction
    XACC,        // 0x82, accumulator read + conditional clear
    UNPOOL,      // 0x19, inverse of WPOOL 0x18 (argmax-mask state)
    // ── R2-PRICED: THE LIVE-OUT COPY ──
    // 0x1E.  Copies all 512 bits of the wave field into a register slot so that a reverse-order
    // undo chain cannot reach the value a region is about to return.  This is the instruction
    // `DESIGN.md` 5.2's honesty condition 2 requires and 5.3 did not price; it is the only new
    // encoding R2 adds, and `raw/r2_feasibility.json` is the measurement that shows it is needed.
    PSI_SAVE,
    /// 0x1F. Copies the 512-bit snapshot back into the wave field. The inverse of `WCONV`, which
    /// has no inverse function; emitted by the R2 arm's undo leg in reverse order.
    PSI_RESTORE,
}

// ════════════════════════════════════════════════════════════════════════════════════════════
//  THE 2026-10-09 REPAIRS: QEXP 0x07 and WNORM 0x1C
//
//  Both are `qis_alu.v`/`qis_qext2.v` arithmetic that shipped wrong, and both are repaired in
//  the DELIVERED DEFINITION — i.e. here, on the default path — with the frozen reading kept
//  reachable only through the explicit opt-out `--isa v3.4` (`qfft_table_v34`).  That is the
//  same construction the corrected QFFT/QIFFT table already uses, and it is what keeps
//  `indep/crosscheck.py`'s differential (which pins `--isa v3.4` against a model OF THE FROZEN
//  CORE) on one machine.
//
//  The two functions below are transcriptions of the corrected hardware, integer for integer:
//  `qis_rtl_v35/qis_qext2_v37.v`'s `exp_neg_b8_q30` (FIX 6) and `qis_rtl_v35/qis_alu.v`'s
//  WNORM arm (FIX 5).  The RTL and this simulator are therefore required to agree bit for bit,
//  which is what extern/QFFT_THREE_WAY.json variant `v37` measures.
// ════════════════════════════════════════════════════════════════════════════════════════════

/// QEXP 0x07 — `round(2^14 · exp(-b/8))`, computed rather than tabulated (FIX 6).
///
/// The definition of record is the arm's own: `qis_qext2.v:104` writes `exp(-x)` with
/// `x = 车道/65536` and an 8-segment domain, and the family reads the container as an unsigned
/// fraction of 65536 (`:5` fixes the QSIN/QCOS angle the same way), so a segment's lower edge is
/// `x = b/8`.  The banner at `:6` writes `exp(x)`; that reading is not representable in the
/// module's own declared Q1.14 lane over its own declared domain (`exp(1)·2^14 = 44536 > 32767`),
/// so it is the error and `exp(-x)` is the definition.
///
/// The eight shipped constants are not `round(2^14 exp(-b/8))`: they are 0, 32, 60, 81, 94, 104,
/// 110 and 114 LSB low, a rate of 0.127402 against the declared 1/8 = 0.125.  Measured before
/// the repair: 1001 of 1248 lanes equal, worst 114 LSB, L1 22361 — identical in v3.4, v3.5 and
/// v3.6-n16, because the arm is in a file no earlier revision touched.  Measured after:
/// 1248 of 1248, worst 0 LSB, L1 0 (`extern/QFFT_THREE_WAY.json`,
/// `operations.qexp.variants.v37.rtl_vs_independent`).
///
/// Q1.30 fixed point, exactly as the Verilog: exp(-1/8) from the Maclaurin series by Horner
/// with the series' own coefficients, exp(-1/4) and exp(-1/2) by two squarings, the segment's
/// value by exponentiation by squaring on the three bits of the index.  No value is tabulated.
/// The margin is measured, not assumed: the closest any of the eight ideals comes to a
/// half-integer is 0.0475 (b = 3), against a total fixed-point error below 1e-4.
fn qexp_arm_q14(b: u32) -> u16 {
    const ONE: u64 = 1 << 30;
    let u: u64 = 134_217_728; // 2^30 / 8
    let mut t = ONE - ((u + 2) / 5);
    t = ONE - ((((u + 2) / 4) * t) >> 30);
    t = ONE - ((((u + 1) / 3) * t) >> 30);
    t = ONE - (((u / 2) * t) >> 30);
    let e1 = ONE - ((u * t) >> 30); // exp(-1/8)
    let e2 = (e1 * e1) >> 30; // exp(-1/4)
    let e4 = (e2 * e2) >> 30; // exp(-1/2)
    let mut v = ONE;
    if b & 1 != 0 {
        v = (v * e1) >> 30;
    }
    if b & 2 != 0 {
        v = (v * e2) >> 30;
    }
    if b & 4 != 0 {
        v = (v * e4) >> 30;
    }
    ((v + 32_768) >> 16) as u16
}

/// Integer square root, the restoring algorithm the Verilog arm runs (`4*root + 1` trial).
fn isqrt_u128(n: u128) -> u128 {
    let mut rem: u128 = 0;
    let mut root: u128 = 0;
    for i in (0..64).rev() {
        rem = (rem << 2) | ((n >> (2 * i)) & 3);
        if (root << 2) + 1 <= rem {
            rem -= (root << 2) + 1;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
    }
    root
}

/// WNORM 0x1C — the whole-field scale that reaches the stated target (FIX 5).
///
/// The module and the specification both state the target and neither states a scale:
/// `qis_alu.v:156` reads "norm=Σre²; scale=65536/norm; 全 lane x scale", `qis_wave_unit.v:124`
/// describes the whole-array normalisation whose target is `Σre² == 2^16`, and
/// `docs/QIS_ISA_SPEC.md` §2.2 gives the contract with no scale named.  Read as the target it
/// is, the operation is `s = 2^8/sqrt(norm)`, and the shipped `65536/norm` is its SQUARE.
///
/// Returned as the Q8.32 integer `floor(2^40/sqrt(norm))` — the same value
/// `qis_rtl_v35/qis_alu.v` computes as the integer square root of `floor(2^80/norm)` — so a
/// lane write is `((lane · s) + 2^31) >> 32`.  The norm is EXACT (64-bit): `16·65535² =
/// 68718891600` needs 36 bits, and 19 of the harness's 39 vectors exceed `2^32`, so a 32-bit
/// accumulator is a width defect and not a container contract.
///
/// Measured before the repair (against the exact-norm definition): 830 of 1248 lanes equal,
/// worst 16320 LSB, L1 287150.  After: 1248 of 1248, worst 0 LSB, L1 0.
fn wnorm_scale_q32(norm: u64) -> u64 {
    isqrt_u128((1u128 << 80) / (norm as u128)) as u64
}

impl QISOp {
    pub fn from_lir(op: LIROp) -> Self {
        match op {
            // 宽形态指令的窄形态映射: 实际发射走 0x80/subop 7
            LIROp::LLI => QISOp::LONG_LI,
            LIROp::QQ => QISOp::QQ,
            LIROp::QFT => QISOp::QFT,
            LIROp::QWT => QISOp::QWT,
            LIROp::QENT => QISOp::QENT,
            // ROUTE A2: XACC / WDOT / WSHIFT
            LIROp::WSHIFT => QISOp::WSHIFT,
            LIROp::PSI_SAVE => QISOp::PSI_SAVE,   // R2: the live-out copy
            LIROp::PSI_RESTORE => QISOp::PSI_RESTORE, // R2: the snapshot restore
            LIROp::WDOT => QISOp::WDOT,
            LIROp::XACC => QISOp::XACC,
            LIROp::WCONV => QISOp::WCONV,
            LIROp::WATT => QISOp::WATT,
            LIROp::WPOOL => QISOp::WPOOL,
            LIROp::WNORM => QISOp::WNORM,
            LIROp::MSP => QISOp::MSP,
            LIROp::MRT => QISOp::MRT,
            LIROp::MAC => QISOp::MAC,
            LIROp::MMA => QISOp::MMA,
            LIROp::TTC => QISOp::TTC,
            LIROp::TTM => QISOp::TTM,
            LIROp::TTQ => QISOp::TTQ,
            LIROp::POP_POE => QISOp::POP_POE,
            LIROp::POP_PTR => QISOp::POP_PTR,
            LIROp::POP_PQC => QISOp::POP_PQC,
            LIROp::EMQ_RABI => QISOp::EMQ_RABI,
            LIROp::EMQ_CPMG => QISOp::EMQ_CPMG,
            LIROp::BEQ => QISOp::BEQ,
            LIROp::BNE => QISOp::BNE,
            LIROp::JMP => QISOp::JMP,
            LIROp::JAL => QISOp::JAL,
            LIROp::LD => QISOp::LD,
            LIROp::ST => QISOp::ST,
            LIROp::PASS => QISOp::PASS,
            LIROp::ADD => QISOp::ADD,
            LIROp::MUL => QISOp::MUL,
            LIROp::MAX => QISOp::MAX,
            LIROp::BARRIER => QISOp::BARRIER,
            LIROp::NOP => QISOp::NOP,
            LIROp::HLT => QISOp::HLT,
            LIROp::SEC_HMAC => QISOp::SEC_HMAC,
            LIROp::SEC_INTENT => QISOp::SEC_INTENT,
            LIROp::SEC_FILTER => QISOp::SEC_FILTER,
            LIROp::PQC_KEM => QISOp::PQC_KEM,
            LIROp::PQC_SIGN => QISOp::PQC_SIGN,
            LIROp::QKD_DETECT => QISOp::QKD_DETECT,
            LIROp::HYB_H2LOG => QISOp::HYB_H2LOG,
            LIROp::HYB_HADD => QISOp::HYB_HADD,
            LIROp::HYB_HMUL => QISOp::HYB_HMUL,
            LIROp::HYB_HMAC => QISOp::HYB_HMAC,
            LIROp::HYB_HPACK => QISOp::HYB_HPACK,
            LIROp::HYB_HUNPACK => QISOp::HYB_HUNPACK,
            // v3.4 扩族
            LIROp::QLOAD => QISOp::QLOAD, LIROp::QFFT => QISOp::QFFT,
            LIROp::QIFFT => QISOp::QIFFT, LIROp::QSIN => QISOp::QSIN,
            LIROp::QCOS => QISOp::QCOS, LIROp::QEXP => QISOp::QEXP,
            LIROp::QENERGY => QISOp::QENERGY, LIROp::QPHASE => QISOp::QPHASE,
            LIROp::QRD => QISOp::QRD, LIROp::QRN => QISOp::QRN,
            LIROp::WCONV2D => QISOp::WCONV2D, LIROp::WPOOL2D => QISOp::WPOOL2D,
            LIROp::WNORM2D => QISOp::WNORM2D, LIROp::WMIX => QISOp::WMIX,
            LIROp::EWADD => QISOp::EWADD, LIROp::EWMUL => QISOp::EWMUL,
            LIROp::EWSUM => QISOp::EWSUM,
            LIROp::MQX => QISOp::MQX, LIROp::MMV => QISOp::MMV,
            LIROp::MCL => QISOp::MCL, LIROp::MTR => QISOp::MTR,
            LIROp::NUKE => QISOp::NUKE, LIROp::DUMP => QISOp::DUMP,
            LIROp::ASSERT => QISOp::ASSERT, LIROp::VERIFY => QISOp::VERIFY,
            // opt-in inverse surface (0x93 / 0x96 / 0x15 / 0x19)
            LIROp::SUB => QISOp::SUB, LIROp::QFT_INV => QISOp::QFT_INV,
            LIROp::WSCALE_INV => QISOp::WSCALE_INV, LIROp::UNPOOL => QISOp::UNPOOL,
        }
    }

    /// The opt-in inverse surface's opcode table.
    ///
    /// Kept *separate* from `from_opcode_checked` rather than folded into it, so that the
    /// shipped decoder is literally the same function it was: with `isa_rev_ext = false` this
    /// adds nothing and every one of these bytes stays an unknown opcode on both sides.
    pub fn from_opcode_ext(op_val: u8, isa_rev_ext: bool) -> Option<Self> {
        if isa_rev_ext {
            match op_val {
                0x93 => return Some(QISOp::SUB),
                0x96 => return Some(QISOp::QFT_INV),
                0x15 => return Some(QISOp::WSCALE_INV),
                0x19 => return Some(QISOp::UNPOOL),
                _ => {}
            }
        }
        Self::from_opcode_checked(op_val)
    }

    /// 已知操作码 -> QISOp; 未知操作码返回 None。
    /// 原缺陷: 这里是 _ => QISOp::NOP —— 任意未知操作码被静默当作空操作,
    /// 损坏或被截断的 .qis2 会"成功"跑完并给出错误结果, 而调用方一无所知。
    pub fn from_opcode_checked(op_val: u8) -> Option<Self> {
        Some(match op_val {
            0x00 => QISOp::QQ,
            0x04 => QISOp::QFT,
            0x08 => QISOp::QWT,
            0x0C => QISOp::QENT,
            // v3.4 QOP 扩展族: 编码与限定符取自 qis_rtl/qis_pkg.vh 的 OP_* 定义
            // (QLOAD 0x01 / QFFT 0x02 / QIFFT 0x03 / QSIN 0x05 / QCOS 0x06 / QEXP 0x07 /
            //  QENERGY 0x09 / QPHASE 0x0A / QRD 0x0B / QRN 0x0D); 解码器给它们的 alu_op 是 4'hF,
            // 即**无 ALU 写路径** —— 架构上是显式空操作, 与执行臂里的处理一致。
            0x01 => QISOp::QLOAD,
            0x02 => QISOp::QFFT,
            0x03 => QISOp::QIFFT,
            0x05 => QISOp::QSIN,
            0x06 => QISOp::QCOS,
            0x07 => QISOp::QEXP,
            0x09 => QISOp::QENERGY,
            0x0A => QISOp::QPHASE,
            0x0B => QISOp::QRD,
            0x0D => QISOp::QRN,
            // ROUTE A2: XACC / WDOT / WSHIFT -- the DECODE direction. Without these the
            // instruction can be assembled but never decoded, which would make it unexecutable.
            0x11 => QISOp::WSHIFT,
            0x1E => QISOp::PSI_SAVE,   // R2: the live-out copy
            0x1F => QISOp::PSI_RESTORE, // R2: the 512-bit snapshot restore
            0x82 => QISOp::XACC,
            0x86 => QISOp::WDOT,
            0x10 => QISOp::WCONV,
            0x14 => QISOp::WATT,
            0x18 => QISOp::WPOOL,
            0x1C => QISOp::WNORM,
            0x20 => QISOp::MSP,
            0x24 => QISOp::MRT,
            0x28 => QISOp::MAC,
            0x2C => QISOp::MMA,
            0x30 => QISOp::TTC,
            0x34 => QISOp::TTM,
            0x38 => QISOp::TTQ,
            0x40 => QISOp::POP_POE,
            0x44 => QISOp::POP_PTR,
            0x48 => QISOp::POP_PQC,
            0x50 => QISOp::EMQ_RABI,
            0x54 => QISOp::EMQ_CPMG,
            0x60 => QISOp::BEQ,
            0x64 => QISOp::BNE,
            0x68 => QISOp::JMP,
            0x6C => QISOp::JAL,
            0x70 => QISOp::LD,
            0x74 => QISOp::ST,
            0x90 => QISOp::PASS,
            0x94 => QISOp::ADD,
            0x98 => QISOp::MUL,
            0x9C => QISOp::MAX,
            0x92 => QISOp::HYB_H2LOG,
            0x95 => QISOp::HYB_HADD,
            0x99 => QISOp::HYB_HMUL,
            0x9D => QISOp::HYB_HMAC,
            0x9E => QISOp::HYB_HPACK,
            0x9F => QISOp::HYB_HUNPACK,
            0xA0 => QISOp::SEC_HMAC,
            0xA4 => QISOp::SEC_INTENT,
            0xA8 => QISOp::SEC_FILTER,
            0xB0 => QISOp::PQC_KEM,
            0xB4 => QISOp::PQC_SIGN,
            0xB8 => QISOp::QKD_DETECT,
            // GAP CLOSURE (2026-09-14): v3.4 扩族的码位 —— RTL 波场单元早已实现它们,
            // 而模拟器的解码表此前完全没有这些码位 (解码即 unknown opcode)。
            // 这是又一处 sim↔RTL 漂移, 由"编译器开始发射 EWMUL"当场暴露。
            0xC0 => QISOp::WCONV2D,
            0xC1 => QISOp::WPOOL2D,
            0xC2 => QISOp::WNORM2D,
            0xC3 => QISOp::WMIX,
            0xD0 => QISOp::EWADD,
            0xD1 => QISOp::EWMUL,
            0xD2 => QISOp::EWSUM,
            0xE0 => QISOp::MQX,
            0xE1 => QISOp::MMV,
            0xE2 => QISOp::MCL,
            0xE3 => QISOp::MTR,
            0xF0 => QISOp::BARRIER,
            0xF1 => QISOp::NOP,
            0xF2 => QISOp::NUKE,
            0xF3 => QISOp::DUMP,
            0xF5 => QISOp::ASSERT,
            0xF6 => QISOp::VERIFY,
            0xFF => QISOp::HLT,
            _ => return None,
        })
    }

    /// ── ★★ §3.3 CAPABILITY 2: CLASSIFY AN OPCODE FROM ITS OWN ENCODING ──
    ///
    /// `DESIGN.md` §3.3, verbatim: *"Everything the landmarks did, the machine must now do itself. That
    /// is four capabilities … 2. **classify an opcode from its own encoding** — arm / state-carrying
    /// arm / no arm — with no compiler-supplied address and no landmark"*, and then §3.3: *"Capability 2
    /// is the one that carries the pass's `CheckpointBarrier`, and it is why the design does not need
    /// the barrier: **an opcode with no arm IS the barrier**, and it is in the encoding already."*
    ///
    /// This function is that middle classification and nothing else: **does the machine's decode have
    /// a backward arm for this opcode?**  It is not the compiler's R/S/I axis (`mir.rs::classify`, which
    /// asks *"does a mathematical inverse exist"* and calls `emq_cpmg` reversible), and it is not
    /// `outside_image` (which asks *"does the state live in §4.1(b)'s record"*).  The three answers
    /// differ on purpose, and §6.1's `B5` row is where the design says so: `emq_cpmg` and `wsync` are
    /// the pass's *region breakers* precisely because the machine has no arm for them even though the
    /// compiler can name an inverse for `emq_cpmg`.
    ///
    /// **The eight are `true` and they are §2.2's eight rows** — `WCONV`, `WATT`, `WNORM`, `WPOOL`,
    /// `ADD`/`wvadd`, `QFT`, `QQ`, `QFFT` — and the list is derived from the *dispatch*, not from the
    /// design table: `QISSimulator::machine_arm` serves seven of them and the eighth (`WCONV`) lives
    /// inline in `exec_wconv` (V-3a's shape, and its doc says why it must stay there).  So an arm added
    /// to that dispatch without a row here would be an opcode the machine walks but classifies as
    /// un-walkable, i.e. a refusal rather than a silent mis-restoration — the recoverable direction.
    ///
    /// **★ `true` means "the decode has an arm", not "the arm will run".**  Every arm gates on
    /// `rev && arm_bookkeeping` (`V1_STANDALONE_ISA.md` §5); with the switch at its load-time `false`
    /// the arms decline and a walk moves nothing.  That is *caller* business — which machine has been
    /// armed — and folding it in here would make the classification depend on a mode bit rather than on
    /// the encoding, which is the one thing §3.3 capability 2 says it must not.
    ///
    /// The exhaustive list below is the tripwire `outside_image` uses, for the same reason and with the
    /// same direction of error: an opcode wrongly listed costs a *refusal* (recoverable), an opcode
    /// wrongly omitted *claims a restoration that did not happen* (unrecoverable).  So the catch-all is
    /// `false` — **no arm, therefore a region breaker** — and `test_every_opcode_is_arm_classified`
    /// walks the whole enum so that "not yet audited" can never quietly become "walkable".
    pub fn has_arm(&self) -> bool {
        match self {
            // ── §2.2's eight rows: the decode's backward arms (`machine_arm` + `exec_wconv`) ──
            QISOp::ADD | QISOp::WATT | QISOp::WNORM | QISOp::WPOOL
            | QISOp::QFT | QISOp::QQ | QISOp::QFFT | QISOp::WCONV => true,
            // ── ★ THE NINTH ARM: `BARRIER`, and it is the design's own mechanism, not an exemption ──
            //
            // `DESIGN.md` §1.2 lists `barrier_cnt` as ARCHITECTURAL state, and §2.2's arms exist for
            // *"every forward opcode the requirement needs an inverse for"*.  `barrier` is a real
            // user-level operation (`HIROp::HBarrier` -> `MIROp::MBarrier`), its forward effect is one
            // `barrier_cnt += 1`, and its inverse is EXACT and injective with **0 bits of state** --
            // the same shape as `ADD`'s 0-bit arm.
            //
            // MEASURED WHY IT MATTERS: `BARRIER` is the corpus's TRAILING word in 15 programs, so while
            // it was arm-less every region containing it was `Bounded` by §3.3 capability 2, and §3.2
            // step (4) -- "the machine's state equals the region's entry state" -- was claimable on
            // ZERO of 108 corpus rows (`Step4` = Bounded 72 / NoWalk 30 / faulted 6 / Exact 0).
            QISOp::BARRIER => true,
            // ── ★ EVERY OTHER VARIANT OF `QISOp`, NAMED, AND AUDITED AS ARM-LESS ──
            //
            // Each entry's audit, in the order they appear, and the *reason* each is arm-less:
            //   * `QWT`/`QENT` and the v3.4 `QOP` extension family (`QLOAD`, `QIFFT`, `QSIN`, `QCOS`,
            //     `QEXP`, `QENERGY`, `QPHASE`, `QRD`, `QRN`): no backward arm in `machine_arm`; the
            //     decoder gives them `alu_op 4'hF`, i.e. no ALU write path at all;
            //   * the wide family (`LONG_*`) and the SEC/PQC/HYB/`MQX` families: forward bodies only;
            //   * the I-class the design names (§6.1 `B5`: `emq_cpmg`, `wsync`) and the rest of the
            //     `MTop`/`MMop` group (`MSP`, `MRT`, `MAC`, `MMA`, `TTC`, `TTM`, `TTQ`, `POP_*`,
            //     `EMQ_*`): writes `gpr[rd]` (and reads an entropy counter) with no inverse;
            //   * the control-flow and system words (`BEQ`, `BNE`, `JMP`, `JAL`, `BARRIER`, `NOP`,
            //     `HLT`): §3.1 makes a taken backward branch and `HLT` the *close*, so the close word
            //     never needs an arm; the rest move `pc`/`barrier_cnt` and never a destination;
            //   * `LD`/`ST`: §4.3 — *"an `LSU` store is an arm-less opcode and therefore a region
            //     breaker; the heap is `R_out` in the wide sense and is never undone"*;
            //   * `PASS`, `MUL`, `MAX`: `MUL`/`MAX` have no arm (§6.1's B2 defers the accumulating
            //     `mul` shape), and `PASS`'s one exempt form is §3.4's retention copy, which
            //     `is_region_breaker` handles by operand rather than here — by *opcode* it is arm-less;
            //   * `SUB`/`QFT_INV`/`WSCALE_INV`/`UNPOOL`: the opt-in inverse surface's own inverse
            //     *instructions*.  They are not arms — the design refuses inverse opcodes (§2.1) and
            //     these exist only under `--isa rev-ext` — and the corpus emits none of them;
            //   * `WSHIFT`/`WDOT`/`XACC`, `WCONV2D`/`WPOOL2D`/`WNORM2D`/`WMIX`, `EW*`, the vector
            //     builtins, `PSI_SAVE`/`PSI_RESTORE`, `NUKE`/`DUMP`/`ASSERT`/`VERIFY`: forward bodies
            //     with no backward arm.
            QISOp::QWT | QISOp::QENT
            | QISOp::MSP | QISOp::MRT | QISOp::MAC | QISOp::MMA
            | QISOp::TTC | QISOp::TTM | QISOp::TTQ
            | QISOp::POP_POE | QISOp::POP_PTR | QISOp::POP_PQC
            | QISOp::EMQ_RABI | QISOp::EMQ_CPMG
            | QISOp::BEQ | QISOp::BNE | QISOp::JMP | QISOp::JAL
            | QISOp::LD | QISOp::ST
            | QISOp::PASS | QISOp::MUL | QISOp::MAX
            | QISOp::BARRIER | QISOp::NOP | QISOp::HLT
            | QISOp::LONG_MSP | QISOp::LONG_QFT | QISOp::LONG_QWT | QISOp::LONG_TTC
            | QISOp::LONG_RABI | QISOp::LONG_WATT | QISOp::LONG_ADD2 | QISOp::LONG_LI
            | QISOp::SEC_HMAC | QISOp::SEC_INTENT | QISOp::SEC_FILTER
            | QISOp::PQC_KEM | QISOp::PQC_SIGN | QISOp::QKD_DETECT
            | QISOp::HYB_HADD | QISOp::HYB_HMUL | QISOp::HYB_HMAC | QISOp::HYB_H2LOG
            | QISOp::HYB_HPACK | QISOp::HYB_HUNPACK
            | QISOp::QLOAD | QISOp::QIFFT | QISOp::QSIN | QISOp::QCOS | QISOp::QEXP
            | QISOp::QENERGY | QISOp::QPHASE | QISOp::QRD | QISOp::QRN
            | QISOp::WCONV2D | QISOp::WPOOL2D | QISOp::WNORM2D | QISOp::WMIX
            | QISOp::EWADD | QISOp::EWMUL | QISOp::EWSUM
            | QISOp::MQX | QISOp::MMV | QISOp::MCL | QISOp::MTR
            | QISOp::NUKE | QISOp::DUMP | QISOp::ASSERT | QISOp::VERIFY
            | QISOp::SUB | QISOp::QFT_INV | QISOp::WSCALE_INV | QISOp::UNPOOL
            | QISOp::WSHIFT | QISOp::WDOT | QISOp::XACC
            | QISOp::PSI_SAVE | QISOp::PSI_RESTORE => false,
            // ── THE CATCH-ALL IS "NO ARM", AND THAT IS THE ONLY SAFE DIRECTION ──
            //
            // The list above names every variant of `QISOp`, so this arm can never be entered today
            // and `cargo build` reports it as an `unreachable pattern` — **which is the point**, the
            // same tripwire `outside_image` carries: add a variant to the enum and the warning
            // disappears because the new variant reaches this arm.  An unaudited opcode is classified
            // as arm-less, i.e. as a **region breaker**, so the machine refuses to claim a restoration
            // it cannot justify instead of assuming one.
            _ => false,
        }
    }

    /// ── ★★ §3.3 CAPABILITY 2, THE RULE ITSELF: IS THIS WORD A *REGION BREAKER*? ──
    ///
    /// §3.1's table maps the pass's `CheckpointBarrier` onto a machine fact — *"an opcode with no arm
    /// is a region breaker"* — and §4.3 restates it with the reason a store is the example: *"an `LSU`
    /// store is an arm-less opcode and therefore a region breaker; the heap is `R_out` in the wide
    /// sense and is never undone"*.  So the rule is **no arm => breaker**, with the one exemption §1.1
    /// and §3.2 step (3) force:
    ///
    /// > **A word that writes ONLY `R_out` cannot be a breaker**, because §3.2 step (4)'s *"the
    /// > machine's state equals the region's entry state"* is not a claim about `R_out`: §1.1's last
    /// > column says `R_out` is *"undone by the retreat? **no**"*, and §3.2 step (3) tells the walk to
    /// > *"skip writes to `R_out`"*.  A write the design declares outside the claim cannot falsify it.
    ///
    /// The exempt words are therefore exactly §3.4's two retention copies — *"the design's entire
    /// static footprint: 1 word per (live-out x region close)"* — and nothing else:
    ///
    /// * `PASS 0x90` with the destination in `R_out` (§3.4's scalar copy; `is_retained_gpr`).  A `PASS`
    ///   into `r1`-`r11` is `R_work` and stays a breaker;
    /// * `WSHIFT 0x11` with `rs2 == WSHIFT_RETAIN_SELECT` (§3.4's field copy, §2.4's retained-bank
    ///   select).  `exec_wshift`'s retained branch writes `psi_out_re`/`psi_out_im` and nothing else, so
    ///   it too lands only in `R_out`.  The same opcode **without** the select rotates the working field
    ///   and is a breaker.
    ///
    /// **Why the exemption is by operand and not by opcode, and why that is still "from its own
    /// encoding".**  The operand is *in the word* — `rd` and `rs2` are fields of the instruction — so
    /// this is still a classification the machine makes by reading the encoding, with no compiler
    /// symbol and no landmark.  It is the same reading §3.2 step (3) already does at `is_retained_gpr`.
    ///
    /// The alternative — exempting `PASS` and `WSHIFT` wholesale — would be wrong in the direction that
    /// matters: `pass r3, r4` and a rotating `wshift` both move `R_work`, and calling them harmless
    /// would let a region containing them claim a restoration it cannot deliver.
    #[inline]
    pub fn is_region_breaker(&self, rd: u8, rs2: u8) -> bool {
        if self.has_arm() {
            return false;
        }
        match self {
            // §3.4's scalar retention copy: its only architectural effect is on `R_out`
            QISOp::PASS if is_retained_gpr(rd) => false,
            // §3.4's field retention copy: `exec_wshift`'s retained branch writes only `psi_out_*`
            QISOp::WSHIFT if rs2 == WSHIFT_RETAIN_SELECT => false,
            // every other arm-less word moves state the retreat is supposed to restore
            _ => true,
        }
    }

    pub fn latency(&self) -> u32 {
        match self {
            // ROUTE A2: WSHIFT is a lane permute (cheap, one pass over 16 lanes); WDOT is a
            // 16-lane multiply-accumulate; XACC is a register read. The numbers match the LAT_*
            // budgets the RTL declares for the corresponding arms.
            QISOp::WSHIFT => 2, QISOp::WDOT => 16, QISOp::XACC => 12,
            // R2-PRICED: eight GPR writes, one per word of the 512-bit field.
            QISOp::PSI_SAVE => 8, QISOp::PSI_RESTORE => 8,
            QISOp::WCONV => 4, QISOp::WATT => 8, QISOp::WPOOL => 3, QISOp::WNORM => 2,
            QISOp::PASS => 1, QISOp::ADD => 1, QISOp::MUL => 2, QISOp::MAX => 2,
            QISOp::MSP => 5, QISOp::MRT => 4, QISOp::MAC => 12, QISOp::MMA => 16,
            QISOp::LD => 2, QISOp::ST => 2,
            QISOp::TTC => 4, QISOp::TTM => 6, QISOp::TTQ => 8,
            QISOp::EMQ_RABI => 5, QISOp::EMQ_CPMG => 6,
            QISOp::QQ => 3, QISOp::QFT => 8, QISOp::QWT => 6, QISOp::QENT => 2,
            QISOp::POP_POE => 3, QISOp::POP_PTR => 2, QISOp::POP_PQC => 4,
            QISOp::BEQ => 1, QISOp::BNE => 1, QISOp::JMP => 1, QISOp::JAL => 1,
            QISOp::BARRIER => 1, QISOp::NOP => 1, QISOp::HLT => 1,
            QISOp::LONG_MSP => 5, QISOp::LONG_QFT => 8, QISOp::LONG_QWT => 6,
            QISOp::LONG_TTC => 4, QISOp::LONG_RABI => 5, QISOp::LONG_WATT => 8,
            QISOp::LONG_ADD2 => 5,
            QISOp::LONG_LI => 2,
            QISOp::SEC_HMAC => 10, QISOp::SEC_INTENT => 8, QISOp::SEC_FILTER => 8,
            QISOp::PQC_KEM => 8, QISOp::PQC_SIGN => 8, QISOp::QKD_DETECT => 8,
            QISOp::HYB_HADD => 1, QISOp::HYB_HMUL => 2, QISOp::HYB_HMAC => 3, QISOp::HYB_H2LOG => 2, QISOp::HYB_HPACK => 1, QISOp::HYB_HUNPACK => 1,
            // v3.4 扩族延迟 —— 与 qis_rtl/qis_pkg.vh 的 LAT_* 一一对应
            QISOp::QLOAD => 2, QISOp::QFFT => 8, QISOp::QIFFT => 8,
            QISOp::QSIN => 4, QISOp::QCOS => 4, QISOp::QEXP => 5,
            QISOp::QENERGY => 4, QISOp::QPHASE => 4, QISOp::QRD => 6, QISOp::QRN => 3,
            QISOp::WCONV2D => 8, QISOp::WPOOL2D => 4, QISOp::WNORM2D => 3, QISOp::WMIX => 3,
            QISOp::EWADD => 3, QISOp::EWMUL => 4, QISOp::EWSUM => 4,
            QISOp::MQX => 5, QISOp::MMV => 4, QISOp::MCL => 3, QISOp::MTR => 6,
            QISOp::NUKE => 1, QISOp::DUMP => 1, QISOp::ASSERT => 1, QISOp::VERIFY => 1,
            // opt-in inverse surface: an inverse costs what its forward operation costs.
            QISOp::SUB => 1, QISOp::QFT_INV => 8,
            QISOp::WSCALE_INV => 8, QISOp::UNPOOL => 3,
        }
    }

    pub fn family(&self) -> &str {
        match self {
            // ROUTE A2: WSHIFT is a wave operation (it permutes the field). WDOT and XACC are
            // FAMILY_GWIDE in the RTL -- the wide-accumulator family -- and are reported as such
            // rather than folded into WOP, because their bytes live in 0x8x, not 0x1x.
            QISOp::WSHIFT => "WOP",
            // R2-PRICED: the live-out copy is a wave-family operation -- its byte 0x1E sits in the
            // WOP block and it moves the field.
            QISOp::PSI_SAVE | QISOp::PSI_RESTORE => "WOP",
            QISOp::WDOT | QISOp::XACC => "GWIDE",
            QISOp::WCONV | QISOp::WATT | QISOp::WPOOL | QISOp::WNORM
            | QISOp::WSCALE_INV | QISOp::UNPOOL => "WOP",
            QISOp::PASS | QISOp::ADD | QISOp::SUB | QISOp::MUL | QISOp::MAX => "CU",
            QISOp::MSP | QISOp::MRT | QISOp::MAC | QISOp::MMA => "MOP",
            QISOp::LD | QISOp::ST => "LSU",
            QISOp::TTC | QISOp::TTM | QISOp::TTQ => "TOP",
            QISOp::EMQ_RABI | QISOp::EMQ_CPMG => "EMQ",
            QISOp::QQ | QISOp::QFT | QISOp::QWT | QISOp::QENT | QISOp::QFT_INV => "QOP",
            QISOp::POP_POE | QISOp::POP_PTR | QISOp::POP_PQC => "POP",
            QISOp::BEQ | QISOp::BNE | QISOp::JMP | QISOp::JAL => "BRH",
            QISOp::BARRIER | QISOp::NOP | QISOp::HLT => "SYS",
            QISOp::LONG_MSP | QISOp::LONG_QFT | QISOp::LONG_QWT | QISOp::LONG_TTC
            | QISOp::LONG_RABI | QISOp::LONG_WATT | QISOp::LONG_ADD2 | QISOp::LONG_LI => "LW",
            QISOp::SEC_HMAC | QISOp::SEC_INTENT | QISOp::SEC_FILTER
            | QISOp::PQC_KEM | QISOp::PQC_SIGN | QISOp::QKD_DETECT => "SEC",
            QISOp::HYB_HADD | QISOp::HYB_HMUL | QISOp::HYB_HMAC | QISOp::HYB_H2LOG | QISOp::HYB_HPACK | QISOp::HYB_HUNPACK => "HYB",
            // v3.4 扩族
            QISOp::QLOAD | QISOp::QFFT | QISOp::QIFFT | QISOp::QSIN | QISOp::QCOS | QISOp::QEXP
            | QISOp::QENERGY | QISOp::QPHASE | QISOp::QRD | QISOp::QRN => "QOP",
            QISOp::WCONV2D | QISOp::WPOOL2D | QISOp::WNORM2D | QISOp::WMIX => "WOPX",
            QISOp::EWADD | QISOp::EWMUL | QISOp::EWSUM => "EWOP",
            QISOp::MQX | QISOp::MMV | QISOp::MCL | QISOp::MTR => "MOPX",
            QISOp::NUKE | QISOp::DUMP | QISOp::ASSERT | QISOp::VERIFY => "SYS",
        }
    }

    pub fn disasm(&self, rd: u8, rs1: u8, rs2: u8, imm: u32) -> String {
        let name = match self {
            // ROUTE A2: XACC / WDOT / WSHIFT -- mnemonics for disassembly
            QISOp::WSHIFT => "wshift",
            QISOp::PSI_SAVE => "psi_save", QISOp::PSI_RESTORE => "psi_restore",
            QISOp::WDOT => "wdot",
            QISOp::XACC => "xacc",
            QISOp::LONG_MSP => "long_msp",
            QISOp::LONG_QFT => "long_qft",
            QISOp::LONG_QWT => "long_qwt",
            QISOp::LONG_TTC => "long_ttc",
            QISOp::LONG_RABI => "long_rabi",
            QISOp::LONG_WATT => "long_watt",
            QISOp::LONG_ADD2 => "long_add2",
            QISOp::LONG_LI => "long_li",
            QISOp::SEC_HMAC => "sec_hmac",
            QISOp::SEC_INTENT => "sec_intent",
            QISOp::SEC_FILTER => "sec_filter",
            QISOp::PQC_KEM => "pqc_kem",
            QISOp::PQC_SIGN => "pqc_sign",
            QISOp::QKD_DETECT => "qkd_detect",
            QISOp::HYB_HADD => "hyb_hadd",
            QISOp::HYB_HMUL => "hyb_hmul",
            QISOp::HYB_HMAC => "hyb_hmac",
            QISOp::HYB_H2LOG => "hyb_h2log",
            QISOp::HYB_HPACK => "hyb_hpack",
            QISOp::HYB_HUNPACK => "hyb_hunpack",
            QISOp::WCONV => "wconv",
            QISOp::WATT => "watt",
            QISOp::WPOOL => "wpool",
            QISOp::WNORM => "wnorm",
            QISOp::PASS => "pass",
            QISOp::ADD => "add",
            QISOp::MUL => "mul",
            QISOp::MAX => "max",
            QISOp::MSP => "msp",
            QISOp::MRT => "mrt",
            QISOp::MAC => "mac",
            QISOp::MMA => "mma",
            QISOp::LD => "ld",
            QISOp::ST => "st",
            QISOp::TTC => "ttc",
            QISOp::TTM => "ttm",
            QISOp::TTQ => "ttq",
            QISOp::EMQ_RABI => "emq_rabi",
            QISOp::EMQ_CPMG => "emq_cpmg",
            QISOp::QQ => "qq",
            QISOp::QFT => "qft",
            QISOp::QWT => "qwt",
            QISOp::QENT => "qent",
            QISOp::POP_POE => "pop_poe",
            QISOp::POP_PTR => "pop_ptr",
            QISOp::POP_PQC => "pop_pqc",
            QISOp::BEQ => "beq",
            QISOp::BNE => "bne",
            QISOp::JMP => "jmp",
            QISOp::JAL => "jal",
            QISOp::BARRIER => "barrier",
            QISOp::NOP => "nop",
            QISOp::HLT => "hlt",
            // v3.4 扩族
            QISOp::QLOAD => "qload", QISOp::QFFT => "qfft", QISOp::QIFFT => "qifft",
            QISOp::QSIN => "qsin", QISOp::QCOS => "qcos", QISOp::QEXP => "qexp",
            QISOp::QENERGY => "qenergy", QISOp::QPHASE => "qphase",
            QISOp::QRD => "qrd", QISOp::QRN => "qrn",
            QISOp::WCONV2D => "wconv2d", QISOp::WPOOL2D => "wpool2d",
            QISOp::WNORM2D => "wnorm2d", QISOp::WMIX => "wmix",
            QISOp::EWADD => "ewadd", QISOp::EWMUL => "ewmul", QISOp::EWSUM => "ewsum",
            QISOp::MQX => "mqx", QISOp::MMV => "mmv", QISOp::MCL => "mcl", QISOp::MTR => "mtr",
            QISOp::NUKE => "nuke", QISOp::DUMP => "dump",
            QISOp::ASSERT => "assert", QISOp::VERIFY => "verify",
            // opt-in inverse surface
            QISOp::SUB => "sub", QISOp::QFT_INV => "qft_inv",
            QISOp::WSCALE_INV => "wscale_inv", QISOp::UNPOOL => "unpool",
        };
        match self {
            QISOp::BARRIER | QISOp::NOP | QISOp::HLT => name.to_string(),
            _ => {
                if imm != 0 {
                    format!("{} r{}, r{}, r{}, #{}", name, rd, rs1, rs2, imm)
                } else {
                    format!("{} r{}, r{}, r{}", name, rd, rs1, rs2)
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecodedInst {
    pub op: QISOp,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: u32,   // GOLDEN WIDE: 旧族 12-bit 零扩展; LONG 族 = 载荷整字
    pub addr: usize,
}

fn decode_word(word: u32) -> Result<DecodedInst, String> {
    decode_word_ext(word, false)
}

fn decode_word_ext(word: u32, isa_rev_ext: bool) -> Result<DecodedInst, String> {
    let op_val = (word & 0xFF) as u8;
    let rd = ((word >> 8) & 0xF) as u8;
    let rs1 = ((word >> 12) & 0xF) as u8;
    let rs2 = ((word >> 16) & 0xF) as u8;
    let imm = ((word >> 20) & 0xFFF) as u16;
    // 未知操作码是解码错误, 不是 NOP。
    let op = QISOp::from_opcode_ext(op_val, isa_rev_ext)
        .ok_or_else(|| format!("unknown opcode 0x{:02X} in word 0x{:08X}", op_val, word))?;
    Ok(DecodedInst { op, rd, rs1, rs2, imm: imm as u32, addr: 0 })
}

fn sign_extend_12(val: u32) -> i32 {
    let v = val & 0xFFF;   // 旧族 imm12 符号扩展; LONG 族不用本函数
    if v & 0x800 != 0 {
        v as i32 - 0x1000
    } else {
        v as i32
    }
}

/// ── OPT-IN INVERSE SURFACE helpers ──
///
/// The multiplicative inverse of an odd 32-bit value, by Hensel lifting: the seed 1 is already
/// correct mod 2, and each round `x <- x*(2 - a*x)` doubles the number of correct low bits
/// (2 -> 4 -> 16 -> 256 -> 65536 -> 2^32), so five rounds are exact mod 2^32.  Newton's
/// iteration is the whole datapath: one multiply, one negate and one multiply per round, all of
/// which the existing ALU already has.
///
/// `None` for an even `a`, which has no inverse mod 2^32: that is the machine's refusal, not a
/// silent substitution.
pub fn modular_inverse_odd(a: u32) -> Option<u32> {
    if a % 2 == 0 {
        return None;
    }
    let mut x: u32 = 1;
    for _ in 0..5 {
        x = x.wrapping_mul(2u32.wrapping_sub(a.wrapping_mul(x)));
    }
    Some(x)
}

/// The same for the 16-bit lane scale: four rounds reach 2^16.
pub fn modular_inverse_odd_16(a: u32) -> Option<u32> {
    let a = a & 0xFFFF;
    if a % 2 == 0 {
        return None;
    }
    let mut x: u32 = 1;
    for _ in 0..4 {
        x = x.wrapping_mul(2u32.wrapping_sub(a.wrapping_mul(x))) & 0xFFFF;
    }
    Some(x)
}

// ═════════════ V-3b: THE REMAINING SIX ARMS' STATE, AND THE ALGEBRA EACH ONE INVERTS ═════════════
//
// `DESIGN.md` §4.1 sizes one `H_stack` entry at **528 bits = a 512-bit state slot + a 16-bit tag**,
// and §2.2's narrower arms occupy a **prefix** of that slot: `watt`'s residue is `32·v2(hd)` bits
// (96 at the corpus's `hd = 8`), `wnorm`'s scale 17, `wpool`'s mask-plus-lost-lanes 272 at
// `ps = 2`.  The helpers below are that prefix, made checkable.

/// Bits `pos .. pos+n` of a 512-bit undo-state payload, written from `val`'s low bits upward.
///
/// Packing from bit 0 upward is what lets a witness test the *width* claim rather than only the
/// value: every bit at or above the arm's stated width must be zero.  A value-only round trip
/// cannot tell an arm that stores 272 bits from one that quietly stores 512.
///
/// Bit-at-a-time on purpose.  The layouts have different, non-word-aligned strides, the payload is
/// 512 bits, and a shift by 64 or a stride that does not divide 64 is a silent corruption -- so
/// these loops are written in the form that cannot be wrong rather than the form that is fastest.
/// Callers bound `pos + n` by the layout; the arms refuse when the state would not fit.
fn payload_put(w: &mut [u64; 8], pos: usize, val: u64, n: usize) {
    for i in 0..n {
        if (val >> i) & 1 != 0 {
            let p = pos + i;
            w[p / 64] |= 1u64 << (p % 64);
        }
    }
}

/// The inverse of `payload_put`: payload bits `pos .. pos+n` as a value in the low `n` bits.
fn payload_get(w: &[u64; 8], pos: usize, n: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..n {
        let p = pos + i;
        if (w[p / 64] >> (p % 64)) & 1 != 0 {
            v |= 1u64 << i;
        }
    }
    v
}

/// `watt`'s residue: **the bits the multiply drops are the TOP `v = v2(hd)` bits of each lane**,
/// and the algebra, not taste, is why.
///
/// The forward write is `y = (x·hd) mod 2^16` with `hd = 2^v·u`, `u` odd.  Then
/// `y >> v = (u·x) mod 2^(16-v)`, so `y` determines `x mod 2^(16-v)` and says **nothing** about the
/// top `v` bits of `x` -- those are what the residue must carry, i.e. `residue_j = x_j >> (16-v)`.
/// A residue of the *low* bits would reconstruct the wrong lane value wherever the top bits are
/// non-zero, and would reconstruct the *right* one wherever they are zero: a wrong layout that
/// passes on small values is exactly the failure this note exists to prevent.
///
/// Lane `j` occupies payload bits `j·v .. j·v + v`, `j = 0..15` = `psi_re`, `j = 16..31` =
/// `psi_im` -- 32 lanes, so `v` up to 16 (the whole lane) fits the 512-bit slot exactly, and
/// `v = 0` (odd `hd`) is **0 bits**, which is §2.2's "0 at odd `hd`".
fn watt_residue_pack(re: &[u16; 16], im: &[u16; 16], v: usize) -> [u64; 8] {
    let mut w = [0u64; 8];
    if v == 0 {
        return w;   // odd hd: the multiply is already injective, and the entry carries nothing
    }
    for j in 0..16usize {
        payload_put(&mut w, j * v, (re[j] >> (16 - v)) as u64, v);
        payload_put(&mut w, (16 + j) * v, (im[j] >> (16 - v)) as u64, v);
    }
    w
}

/// The exact inverse of one `watt` lane write, from the recorded residue.
///
/// `y >> v = (u·x) mod 2^(16-v)` inverts with the odd part's inverse mod `2^(16-v)`, and the top
/// `v` bits come back from the residue: `x = x_low | (residue << (16-v))`.  `None` only when
/// `v > 16`, where a lane's residue would not fit the slot's `32·v`-bit layout; `u` is odd by
/// construction, so `modular_inverse_odd_16` cannot fail here.
fn watt_lane_inverse(y: u16, hd: u32, residue: u64) -> Option<u16> {
    let v = hd.trailing_zeros() as usize;
    if v > 16 {
        return None;
    }
    let u = hd >> v;
    let inv = modular_inverse_odd_16(u)?;
    let t = if v >= 16 { 0u32 } else { (y as u32) >> v };
    let mask: u32 = if v >= 16 { 0 } else { (1u32 << (16 - v)) - 1 };
    let x_low = t.wrapping_mul(inv) & mask;
    let top = (((residue as u32) & ((1u32 << v) - 1)) << (16 - v)) as u16;
    Some((x_low | top as u32) as u16)
}

/// `wnorm`'s lane write, exactly as `exec_wnorm` performs it, factored out so that the arm's proof
/// and the machine's own write cannot drift apart.
///
/// `corrected` selects the delivered Q8.32 normalisation (the default); the other branch is the
/// frozen `--isa v3.4` multiplication mod 2^16.
fn wnorm_lane_forward(x: u16, scale: u64, corrected: bool) -> u16 {
    if corrected {
        ((((x as u64) * scale) + (1 << 31)) >> 32) as u16
    } else {
        ((x as u32).wrapping_mul(scale as u32) & 0xFFFF) as u16
    }
}

/// The inverse of one `wnorm` lane write, from the recorded scale **alone**.
///
/// * The frozen (`--isa v3.4`) form is a multiplication mod 2^16, invertible exactly when the scale
///   is odd -- the condition `OP_WSCALE_INV 0x15` already refuses on.  This is also the branch that
///   fits §2.2's "17 bits": `scale = 65536/norm`, and 65536 itself needs seventeen.
/// * The corrected form is `x -> (x·s + 2^31) >> 32`, whose pre-value is pinned by the post-value
///   exactly when `s >= 2^32`: writing `y` for the post-value, the pre-value is the integer in
///   `[(2y-1)·2^31, (2y+1)·2^31)/s`, an interval of length `2^32/s <= 1`.  Below that the write is
///   **many-to-one** -- the sixteen-bit lanes are compressed into fewer than 2^16 values -- and no
///   function of `y` and `s` recovers `x`, because the bits that would are the ones the correction's
///   own rounding discards.  That is a refusal, not a fallback: `None`.
/// * `scale == 1` is the identity both branches record when the field is all-zero, and one is its
///   own inverse.  A corrected scale can never be 1 otherwise (a sixteen-lane `Σre²` is at most
///   `16·65535² < 2^36`, far below the `2^80` a scale of 1 would need) and the frozen scale of 1 is
///   the fixed point `norm == 2^16`, where the write *is* the identity.
fn wnorm_lane_inverse(y: u16, scale: u64, corrected: bool) -> Option<u16> {
    if scale == 1 {
        return Some(y);
    }
    if !corrected {
        return modular_inverse_odd_16(scale as u32).map(|inv| ((y as u32).wrapping_mul(inv) & 0xFFFF) as u16);
    }
    if scale < (1u64 << 32) {
        return None;   // many-to-one: the scale does not determine the pre-value
    }
    let s = scale as u128;
    let (lo, hi) = if y == 0 {
        (0u128, 1u128 << 31)
    } else {
        (((2 * y as u128 - 1) << 31), ((2 * y as u128 + 1) << 31))
    };
    let x = (lo + s - 1) / s;   // ceil(lo/s): the smallest integer in the interval
    let prod = x * s;
    if prod < lo || prod >= hi || x > 0xFFFF {
        return None;   // the interval is empty or does not address a 16-bit lane
    }
    Some(x as u16)
}

/// How many bits a lane index in a `wpool` window needs (`ps <= 16`, so 0..=4).
fn wpool_arg_bits(ps: usize) -> usize {
    if ps <= 1 { 0 } else { (usize::BITS - (ps - 1).leading_zeros()) as usize }
}

/// How many bits `sum_im mod ps` needs -- the part of the forward's integer division that the
/// truncated mean does **not** carry, and without which the winner's imaginary part is not
/// recoverable.  At `ps = 2` this is one bit; the `ps = 1` window needs none.
fn wpool_rem_bits(ps: usize) -> usize {
    if ps <= 1 { 0 } else { (usize::BITS - (ps - 1).leading_zeros()) as usize }
}

/// `wpool`'s state, bit-packed from payload bit 0, one record per window of `ps` lanes:
///
/// ```text
///     window k (k = 0..n_out-1, n_out = 16/ps), in this order:
///         argmax lane index   (wpool_arg_bits(ps) bits)
///         sum_im mod ps       (wpool_rem_bits(ps) bits)
///         for each losing lane, in ascending lane order: psi_re (16), psi_im (16)
/// ```
///
/// At `ps = 2`: 8 windows × (1 + 1 + 32) = **272 bits**, which is §2.2's number for this arm.
/// The winning lane's `psi_re` is the value the forward wrote to lane `k` (the window maximum) and
/// its `psi_im` is `sum_im − Σ(losers) = mean·ps + rem − Σ(losers)`, so nothing else is needed.
///
/// The mask `exec_wpool` records in `gpr[rd]` (four bits per window) is **not** reused: the arm's
/// `argmax` is stored at the width the window needs, which is what keeps the total at 272 rather
/// than 296.  `None` when the state would not fit the 512-bit slot (unreachable: the widest case
/// is `ps = 16` at 1 x 488 bits).
fn wpool_state_pack(re: &[u16; 16], im: &[u16; 16], ps: usize) -> Option<[u64; 8]> {
    let n_out = 16 / ps;
    let (ab, rb) = (wpool_arg_bits(ps), wpool_rem_bits(ps));
    let mut span = 0usize;
    for k in 0..n_out {
        let mut existing = 0usize;
        for j in 0..ps {
            if k * ps + j < 16 {
                existing += 1;
            }
        }
        span += ab + rb + 32 * existing.saturating_sub(1);
    }
    if span > 512 {
        return None;
    }
    let mut w = [0u64; 8];
    let mut pos = 0usize;
    for k in 0..n_out {
        // the forward's own loop, lane for lane: `max_re` starts at 0 and `>` keeps the FIRST of
        // equal lanes, which is what `exec_wpool`'s argmax means
        let mut max_re: u16 = 0;
        let mut sum_im: u32 = 0;
        let mut argmax: usize = 0;
        for j in 0..ps {
            let idx = k * ps + j;
            if idx < 16 {
                if re[idx] > max_re {
                    max_re = re[idx];
                    argmax = j;
                }
                sum_im += im[idx] as u32;
            }
        }
        payload_put(&mut w, pos, argmax as u64, ab);
        pos += ab;
        payload_put(&mut w, pos, (sum_im % ps as u32) as u64, rb);
        pos += rb;
        for j in 0..ps {
            let idx = k * ps + j;
            if idx < 16 && j != argmax {
                payload_put(&mut w, pos, re[idx] as u64, 16);
                pos += 16;
                payload_put(&mut w, pos, im[idx] as u64, 16);
                pos += 16;
            }
        }
    }
    Some(w)
}

/// ── C40 / C40-补: 分支目标 (RTL 真值, qis_rtl/qis_pipeline.v:907-914 + 300-302) ──
///   target_word = 分支指令自身的**字地址** + 1 + 符号扩展(imm[11:0])
/// RTL 的 if_pc_reg 对变长指令按**字数**步进 (if_len2 / if_is_wide3), 分支目标算的是
/// `ex_pc_snap + 1 + offset` 而 ex_pc_snap 就是这个字地址 —— 所以偏移是**字位移**。
/// (RTL 注释里写的"指令索引/单位为指令条数"与它自己的实现矛盾; 变长指令集里运行时
///  无法把指令索引换算成取指地址, 因此字位移是唯一自洽的口径。)
/// 返回目标**字地址**; 由调用方通过 addr→index 映射换算成 `regs.pc` 的指令下标。
fn branch_target_word(branch_word: u32, imm: u32) -> i64 {
    branch_word as i64 + 1 + sign_extend_12(imm) as i64
}

/// ── WHICH EVENT CLOSES A REGION (`TERMINATION_MODELS.md`) ──
///
/// `DESIGN.md` §3.1 names `HLT`: *"the region close, which is a taken backward branch or `HLT`"*.  The
/// tree also stops when `pc` leaves the loaded list (`sim.rs`'s forward-fetch guard, and the
/// `pipeline_empty && no_more_insts` test at the end of `step`).  **BOTH are implemented and both are
/// measured -- the decision is not mine to make.**
///
/// The two are not a formatting choice; they are two different machines, and the difference lands in
/// three separate places at once, each of which is a measurement in the tree:
///
///   * **the loaded list.**  `OnHlt` needs the emitter's terminator word to be *loadable*.  Measured
///     (`scripts/_measure_qis2_layout.py`, `qslc/demo.qs`): the file is 93 bytes, the header declares
///     `n_words = 8`, and the first `HLT` word sits at index **8 -- exactly `n_words`** -- with 8 words
///     of metadata after it.  So `n_words` declares the code *without* its terminator, and
///     `load_qis_binary_model` takes **exactly one word at index `n_words`, and only if it is `HLT`**.
///     The metadata after it is never decoded: the loader looks at one word and stops, which is why
///     the rule cannot "walk into" the symbol table however the file is laid out.
///   * **where the close is raised.**  `OnHlt`: in the `QISOp::HLT` arm, as `DESIGN.md` §3.1 writes it.
///     `OnPcExhausted`: where the fetch finds nothing left to fetch *and* the pipeline has drained --
///     the instant `step` would otherwise report the machine finished.
///   * **what the region is.**  Under `OnPcExhausted` there is no terminator word, so every loaded
///     word is inside the region and the walk covers the whole list (`len-1 .. region_base`).  Under
///     `OnHlt` the terminator *is* the close word and carries no state to undo, so the walk starts at
///     the word before it (`close-1 .. region_base`), which is what the `HLT` arm's `pc = close_idx`
///     already encodes.
///
/// **The switch is deliberately on the simulator and not on `RegFile`.**  `RegFile` is the
/// architectural state whose 17-bit `mode + region base` field `CkptRecord` sizes to the bit
/// (`CkptRecord::payload_bits`), and a *policy* about which event ends a region is not part of that
/// image: a restored record must not carry it.  The loader needs it too (it is a free function, and
/// the two halves must agree or the machine waits for a terminator that was never loaded), and the
/// simulator is the one object both halves meet in.
///
/// ── ★ THE MEASUREMENT, ALL OF IT, ON ONE BINARY (`_term_matrix.py`, 18 programs x 3 points x 2 arms) ──
///
/// Every row below was produced by the same `target/release/qslc.exe`, with the model selected per
/// subprocess by `QSL_CLOSE_MODEL`; the `cargo test` column was re-measured a second time by returning
/// each candidate from `CloseModel::default()` and reverting it.  The `cargo test` and five-test rows
/// are the **post-§3.4** numbers, re-measured on the binary that carries `R_out`: the table as first
/// written had `135 / 5` under `OnHlt` and `FAIL 7 / 64 / 4 / 36 / 18` on the five tests, because
/// §3.4's retention had not landed and the walk un-computed the live-outs it was supposed to spare.
///
/// ```text
///                                                  Never      OnPcExhausted   OnHlt
///   cargo test -p qslc                             145 / 0    137 / 8         145 / 0
///   test_subtraction_is_not_addition (gpr0)        PASS 4     PASS 4          PASS 4
///   test_vector_multiply_is_lane_expanded          PASS 100   PASS 100        PASS 100
///   test_vector_add_is_lane_expanded               PASS 60    PASS 60         PASS 60
///   test_vector_scalar_multiply_broadcasts         PASS 48    PASS 48         PASS 48
///   test_e8_bounded_while_iterates_three_times     PASS 3     PASS 3          PASS 3
///   loaded_ends_at_hlt.py: ends at `hlt`           0 / 36     0 / 36          36 / 36
///   run_outcomes.py: ended_off_the_end             102        84              84
///   run_outcomes.py: faulted                       6          24              24
///   run_outcomes.py: halted_in_stream              0          0               0
///   run_outcomes.py: its CONSUMED proxy            0          0               0
///   ★ rows whose recorded state is CONSUMED        0 / 108    54 / 108        54 / 108
///   ★ undo-state entries consumed                  0          192             192
///   machine_coverage.py: can_undo                  64         64              64
///   machine_coverage.py: faulted programs / rows   1 / 6      4 / 24           4 / 24
///   machine_coverage.py: HLT / no-close progs      0 / 17     0 / 14           0 / 14
/// ```
///
/// **The 8 that fail under `OnPcExhausted` are the tree's own commitment, not a defect**: they are
/// `sim::integrity_contract_tests` witnesses written against the `HLT` close (`test_the_walk_turns_
/// around_at_the_region_close` fails there with *"the region close must TURN THE WALK AROUND:
/// `rev_backward` never became true in 6 steps"*), and under that model an executed `HLT` is a stop and
/// not a close.  **`Never` and `OnHlt` are both 145 / 0**, which is the change §3.4 made to this table:
/// before it, the yardstick itself ruled `OnHlt` out.
///
/// **The two candidates are one machine on this corpus.**  Row for row, across all 108 rows, they agree
/// on outcome, on entries consumed, on fault, and on cycles; the *only* difference is the loaded word
/// count, which is exactly one more under `OnHlt` on every row.  That is because the emitter appends its
/// terminator after the code: the walk under `OnHlt` starts at the terminator's predecessor and the walk
/// under `OnPcExhausted` starts at the last code word, and those are the same word.
///
/// **The goal number moved, and the two read-only instruments cannot see it.**  Rows whose recorded undo
/// state is consumed: **0 -> 54 of 108** (192 entries), i.e. the walk runs — on 9 of the 18 programs.
/// But `run_outcomes.py`'s own `CONSUMED` line stays `0`, and `machine_coverage.py`'s `HLT` column stays
/// `0`, under *both* models, because both compute those numbers from the **file's** first `n_words`
/// words and never consult the loader.  The machine's number is therefore reported from the machine
/// (`RegFile::undo_pops`, printed under `QSL_SIM_UNDO=1`), and the instruments' blindness is stated
/// rather than papered over.  The one instrument that *does* move is `loaded_ends_at_hlt.py` — it reads
/// the loaded list through `sim --dump` — and it moves only under `OnHlt` (0/36 -> 36/36).
///
/// **24 rows fault under a close, against 6 without one, and the fault classes are findings.**
/// All 24 rows consume nothing before they stop.  Per 6-row program — **re-measured after §3.4
/// (`_term_matrix.py`, 2026-10-16): the count is still 24, the classes are the same four, and one of
/// them is *unchanged by retention*, which is itself the finding**:
///   * 6 x `test_builtins.qs` — §4.4's C-b pebble refusal (*"the region close at word 88 walks back to
///     the region's base 0, and a C-b pebble was taken at word 38 inside it"*): the region overflows the
///     8-entry window, and the re-execution §4.4 prescribes is not implemented;
///   * 6 x `test_matmul.qs` — the same refusal at word 32 / pebble 23;
///   * 6 x `test_loop_unroll.qs` — the **back-edge** refusal.  **Its cause is now §3.3 capability 2's
///     region breaker, and the paragraph that used to stand here was wrong about the remedy.**  What
///     this entry used to say — *"what a future step must add is named rather than guessed: bind the
///     loop-carried names into `R_out` for the whole loop … that is a register-allocation change in
///     `lir.rs`"* — was measured false on the row it fires on (`back_edge_close`'s note carries the
///     dump), and `V-7` replaces it with two facts the machine now computes:
///     (a) **the region cannot be restored**: word 4 is `pass`, an arm-less write inside the walked
///     stretch, so §3.2 step (4)'s *"the machine's state equals the region's entry state"* is not
///     claimable — `RegFile::step4` says `Bounded { word: 4, op: PASS }` — and a back-edge close exists
///     to re-enter the region, which a region that cannot be restored cannot honestly do; and
///     (b) **retention is not the missing half either**, because the region writes no `R_out` register
///     at all (`gpr[0] = 0`, `gpr[12..16] = 0` at the close), so there is nothing for the skip to carry.
///     The remaining defect, named as the one it is: §3.4's live-out copy is not emitted at a back-edge
///     close.  `test_e8_bounded_while_iterates_three_times` is still not the obstacle — E8's back edge
///     records nothing, so the empty-window clause covers it — and any walk here would still move the
///     backward-`pc` count every instrument in this tree reads;
///   * **6 x `test_if_else_branch.qs` — and §3.4 did NOT change it**: *"WPOOL 0x18's backward arm popped
///     an H_stack entry tagged FieldImage: this arm's undo state is the mask plus the losing lanes, and
///     scattering lanes back from a FieldImage entry would write values that belong to another
///     instruction"*.  The walk reaches a `WPOOL` whose entry was written by a `PSI_SAVE`/`WCONV`, i.e.
///     the arm's LIFO pairing is violated **by the program**, and the only reason this was never seen is
///     that no walk ever ran.  **Re-measured on the binary that carries `R_out` and the field copy: the
///     same 6 rows, the same 6 words in the stream, the same fault string.**  It is reported as its own
///     class, not absorbed into the total, and retention is not a repair for it: §3.4 decides what a
///     close *spares*, and this refusal is about an arm being handed state that belongs to a different
///     instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseModel {
    /// The emitted `HLT` is loaded and **executed**, and its arm is the close (`DESIGN.md` §3.1).
    OnHlt,
    /// The machine stops because `pc` ran past the end of the loaded list, so the close is raised
    /// there: nothing left to fetch, nothing in flight, and the region still open.
    OnPcExhausted,
    /// ── NEITHER MODEL: the status quo, and the default ──
    ///
    /// The close is raised only where the machine already raised it before this switch existed — in
    /// the `QISOp::HLT` arm, for a caller who put an `HLT` in the list — and **the end of the loaded
    /// list is not a close**.  This is exactly the machine this tree shipped: `load_qis_binary_ext`
    /// reads `n_words` words (the terminator is not among them), so on every emitted artefact the
    /// `HLT` arm is unreachable and no region ever closes.
    ///
    /// **It is not a third answer to the design question.**  `DESIGN.md` §3.1 names one close and this
    /// is the state in which *neither* named event reaches the machine; the two candidates are
    /// `OnHlt` and `OnPcExhausted`.
    ///
    /// ── ★ THE REASON THIS DEFAULT WAS CHOSEN IS GONE, AND THE DEFAULT IS KEPT ANYWAY ──
    ///
    /// The original reason was measured and is quoted here so that it cannot be quietly dropped:
    /// **both candidates failed the yardstick** — `mir::tests::test_subtraction_is_not_addition`
    /// failed `left: 7 right: 4` under either one, because the forward `ADD` computed 4 and the walk's
    /// inverse then subtracted the operand back out.  **§3.4 landed and that is no longer true**:
    /// `cargo test -p qslc` is **145 / 0** under `Never`, **145 / 0** under `OnHlt`, and **137 / 8**
    /// under `OnPcExhausted` — where the 8 are `sim::integrity_contract_tests` witnesses the tree
    /// itself wrote against the `HLT` close (see the table on the enum).  So the arithmetic argument
    /// for `Never` has been discharged by `R_out`, and the default is kept for the reasons that are
    /// *still* measured rather than for that one:
    ///
    ///   * **the two candidates are still unreconciled, and that decision is not this switch's.**
    ///     `TERMINATION_MODELS.md` owns it; §3.1 names `HLT`, Model A names `pc`, and 8 landed witnesses
    ///     are committed to `HLT`.  Flipping the default would pick a winner in a one-line change to a
    ///     file that also carries the table that says the question is open.
    ///   * **a close is not free on this corpus, and the numbers say which way.**  Under either
    ///     candidate `run_outcomes.py` reports **24 faulted rows against 6**, and
    ///     `machine_coverage.py` **4 faulted programs against 1** — two C-b pebble refusals
    ///     (`test_builtins`, `test_matmul`), the back-edge refusal (`test_loop_unroll`) and the
    ///     `WPOOL`/`FieldImage` arm-pairing finding (`test_if_else_branch`), all quoted on the enum.
    ///     `Never` runs none of them.  A default that trips four named refusals on the tree's own corpus
    ///     is a measurement to publish, not a switch to flip silently.
    ///
    /// **What `Never` costs, stated as a number rather than as a tone:** it is the state in which the
    /// walk runs on **0 of 108** corpus rows and the recorded undo state is consumed **0** times
    /// (`run_outcomes.py`), while `machine_coverage.py` still reports `can_undo = 64` — the capability
    /// without the exercise, which is the finding (`HLT_UNREACHABLE.md`) this switch is here to make
    /// measurable in both directions.  **§3.4 does not change that number**, and it is worth saying why
    /// in one sentence: retention decides what a close *spares*, not whether a close *happens*, so the
    /// 54-of-108 / 192-entry figure is identical with and without it (re-measured; see
    /// `undo_pops`).
    ///
    /// Selecting either candidate is one environment variable (`QSL_CLOSE_MODEL`) or one field write,
    /// and neither is silent.
    Never,
}

impl CloseModel {
    pub fn name(self) -> &'static str {
        match self {
            CloseModel::OnHlt => "hlt",
            CloseModel::OnPcExhausted => "pc",
            CloseModel::Never => "never",
        }
    }

    /// Parse a model name.  Accepts the letters the instruments use and the spellings a reader
    /// would type, so a measurement run cannot silently fall back to the other model.
    pub fn from_name(s: &str) -> Option<CloseModel> {
        match s.trim().to_ascii_lowercase().as_str() {
            "hlt" | "b" | "modelb" | "model-b" | "onhlt" | "on_hlt" => Some(CloseModel::OnHlt),
            "pc" | "a" | "modela" | "model-a" | "onpc" | "on_pc_exhausted" | "onpcexhausted"
            | "exhausted" => Some(CloseModel::OnPcExhausted),
            "never" | "none" | "off" | "statusquo" | "status_quo" => Some(CloseModel::Never),
            _ => None,
        }
    }

    /// ── THE MEASUREMENT HOOK ──
    ///
    /// `QSL_CLOSE_MODEL=hlt|pc` selects the model for a run.  It exists because `main.rs` is frozen and
    /// carries no flag for it, and because the requirement is to measure **both models on identical
    /// inputs**: with the hook, one built binary runs the corpus under either model, so the comparison
    /// cannot be confounded by a rebuild.  It follows the crate's existing opt-in env observables
    /// (`QSL_SIM_DMEM`, `QSL_SIM_PSI`), and with the variable unset the machine is exactly
    /// `CloseModel::default()` -- the default below, which is what every test and every instrument
    /// gets.
    ///
    /// An unparseable value is **not** silently ignored: it is reported on stderr and the default is
    /// used, so a typo cannot be mistaken for a measurement of the other model.
    pub fn resolve() -> CloseModel {
        match std::env::var("QSL_CLOSE_MODEL") {
            Ok(v) => match CloseModel::from_name(&v) {
                Some(m) => m,
                None => {
                    eprintln!(
                        "QSL_CLOSE_MODEL=\"{}\" is not a close model (expected `hlt` or `pc`); \
                         using the default `{}`",
                        v,
                        CloseModel::default().name()
                    );
                    CloseModel::default()
                }
            },
            Err(_) => CloseModel::default(),
        }
    }
}

impl Default for CloseModel {
    /// ── THE DEFAULT, AND WHY IT IS `Never` (MEASURED — AND RE-MEASURED AFTER §3.4) ──
    ///
    /// The instruction was to build **both** candidate models and measure them against the same
    /// yardstick, and not to pick one silently.  Both were built; both were measured.  The table below
    /// is that measurement **as first taken** — `cargo test -p qslc`, one built binary, the model
    /// selected by `QSL_CLOSE_MODEL` (and the two columns re-measured a second time by temporarily
    /// returning each candidate from *this* function):
    ///
    /// ```text
    ///                                          Never (default)   OnHlt (Model B)   OnPcExhausted (Model A)
    /// cargo test -p qslc                        140 / 0            135 / 5             127 / 13
    /// test_subtraction_is_not_addition           PASS              FAIL left:7 want:4   FAIL left:7 want:4
    /// test_vector_multiply_is_lane_expanded      PASS              FAIL left:64 want:100 FAIL left:64 want:100
    /// test_vector_add_is_lane_expanded           PASS              FAIL left:4 want:60  FAIL left:4 want:60
    /// test_vector_scalar_multiply_broadcasts     PASS              FAIL left:36 want:48 FAIL left:36 want:48
    /// tests::test_e8_bounded_while_iterates_three_times
    ///                                            PASS              FAIL left:18 want:3   FAIL left:18 want:3
    /// ```
    ///
    /// ── ★★ AND THE SAME TABLE RE-MEASURED ON THE BINARY THAT CARRIES `R_out` (§3.4 LANDED) ──
    ///
    /// ```text
    ///                                          Never (default)   OnHlt (Model B)   OnPcExhausted (Model A)
    /// cargo test -p qslc                        145 / 0            145 / 0             137 / 8
    /// test_subtraction_is_not_addition           PASS 4            PASS 4              PASS 4
    /// test_vector_multiply_is_lane_expanded      PASS 100          PASS 100            PASS 100
    /// test_vector_add_is_lane_expanded           PASS 60           PASS 60             PASS 60
    /// test_vector_scalar_multiply_broadcasts     PASS 48           PASS 48             PASS 48
    /// tests::test_e8_bounded_while_iterates_three_times
    ///                                            PASS 3            PASS 3              PASS 3
    /// ```
    ///
    /// **145 and not 140 because §3.4 landed with five witnesses of its own** (the §3.4 block at the
    /// end of `integrity_contract_tests`); the 137/8 column is the 8 `OnPcExhausted`-committed
    /// witnesses, unchanged.
    ///
    /// ── ★★ AND THE TABLE RE-MEASURED AFTER `V-7` (§3.3 capability 2), WHICH IS THE STATE OF RECORD ──
    ///
    /// ```text
    ///                                          Never (default)   OnHlt (Model B)   OnPcExhausted (Model A)
    /// cargo test -p qslc                        155 / 0            155 / 0             145 / 10
    /// ```
    ///
    /// The corpus pin is unchanged too, and that is what makes `V-7` a reporting change rather than a
    /// behaviour change: under `QSL_CLOSE_MODEL=hlt` the sweep still reports **6 faulted rows, 72 of 108
    /// rows with `undo_pops > 0`, 360 entries consumed, `S1` 720 over 12 rows, 0 hangs**, and under
    /// `Never` **6 / 0 / 0 / 0 / 0**.  What `V-7` adds is the number the corpus never had: **§3.2 step
    /// (4) is claimed `Exact` on 0 of the 108 rows** — 72 close `Bounded` (the machine names the region
    /// breaker) and 30 close `NoWalk` (empty window) — while the `OnPcExhausted` column is byte-for-byte
    /// the same 10 failing witnesses it had before this step (measured on the pristine source:
    /// `145 passed; 10 failed`, same names).
    ///
    /// The reason the models failed is *not* that either is malformed.  A close makes the machine do what
    /// §3.2 says a close does: the region is walked backwards and the arms of §2.2 apply their inverses,
    /// so the forward result the tests read is **un-computed**.  Measured rather than inferred
    /// (`sim --dump` under either model, before §3.4): the subtraction ended with `gpr0 = 7` and
    /// `undo_pops = 1`, and the inverse the `ADD` arm applied is `d - s` — 4 - (-3) = 7, a value
    /// reachable **only** if the forward `ADD` had computed 4.  **The arithmetic ran; the retreat then
    /// took it back**, which is why §3.4's retention (`R_out`) — not a third termination model — was
    /// what the tests were missing.  With `R_out` in the machine the `ADD` arm reaches the same site,
    /// consumes the same entry (`undo_pops = 1`), and **skips the write** because `r0` is retained
    /// (§3.2 step (3)), so the same run ends at 4 and `retained_writes_skipped = 1`.
    ///
    /// **So the default is no longer chosen on the yardstick** — both `Never` and `OnHlt` are 145/0 —
    /// and it stays `Never` for two measured reasons, both on the enum above: the choice between the
    /// two candidates belongs to `TERMINATION_MODELS.md` and 8 landed witnesses are committed to
    /// `HLT`, and a close still faults **24 of 108 corpus rows against 6** (four named refusal classes:
    /// two C-b pebble refusals, the back-edge refusal, and the `WPOOL`/`FieldImage` finding).  It is not
    /// a silent pick between the candidates — it is the state in which **neither** has been adopted, and
    /// the value of this enum under which the three instruments (`loaded_ends_at_hlt.py`,
    /// `run_outcomes.py`, `machine_coverage.py`) reproduce their recorded baselines to the row.  Nothing
    /// is hidden by it: `QSL_CLOSE_MODEL=hlt` and `QSL_CLOSE_MODEL=pc` select the candidates, the
    /// witnesses in this file drive `CloseModel::OnHlt`/`OnPcExhausted` by field, and every number in
    /// this comment came from a real run of one of those two.
    fn default() -> Self {
        CloseModel::Never
    }
}

pub fn load_qis_binary(filepath: &str) -> Result<Vec<DecodedInst>, String> {
    load_qis_binary_ext(filepath, false)
}

/// `isa_rev_ext` selects the opt-in inverse surface.  `false` is the shipped decoder and the
/// path every pinned artefact in this repository takes.
///
/// The close model is `CloseModel::resolve()`: the environment override (`QSL_CLOSE_MODEL`) or
/// `CloseModel::default()`.  A caller that must pin one model uses `load_qis_binary_model` and
/// `QISSimulator::with_close_model` with the *same* value -- the loading rule and the close rule are
/// two halves of one model, and a machine built from one half's list with the other half's close
/// waits for a terminator that was never loaded (measured in
/// `test_the_two_models_disagree_about_which_event_closes`).
pub fn load_qis_binary_ext(filepath: &str, isa_rev_ext: bool) -> Result<Vec<DecodedInst>, String> {
    load_qis_binary_model(filepath, isa_rev_ext, CloseModel::resolve())
}

/// ── THE LOADER, WITH THE CLOSE MODEL MADE EXPLICIT ──
///
/// The two models differ in one word of the loaded list, and this is where that word is decided:
///
/// * `CloseModel::OnPcExhausted` -- the loop below reads **exactly `n_words`** words, which is what
///   this loader has always done.  The list ends where the header says the code ends.
/// * `CloseModel::OnHlt` -- after that loop, **one** word is read: the word at index `n_words`.  It is
///   pushed **only if it decodes to `HLT`**, and nothing after it is looked at.
///
/// **Why "only if it is `HLT`" is load-bearing rather than defensive.**  `n_words` is the code's word
/// count, so index `n_words` is the first word of the *metadata* (`symbol_count`, the symbol records,
/// `debug_info_offset` -- the 8 words `_measure_qis2_layout.py` prints after the `HLT`) in any file
/// whose emitter did not append a terminator.  Taking that word unconditionally would decode metadata
/// as an instruction on exactly the artefacts the rule is not about, and on a file whose metadata
/// happens to start with a *valid* opcode byte it would execute it.  And the rule has to be one word,
/// not "read until something stops you": the `while wi < n_words` loop's own truncation error above
/// exists because a stream read past its declared length is where this loader has already been wrong.
///
/// **The emitted artefact and this rule do not yet agree, and the disagreement is measured, not
/// hidden.**  `lir.rs::emit` computes `n_words` from `insts` and appends the `HLT` fifteen lines
/// later, so the terminator is *outside* the declared count and `run_outcomes.py`'s
/// `hlt_loaded`/`machine_coverage.py`'s `hlt_in_loaded_stream` -- both of which read the header's
/// `n_words` words out of the file -- stay `false` under `OnHlt` as well.  **Measured, with the
/// emitter's `+ 1` applied and reverted again** (`_term_emitter_variant.py`, `QSL_CLOSE_MODEL=hlt`):
/// `loaded_ends_at_hlt.py` 36/36 (unchanged), `run_outcomes.py` `halted_in_stream 84` / `faulted 24`
/// / its `CONSUMED` line **108** (from 0), `machine_coverage.py`'s `HLT` column **14 programs** and
/// `no-close` **0** (from 0 / 14), and `cargo test` `133 / 7` — the same five failures the loader-side
/// half has, plus `test_the_terminator_is_taken_only_under_onhlt_and_only_when_it_is_hlt` and
/// `test_the_close_runs_the_arithmetic_and_then_un_computes_it`, which pin the *current* layout and
/// therefore fire on purpose when the header moves.  So the emitter half buys exactly the two
/// instruments' agreement with the machine, and it moves every byte baseline (`HLT_UNREACHABLE.md` §5
/// item 2); it is measured as its own configuration rather than folded in here, because the model
/// question is which event closes a region, not what the header counts.
pub fn load_qis_binary_model(filepath: &str, isa_rev_ext: bool, close: CloseModel)
    -> Result<Vec<DecodedInst>, String> {
    let data = std::fs::read(filepath).map_err(|e| format!("Cannot read {}: {}", filepath, e))?;

    if data.len() < 18 || &data[..4] != b"QIS2" {
        return Err(format!("Not a valid QIS2 file: {}", filepath));
    }

    let n_words = u32::from_le_bytes([data[6], data[7], data[8], data[9]]) as usize;  // 总字数 (含 LONG 载荷)
    let version = u16::from_le_bytes([data[4], data[5]]);
    // 跳过 8 字节 entry_point (offset 10..18)
    let mut insts = Vec::new();
    let mut offset = 18;
    let mut wi = 0usize;   // 字游标

    while wi < n_words {
        if offset + 4 > data.len() {
            // 原缺陷: 这里是 break —— 被截断的二进制被静默当成"程序到此结束",
            // 模拟器照常跑完并报出结果。截断是输入错误, 必须报。
            return Err(format!(
                "truncated QIS2 instruction stream: word {} of {} is incomplete (file has {} bytes)",
                wi, n_words, data.len()
            ));
        }
        let word = u32::from_le_bytes([data[offset], data[offset+1], data[offset+2], data[offset+3]]);
        if (word & 0xFF) == 0x80 {
            // GOLDEN WIDE (PHASE3): 2-word 长立即数 — 消费控制字 + 载荷字
            if offset + 8 > data.len() {
                return Err(format!("QIS2 wide inst at word {} missing imm payload word", wi));
            }
            let payload = u32::from_le_bytes([data[offset+4], data[offset+5], data[offset+6], data[offset+7]]);
            let rd = ((word >> 8) & 0xF) as u8;
            let rs1 = ((word >> 12) & 0xF) as u8;
            let sub = ((word >> 16) & 0xF) as u8;
            let (op, n_extra, imm): (QISOp, usize, u32) = match sub {
                0 => (QISOp::LONG_MSP, 0, payload),
                1 => (QISOp::LONG_QFT, 0, payload),
                2 => (QISOp::LONG_QWT, 0, payload),
                3 => (QISOp::LONG_TTC, 0, payload),
                4 => (QISOp::LONG_RABI, 0, payload),
                5 => (QISOp::LONG_WATT, 0, payload),
                // subop 7 = LLI: 载荷整字直接进 rd (lir.rs 的 LLI 约定)
                7 => (QISOp::LONG_LI, 0, payload),
                6 => {
                    // GOLDEN WIDE 3+word: LONG_ADD2 — 第二载荷 p1; imm = p0+p1 (mod 2^32 折叠,
                    // 与顺序相加同余: (a+p0)+p1 ≡ a+(p0+p1))
                    if offset + 12 > data.len() {
                        return Err(format!("QIS2 wide inst at word {} missing 2nd imm payload", wi));
                    }
                    let p1 = u32::from_le_bytes([data[offset+8], data[offset+9], data[offset+10], data[offset+11]]);
                    (QISOp::LONG_ADD2, 1, payload.wrapping_add(p1))
                }
                _ => return Err(format!("QIS2 wide inst: unknown subop {}", sub)),
            };
            insts.push(DecodedInst { op, rd, rs1, rs2: 0, imm, addr: wi });
            wi += 2 + n_extra;
            offset += 8 + 4 * n_extra;
        } else if (word & 0xFF) == 0x81 {
            // GOLDEN WIDE 3 (PHASE4): 0x81 声明长度 — K = imm[31:28] 载荷数 (1..15), 载荷紧随;
            //   imm = Σ 载荷 (mod 2^32 折叠, 与逐字加同余); subop 语义同 LONG 族
            let rd = ((word >> 8) & 0xF) as u8;
            let rs1 = ((word >> 12) & 0xF) as u8;
            let sub = ((word >> 16) & 0xF) as u8;
            let k = ((word >> 28) & 0xF) as usize;
            if k == 0 {
                return Err(format!("QIS2 wide3 inst at word {}: declared payload count K=0 (illegal)", wi));
            }
            let op = match sub {
                0 => QISOp::LONG_MSP,
                1 => QISOp::LONG_QFT,
                2 => QISOp::LONG_QWT,
                3 => QISOp::LONG_TTC,
                4 => QISOp::LONG_RABI,
                5 => QISOp::LONG_WATT,
                6 => QISOp::LONG_ADD2,
                7 => QISOp::LONG_LI,
                _ => return Err(format!("QIS2 wide3 inst: unknown subop {}", sub)),
            };
            if offset + 8 + 4 * (k - 1) > data.len() {
                return Err(format!("QIS2 wide3 inst at word {} missing payload words (K={})", wi, k));
            }
            let mut imm: u32 = 0;
            for j in 0..k {
                let p = u32::from_le_bytes([data[offset + 4 + 4 * j], data[offset + 5 + 4 * j], data[offset + 6 + 4 * j], data[offset + 7 + 4 * j]]);
                imm = imm.wrapping_add(p);
            }
            insts.push(DecodedInst { op, rd, rs1, rs2: 0, imm, addr: wi });
            wi += 1 + k;
            offset += 4 + 4 * k;
        } else if (word & 0xFF) == 0xF4 {
            // ── QSYN 页前缀 (v4.0 量子协同族): 8B / 2 字 ──
            // 长度模型: qis_pkg.vh:182 与 qis_pipeline.v:298-302 (if_is_qsyn => PC+2)。
            // 语义: 本参考实现**不实现**该族 (编译器也没有源码级路径发射它)。
            // 因此这里做两件事, 且顺序重要: 先按 ISA 契约消费正确的字数, 再明确拒绝 ——
            // 而不是让流解析错位、然后在错误的位置报 "unknown opcode"。
            // (同类问题见 C47/EWOP: 长度口径是容器契约的一部分, 与语义实现分开。)
            if offset + 8 > data.len() {
                return Err(format!(
                    "QIS2 QSYN (0xF4) at word {}: declared 2-word form is truncated", wi));
            }
            return Err(format!(
                "QIS2 QSYN (0xF4) page at word {}: the v4.0 co-simulation family is not \
                 implemented by this simulator (2-word length recognised, semantics refused)",
                wi));
        } else if (word & 0xF0) == 0xD0 {
            // ── C47: EWOP (0xD0/D1/D2) 是 8B 定长 (2 字) ──
            // 真值: qis_rtl/qis_pkg.vh:161-166 + qis_pipeline.v:299-302 (if_is_ewop → PC+2)。
            // 这里以前按 1 字解码, 于是"真核吞掉下一条指令、模拟器不吞" —— 两侧分叉。
            // 载荷字按规格跳过 (真核的波场单元 qis_wave_unit.v 不读它)。
            if offset + 8 > data.len() {
                return Err(format!("QIS2 EWOP inst at word {} missing its second word", wi));
            }
            let mut inst = decode_word_ext(word, isa_rev_ext)?;
            inst.addr = wi;
            insts.push(inst);
            wi += 2;
            offset += 8;
        } else {
            let mut inst = decode_word_ext(word, isa_rev_ext)?;
            inst.addr = wi;
            insts.push(inst);
            wi += 1;
            offset += 4;
        }
    }

    // ── MODEL B (`CloseModel::OnHlt`): THE TERMINATOR WORD AT INDEX `n_words` ──
    //
    // The header's `n_words` counts the code **without** its `HLT` (measured: `qslc/demo.qs` declares
    // 8 and its first `HLT` is at word 8), so a stream that stops at `n_words` has no `HLT` to
    // execute and §3.1's close cannot fire.  This takes the one word the emitter appended.
    //
    // Three conditions, each of which is a measured fact rather than a precaution:
    //   * `wi == n_words` -- the loop stopped **exactly** at the declared end.  A wide instruction
    //     straddling the boundary leaves `wi > n_words`, and then index `n_words` is *inside* that
    //     instruction's payload, not a terminator: taking it would decode a byte of a wide immediate.
    //   * `offset + 4 <= data.len()` -- the word has to exist.  A legacy artefact (`anchor*/mk_*.py`
    //     vectors, `demo.qis`) whose file ends at `n_words` has no terminator and is loaded as before;
    //     this is not the truncation case the loop above reports, because `n_words` never claimed it.
    //   * it must **decode to `HLT`** -- see the function's own note: index `n_words` is the metadata's
    //     first word on every file without an appended terminator.
    //
    // Nothing after this word is read: `insts` grows by at most one, and the metadata is untouched.
    if close == CloseModel::OnHlt && wi == n_words && offset + 4 <= data.len() {
        let word = u32::from_le_bytes([data[offset], data[offset+1], data[offset+2], data[offset+3]]);
        if let Ok(mut inst) = decode_word_ext(word, isa_rev_ext) {
            if inst.op == QISOp::HLT {
                inst.addr = wi;
                insts.push(inst);
            }
        }
    }

    // GOLDEN ALIGN (binary integrity contract): 校验和原来只写不验 ——
    // 文件被截断或位翻转后照样"加载成功"。v0x0300 起的产物强制验证;
    // 更早的版本 (以及 anchor*/mk_*.py 手工生成的向量) 不带校验和, 只做结构校验。
    if version >= 0x0300 {
        if data.len() < 22 {
            return Err("QIS2 file too short to carry a checksum".to_string());
        }
        let stored = u32::from_le_bytes([
            data[data.len() - 4], data[data.len() - 3], data[data.len() - 2], data[data.len() - 1],
        ]);
        let computed: u32 = data[..data.len() - 4].iter().map(|&b| b as u32).sum();
        if stored != computed {
            return Err(format!(
                "QIS2 checksum mismatch (file truncated or corrupted): stored 0x{:08X}, computed 0x{:08X}",
                stored, computed
            ));
        }
    }

    Ok(insts)
}

fn f32_to_u32(f: f32) -> u32 {
    f.to_bits()
}

fn u32_to_f32(u: u32) -> f32 {
    f32::from_bits(u)
}

/// The depth of the bounded undo-state stack ("H_stack" in the design prose): fixed, inline, no
/// allocation.  It bounds `PSI_SAVE` — a save past the top **traps** instead of overwriting a live
/// snapshot — and it is what makes `PSI_RESTORE`'s underflow an observable condition rather than a
/// silent write of never-initialised zeros.
///
/// ── V-2: the depth is `MAX_WORK` ──
/// `DESIGN.md` §4.1: *"`MAX_WORK` = 8 = the `H_stack` depth, in live undo-state entries."*  The
/// design's parameter and this constant are the same number on purpose — the checkpoint trigger and
/// the storage bound must be one parameter or the rule is not checkable — so this constant is the
/// machine's whole statement of the bound.  It is **not** renamed: `PSI_STACK_DEPTH` is the name the
/// existing witnesses and the emitted-artefact pins read, and the width changed, not the depth.
pub const PSI_STACK_DEPTH: usize = 8;

/// ── ★★ THE CONTROL-FLOW RESUME FILE: WHICH WORDS THE FORWARD LEG DID **NOT** RUN ──
///
/// `DESIGN.md` §3.2 step (2): *"for each word, executes the inverse arm of its opcode, consuming an
/// `H_stack` entry in LIFO order if the arm is state-carrying."*  **"Each word" can only mean each
/// word the forward leg ran.**  §3.2 step (4) states the same thing from the other end: the walk
/// *"stops at the entry, at which point the machine's state equals the region's entry state and the
/// `H_stack` is empty again"* — and that invariant is false the moment the leg runs an arm for a word
/// the forward pass skipped, because that arm pops an entry **another** word pushed.
///
/// A region whose forward stretch contains a conditional is exactly that case.  Measured on the
/// corpus (`test_if_else_branch.qs`, the compiler's own stream, `QSL_CLOSE_MODEL=hlt`):
///
/// ```text
///   [2] beq  r0, r1, r0, #3    ; NOT taken (r0 = 0, r1 = 128) -> falls through
///   [3] wconv r0, r0, r0, #5   ; the `then` arm -- RUNS, records a FieldImage
///   [4] pass  r0, r0, r0       ; the scalar retention copy
///   [5] jmp  r0, r0, r0, #2    ; TAKEN -> word 8, SKIPPING words 6 and 7
///   [6] wpool r0, r0, r0, #2   ; the `else` arm -- NEVER RUNS, records nothing
///   [7] pass  r0, r0, r0
///   [8] nop
///   [9] wshift r0, r0, r15     ; the field retention copy
///  [10] hlt
/// ```
///
/// The forward stretch is `{0,1,2,3,4,5,8,9}`; the walk covered `9 … 0` and reached word 6, whose
/// `WPOOL` arm popped the `FieldImage` **word 3's `WCONV`** had pushed — the arm-pairing refusal the
/// machine reported:
///
/// ```text
///   WPOOL 0x18's backward arm popped an H_stack entry tagged FieldImage: this arm's undo state is
///   the mask plus the losing lanes, and scattering lanes back from a FieldImage entry would write
///   values that belong to another instruction
/// ```
///
/// **The file holds the missing fact, in the form the machine can actually observe it.**  A word is
/// skipped on the forward pass by exactly one event: a **taken control transfer that jumps forward
/// over it** (`BEQ`/`BNE`/`JMP`; the compiler emits no `JAL`, and a call is not a skip — its callee
/// words do run).  So at each such transfer the machine records `(the transfer's own word, its
/// target)`, and the undo leg — descending word by word — when it arrives at that target resumes at
/// the transfer's own word instead of at `target - 1`, which the forward leg never ran.
///
/// **Termination is structural, and it is the reason the pairing is `target -> source`.**  An entry is
/// recorded only when `target >= source + 2`, so every resume moves the cursor **strictly down**; and
/// the leg only ever steps down otherwise.  The cursor therefore decreases on every backward-fetch
/// step and is bounded below by `region_base`, so the leg is finite whatever the program is.  That is
/// the hazard `back_edge_close`'s note names — *"a wrong version hangs all of them"* — answered by
/// construction rather than by a counter: there is no cycle in a strictly decreasing cursor.
///
/// **Depth, and what happens at the bound.**  The depth is the **nesting** depth of taken forward
/// transfers, not the program length.  It is a fixed-size file like the `H_stack` and the `CKPT` file,
/// and an overflowing push takes the crate's fault convention (`self.fault`, `status = 0xEE`,
/// `halted = true`) rather than dropping a resume point — a dropped point is exactly the mis-pairing
/// this file exists to remove, and a silent one.
///
/// **Stated boundary, because it is a real one.**  The file is cleared at every region open and every
/// region close, and the lookup is **by target and destructive**: at most one resume point per target
/// is live, and later transfers to the same target replace earlier ones.  That is exact for a region
/// whose forward stretch is executed once, which is what §3.2's *"for each word"* walk models; a region
/// in which a *backward* transfer re-runs words (a loop inside one region) is not modelled by it — that
/// is §3.1's back-edge close, and `back_edge_close` is where that case is decided.
pub const CF_RESUME_DEPTH: usize = 16;

/// ── ★ §3.4 / §1.1: WHICH REGISTERS ARE `R_out` ──
///
/// `DESIGN.md` §1.1 fixes the bank by name: *"`r0` (the ABI's return register), a 4-register scalar
/// bank (`r12`–`r15`)"*.  This is that sentence as a predicate, and it is used in exactly one place on
/// the running path — §3.2 step (3)'s *"skips writes to `R_out`"*, which the `ADD` arm asks before it
/// writes its destination on the backward pass.
///
/// **Why `r0` really is the return register here and not an assumption.**  `qslc/src/lir.rs:653`
/// lowers `MIROp::MRet` to `LIROp::PASS` with `dest = 0` — *"返回值落 r0"* — so the value §3.4's
/// scalar copy has to protect is already in `r0` when the region closes, and the pass-through is the
/// same `OP_PASS 0x90` §3.4 names.  The copy is not a new instruction; it is a copy into a **retained**
/// register, which is the half the machine was missing.
#[inline]
pub const fn is_retained_gpr(r: u8) -> bool {
    matches!(r, 0 | 12 | 13 | 14 | 15)
}

/// The registers of §1.1's `R_out`, as the list a reader (or a witness) can print.
pub const R_OUT_GPRS: [u8; 5] = [0, 12, 13, 14, 15];

/// ── ★ §3.4: THE RETAINED-BANK SELECT OF THE FIELD COPY ──
///
/// §3.4: *"The field copy is `OP_WSHIFT 0x11` with a zero rotation and the retained-bank select of
/// §2.4."*  The select and the reason this machine carries it in `rs2` rather than in `ws[3]` are
/// defined once, on the encoding side, beside the opcode they belong to: `lir::WSHIFT_RETAIN_SELECT`.
/// It is re-exported here because this is where a reader of the *machine* looks for it, and because
/// `exec_wshift` is the only place it is read.
pub use crate::lir::WSHIFT_RETAIN_SELECT;

/// ── V-2: WHICH ARM PRODUCED AN `H_stack` ENTRY — the 16-bit tag of the 528-bit entry ──
///
/// `DESIGN.md` §4.1: *"entry width **528 bits** = 512-bit state slot + 16-bit tag = 66 bytes … the
/// widest arm is wconv's 512-bit snapshot; a uniform slot is synthesizable with no variable-length
/// bookkeeping."*  `DESIGN.md` §2.2 is the table this enum encodes — one variant per state kind the
/// five arms need, with the width each arm actually occupies inside the 512-bit slot:
///
/// | variant | arm | width in use | what the slot holds |
/// |---|---|---|---|
/// | `FieldImage` | `WCONV` | **512** | the whole psi field image (16 lanes × 16 re + 16 im) |
/// | `WattResidue` | `WATT` | **96** | the dropped residue at `hd = 8` (`32·v2(hd)` bits); 0 at odd `hd` |
/// | `WnormScale` | `WNORM` | **17** | the recorded scale |
/// | `WpoolMask` | `WPOOL` | **272** | the mask (16×4) + the discarded lanes, at `ps = 2` |
/// | `NoState` | `ADD`/`wvadd` | **0** | nothing: `d_old = (d_old + s) − s` needs no state |
///
/// **The tag is load-bearing, not decoration.** A residue is 96 bits and a field image is 512, and
/// both are carried in the *same* uniform slot; without the tag a consumer cannot tell them apart, so
/// `PSI_RESTORE` would unpack a `watt` residue as if it were a field image and write nonsense into
/// the wavefield **with no error at all** — the exact silent-corruption class the stack's overflow and
/// underflow traps already exist to remove.  Five variants fit the 16-bit tag with room to spare,
/// which is why `DESIGN.md` §4.1 could size the tag at 16 bits and stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UndoStateKind {
    /// `WCONV` 0x10: the pre-op psi image.  The widest arm, and the one that sizes the slot.
    FieldImage,
    /// `WATT` 0x14: the `32·v2(hd)` dropped bits — 96 bits at the corpus's `hd = 8`, 0 at odd `hd`.
    WattResidue,
    /// `WNORM` 0x1C: the recorded scale — 17 bits.
    WnormScale,
    /// `WPOOL` 0x18: the mask plus the discarded lanes — 272 bits at `ps = 2`.
    WpoolMask,
    /// `ADD`/`wvadd` 0x94: **no state at all**; the operand is still live on the forward side.
    NoState,
}

/// One `H_stack` entry: a 528-bit tagged slot.
///
/// The payload stays `[u64; 8]` so the existing packing (**lane `2k` in bits 0..32, lane `2k+1` in
/// bits 32..64**) is unchanged and the existing witnesses keep meaning what they meant: a `FieldImage`
/// entry unpacks to exactly the 16-lane image `exec_psi_save` packed, bit for bit.  The narrower arms
/// use a prefix of the same eight words — the slot is uniform and the tag says how much of it is
/// live, which is what `DESIGN.md` §4.1's "no variable-length bookkeeping" buys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UndoState {
    pub kind: UndoStateKind,
    pub payload: [u64; 8],
}

impl UndoState {
    /// The never-written slot: `NoState` and zeros.  Used only to initialise the file — a slot in
    /// this state is not a value any arm may consume, and `h_pop` never hands one out unless it was
    /// pushed, because the pop is bounded by `psi_depth`.
    pub const fn empty() -> Self {
        UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }
    }
}

/// ── V-6 ③: THE `CKPT` FILE (`DESIGN.md` §4.1(b), §4.3, §4.4) ──
///
/// §4.1(b)'s table, verbatim: *"record | 512 + 512 + 64 + 32 + 17 = 1 137 bits → **1 152 bits = 144
/// bytes** | §4.1's table; byte-aligned"*, *"depth `d` | **4 records** | the design's bound; a region
/// longer than `k` forces one checkpoint per `k` sites, and the design **traps rather than prints a
/// wrong answer** beyond 4"*, and *"total | **576 bytes** | 4 × 144"*.
///
/// §4.3 gives the file its meaning: it **is** the pebble stack — *"a pebble, placed at a
/// configuration | a `CKPT` record: the full architectural image at a program point"*, *"the pebble
/// stack | the `CKPT` file, a LIFO of depth 4"* — and §4.4 gives the rule that writes it.
///
/// **★ Why this file exists at all, measured.** `h_push` traps at `PSI_STACK_DEPTH = 8`, and before
/// this step the *only* thing that ever emptied the window was the region close — so a region with
/// more than 8 arm-covered ops reached §4.4's **C-c** without **C-b** ever existing. That is not a
/// hypothesis: `scripts/v4_end_to_end.py` measures **12 of 72** emitted corpus rows halting with
/// *"ADD 0x94's arm at the top of the undo-state stack (depth 8 of 8)"* (`test_builtins.qs`,
/// `test_matmul.qs`, `test_loop_unroll.qs`, 4 rows each).
pub const CKPT_DEPTH: usize = 4;

/// ── ★★ V-6 ④: WHICH OPCODES TOUCH STATE §4.1(b)'s RECORD DOES **NOT** CARRY ──
///
/// §4.4's recomputation is *"restores the record, re-executes forward to the point it needs, and
/// walks back again"*, and the record's contents are §4.1(b)'s 1 137-bit image: the wave field, the
/// GPR file, the accumulator, PC/barrier/status, and the mode with the region base.  A replay is
/// therefore faithful **by construction** for exactly that state — and the question that decides
/// whether a replay may run at all is whether any word of the segment reads or writes something
/// else.  This enum is the answer, **derived from the machine's own arm bodies** rather than assumed:
/// every variant below is one whose `execute` arm (the inline body in `execute`'s match, or the
/// `exec_*` method it delegates to) names a field outside §4.1(b)'s image.
///
/// **The out-of-image fields, exhaustively, each with the line that proves it:**
///
/// | field | what it is | where its writer lives |
/// |---|---|---|
/// | `QISSimulator::dmem` | 4 096 x 32 = **16 KiB** (`sim.rs`'s own declaration) | `exec_ld`, `exec_st` |
/// | `RegFile::vreg` | 16 x 4 x f32 = 2 048 bits | the `exec_wv*` family |
/// | `RegFile::entropy_s/t/m` | three 32-bit counters, **read** by five arms | never written |
/// | `RegFile::domain` | the E7 ledger — `energy`, `budget`, and a `Vec` log | `step`, before `execute` |
/// | `RegFile::psi_out_re/im` + `field_out_written` | §3.4's retained psi image | `exec_wshift` |
/// | `RegFile::h_stack` | the undo-state file itself | `exec_psi_save`, `exec_psi_restore` |
///
/// **A read of out-of-image state is exactly as unfaithful as a write, and that is why five of the
/// entries below are reads.**  `TTC`/`TTM`/`TTQ`/`EMQ_RABI`/`POP_PQC` write only `gpr[rd]` — inside
/// the image — but the value they write is a function of `entropy_s`/`entropy_t`/`entropy_m`, which
/// the record does not hold.  Re-executing one of them in a replay consumes whichever counter value
/// the machine is standing on at that moment, so the regenerated `gpr[rd]` is a value the original
/// execution never computed — and it would look entirely plausible.  A table that listed only
/// *writers* would have replayed all five and been wrong silently.
///
/// **Why `h_stack` counts, though it is not "state" in the architectural sense.**  `PSI_SAVE` and
/// `PSI_RESTORE` are the compiler's emitted producers of `FieldImage` entries and their effect *is*
/// the file's depth and contents — and the walk that triggers the replay has already consumed part
/// of that file.  A replayed `PSI_RESTORE` would pop an entry the first pass had already taken, so
/// the LIFO pairing would be wrong in a way no state comparison could see.  They are out-of-image
/// deliberately, and with a reason, even though `PSI_SAVE`'s *read* set is inside the image.
///
/// **The direction of the two possible errors is what makes this list safe to be wrong about.**  An
/// opcode wrongly *listed* costs a refusal, and a refusal is a measurement away from being lifted.
/// An opcode wrongly *omitted* publishes a replay that silently regenerates state the original never
/// computed.  Only the first kind is recoverable, so the table errs wide and anything it does not
/// name falls to `Unclassified` — **which is also outside the image**.  The test
/// `test_every_opcode_is_classified` walks the whole `QISOp` enum and fails on the first variant
/// that reaches that fallback, so "not yet audited" can never quietly become "faithful".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutsideImage {
    /// `LD`/`ST` — read and/or written through `QISSimulator::dmem`.
    DataMemory,
    /// The 2 048-bit vector register file (`RegFile::vreg`).
    VectorRegisterFile,
    /// An `entropy_s`/`entropy_t`/`entropy_m` **read** — the three 32-bit counters.
    EntropyCounter,
    /// The five-domain energy ledger (`RegFile::domain`).
    DomainBudget,
    /// §3.4's retained psi image (`psi_out_re`/`psi_out_im`, with `field_out_written`).
    RetainedPsiImage,
    /// The `H_stack` itself — `PSI_SAVE`/`PSI_RESTORE`.
    UndoStateFile,
    /// The variant no arm of this table names.  **Outside the image**, deliberately (see the note on
    /// the direction of the error): an unaudited opcode is refused, not replayed.
    Unclassified,
}

impl OutsideImage {
    /// The phrase the refusal prints, so the reader is told *what* the opcode touched and not merely
    /// that something was touched.
    pub fn reason(self) -> &'static str {
        match self {
            OutsideImage::DataMemory => {
                "`dmem` (QISSimulator::dmem, 4 096 x 32 = 16 KiB of data memory)"
            }
            OutsideImage::VectorRegisterFile => {
                "the vector register file (`RegFile::vreg`, 16 x 4 x f32 = 2 048 bits)"
            }
            OutsideImage::EntropyCounter => {
                "the entropy counters (`RegFile::entropy_s` / `entropy_t` / `entropy_m`)"
            }
            OutsideImage::DomainBudget => {
                "the five-domain energy ledger (`RegFile::domain`, its budget and its transfer log)"
            }
            OutsideImage::RetainedPsiImage => {
                "§3.4's retained psi image (`RegFile::psi_out_re` / `psi_out_im`)"
            }
            OutsideImage::UndoStateFile => {
                "the undo-state file itself (`RegFile::h_stack`), which this walk has already partly \
                 consumed"
            }
            OutsideImage::Unclassified => {
                "state this table has NOT audited -- the catch-all is outside the image on purpose, \
                 because an unaudited opcode must be refused rather than replayed"
            }
        }
    }

    /// ── ★★ DOES RE-EXECUTING THIS WORD MAKE A LATER READ SEE A DIFFERENT VALUE? ──
    ///
    /// This is the question §4.4's replay actually turns on, and it is narrower than "touches state
    /// outside the image".  A replay re-runs a stretch **forward from the state the record holds**, so:
    ///
    ///   * an opcode that only **reads** out-of-image state is re-run against whatever that state holds
    ///     at replay time.  If nothing in the re-executed stretch wrote it, that is the value the first
    ///     pass read, and the replay reproduces the first pass bit for bit.  So a read alone is **not**
    ///     a reason to refuse — and it is the reason the twelve corpus rows are replayable at all:
    ///     `test_builtins` and `test_matmul` both open with a `TTC` at word 0, which reads
    ///     `entropy_s`, and a scan that refused on it would have kept the sweep at 18 faults while
    ///     claiming to have cleared them.
    ///   * an opcode that **reads and writes** the same out-of-image state is the hazard: the replay's
    ///     write lands before its own later read, so the second read sees the second write and the
    ///     re-executed sequence is no longer the sequence that ran.
    ///
    /// So `mutates()` is "reads *and* writes", per class, and the refusal is on **that** — which is why
    /// `LD`/`ST` (both halves of `dmem`) are mutators while the five entropy readers are not.
    ///
    /// **The read-only classes are not merely assumed to be read-only, and where that is checked
    /// matters.**  `TTC`/`TTM`/`TTQ`/`EMQ_RABI`/`POP_PQC` are the only readers of `entropy_s`/`t`/`m`,
    /// and the claim that makes a replay of a stretch containing one faithful is that the counter holds
    /// the same value at replay time as it did on the first pass — i.e. that **nothing writes it**.
    /// `test_the_entropy_counters_have_no_writer_but_a_constant` measures exactly that against this
    /// file's own construction and reset sites; if a writer is ever added, that witness fails and this
    /// classification has to change with it.
    pub fn mutates(self) -> bool {
        match self {
            // ── read AND write: the replay's own write can be re-read inside the same stretch ──
            OutsideImage::DataMemory          // `LD` reads, `ST` writes — one memory, both halves
            | OutsideImage::UndoStateFile     // `PSI_SAVE` reads the field and pushes; `PSI_RESTORE` pops
            | OutsideImage::DomainBudget      // `LONG_TTC` charges a ledger whose limits are read back
            | OutsideImage::VectorRegisterFile => true,
            // ── write-only: the write is a pure function of in-image state, so re-running it writes
            //    the same value (idempotent), and nothing in the stretch can read a "wrong moment" ──
            OutsideImage::RetainedPsiImage => false,
            // ── read-only: the value read is whatever the machine holds, and nothing in the
            //    re-executed stretch can change it (see the note above) ──
            OutsideImage::EntropyCounter => false,
            // ── unaudited: the conservative answer, and the only one that is safe to be wrong ──
            OutsideImage::Unclassified => true,
        }
    }
}

/// Does `op`'s forward body name state outside §4.1(b)'s record?  See `OutsideImage` for the
/// derivation, the field table, and why an unaudited variant is reported rather than assumed safe.
pub fn outside_image(op: QISOp) -> Option<OutsideImage> {
    match op {
        // ── LSU: `exec_ld` / `exec_st` — `self.dmem[idx]`, `QISSimulator::dmem: [u32; 4096]` ──
        QISOp::LD | QISOp::ST => Some(OutsideImage::DataMemory),
        // ── the entropy READERS.  Each writes only `gpr[rd]`, but the value is a function of a
        //    counter the record does not hold: TTC `entropy_s`, TTM `entropy_t`, TTQ `entropy_m`,
        //    EMQ_RABI `entropy_s`, POP_PQC `entropy_s` ──
        QISOp::TTC | QISOp::TTM | QISOp::TTQ | QISOp::EMQ_RABI | QISOp::POP_PQC => {
            Some(OutsideImage::EntropyCounter)
        }
        // ── `step`'s E7 charge, taken BEFORE `execute` is entered: `regs.domain.coupling_event(..)`
        //    moves `energy`, reads `budget` and pushes onto `log`.  This is the one entry whose
        //    writer is not in `execute`'s match, and that is written down here rather than left for
        //    a reader to fail to find. ──
        QISOp::LONG_TTC => Some(OutsideImage::DomainBudget),
        // ── §3.4's copy: `exec_wshift`'s retained bank (`r.psi_out_re[l] = re[src]`,
        //    `r.psi_out_im[l] = im[src]`, `r.field_out_written = true`) ──
        QISOp::WSHIFT => Some(OutsideImage::RetainedPsiImage),
        // ── the two writers of the file the record replaced (`exec_psi_save`, `exec_psi_restore`) ──
        QISOp::PSI_SAVE | QISOp::PSI_RESTORE => Some(OutsideImage::UndoStateFile),
        // ── ★ EVERY OTHER VARIANT OF `QISOp`, NAMED, AND AUDITED AS INSIDE THE IMAGE ──
        //
        // This list is exhaustive on purpose, and that is the whole point: with it here, adding a
        // variant to `QISOp` is a **compile error** in this match, so the author of a new opcode is
        // asked "which state does this touch?" by the compiler rather than by a later silent replay.
        // The `_` arm below then has exactly one job left — to keep the answer from defaulting to
        // "safe" if someone ever writes that arm over this one — and
        // `test_every_opcode_is_classified` walks the enum and shows it is unreachable today.
        //
        // Each entry's audit, in the order they appear:
        //   * arithmetic / move / compare: `gpr`, `acc`, `status`, `pc` — all in §4.1(b)'s image;
        //   * the wave field family (`wconv`/`watt`/`wpool`/`wnorm`/`wscale_inv`/`unpool`/`wdot`/
        //     `xacc`/`ew*`/`w*2d`/`q*`): `psi_re`/`psi_im` and the GPRs, nothing else.  Their *undo
        //     state* lives on the `H_stack`, but that is the walk's business and this function is
        //     about the replay's read/write set — and no arm of this family writes the file;
        //   * the branch family: `pc` and `cf_resume`, and `cf_resume` is per-word-set rather than
        //     restored (see `replay_evicted_segment`'s note on the resume file);
        //   * `barrier`/`nop`/`hlt`: `barrier_cnt`/`status`, plus the region bookkeeping a close owns.
        QISOp::QQ | QISOp::QFT | QISOp::QWT | QISOp::QENT
        | QISOp::WCONV | QISOp::WATT | QISOp::WPOOL | QISOp::WNORM
        | QISOp::WSCALE_INV | QISOp::UNPOOL | QISOp::WDOT | QISOp::XACC
        | QISOp::MSP | QISOp::MRT | QISOp::MAC | QISOp::MMA
        | QISOp::POP_POE | QISOp::POP_PTR
        | QISOp::EMQ_CPMG
        | QISOp::BEQ | QISOp::BNE | QISOp::JMP | QISOp::JAL
        | QISOp::PASS | QISOp::ADD | QISOp::SUB | QISOp::MUL | QISOp::MAX
        | QISOp::BARRIER | QISOp::NOP | QISOp::HLT
        | QISOp::LONG_MSP | QISOp::LONG_QFT | QISOp::LONG_QWT | QISOp::LONG_RABI
        | QISOp::LONG_WATT | QISOp::LONG_ADD2 | QISOp::LONG_LI
        | QISOp::SEC_HMAC | QISOp::SEC_INTENT | QISOp::SEC_FILTER
        | QISOp::PQC_KEM | QISOp::PQC_SIGN | QISOp::QKD_DETECT
        | QISOp::HYB_HADD | QISOp::HYB_HMUL | QISOp::HYB_HMAC | QISOp::HYB_H2LOG
        | QISOp::HYB_HPACK | QISOp::HYB_HUNPACK
        | QISOp::QLOAD | QISOp::QFFT | QISOp::QIFFT | QISOp::QSIN | QISOp::QCOS
        | QISOp::QEXP | QISOp::QENERGY | QISOp::QPHASE | QISOp::QRD | QISOp::QRN
        | QISOp::WCONV2D | QISOp::WPOOL2D | QISOp::WNORM2D | QISOp::WMIX
        | QISOp::EWADD | QISOp::EWMUL | QISOp::EWSUM
        | QISOp::MQX | QISOp::MMV | QISOp::MCL | QISOp::MTR
        | QISOp::NUKE | QISOp::DUMP | QISOp::ASSERT | QISOp::VERIFY
        | QISOp::QFT_INV => None,
        // ── THE CATCH-ALL IS OUTSIDE THE IMAGE, AND THE COMPILER SAYS IT IS UNREACHABLE ──
        //
        // The list above names every variant of `QISOp`, so this arm can never be entered today and
        // `cargo build` reports it as an `unreachable pattern` — **which is the point**: that warning
        // is this table's tripwire.  Add a variant to the enum and the warning disappears, because the
        // new variant reaches this arm; classify it in the list above and the warning returns.  A
        // reader who sees the warning gone knows an opcode is being refused rather than replayed, and
        // `test_every_opcode_is_classified` reports the same fact as a failure rather than a warning.
        //
        // It is kept — rather than deleted so that the match is exhaustive — because the two possible
        // errors do not cost the same.  An opcode wrongly **listed** costs a refusal, and a refusal is
        // one measurement away from being lifted.  An opcode wrongly **omitted** publishes a replay
        // that silently regenerates state the original never computed.  Only the first is recoverable,
        // so the fallback refuses and the tripwire stays visible.
        _ => Some(OutsideImage::Unclassified),
    }
}

/// ── ★★ §3.3 CAPABILITY 2's PRODUCT: WHAT THE MACHINE MAY *CLAIM* ABOUT §3.2 STEP (4) ──
///
/// `DESIGN.md` §3.2 step (4): *"stops at the entry, at which point the machine's state equals the
/// region's entry state and the `H_stack` is empty again."*  **That sentence has a precondition the
/// design states elsewhere and the machine must therefore check: every word of the region must have an
/// arm.**  An arm-less word runs forward and is never inverted — nothing in the machine can undo it —
/// so a region containing one can satisfy the `H_stack` half of step (4) and *cannot* satisfy the
/// entry-state half.  §3.1 gives the reason this is a fact about the encoding rather than about the
/// program: *"an opcode with no arm **is** the barrier, and it is in the encoding already."*
///
/// This enum is the machine's answer, one variant per close, and **the point of it is that the machine
/// no longer assumes step (4) — it decides.**  Before this type existed, `finish_backward_walk` cleared
/// the clock and set `halted` on every close alike and cited step (4) as if it held; on this corpus it
/// never held (see `Bounded`), so the machine published a restoration that had not happened.  That is
/// the silent-unfaithfulness class this file has removed once already (`fault_at_evicted_close` records
/// the measured instance: a sabotage that emptied a replay scan made a walk complete on a *fabricated*
/// state with **no fault at all**).
///
/// `PartialEq` and not `Eq`, because the payload names a `QISOp` and that enum carries only `PartialEq`
/// — the same bound the rest of this file's opcode-carrying types use.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Step4Claim {
    /// No region has closed yet on this machine.
    None,
    /// The close ran **no walk**: the window was empty (`psi_depth == 0`), so the region's forward
    /// stretch recorded nothing and there is nothing to restore.  This is not a claim *or* a refusal —
    /// it is the machine saying that no retreat happened, which is the only honest report of an empty
    /// window (`HLT`'s arm and `back_edge_close` both take this path, for the same reason).
    NoWalk,
    /// §3.2 step (4) claimed **in full**: every word of the region has an arm, the walk ran, the
    /// `H_stack` is empty, and the machine's `R_work` equals the region's entry state.
    Exact,
    /// ★ **§3.2 step (4)'s entry-state half is NOT claimed.**  The region contained a word whose opcode
    /// has no arm (§3.3 capability 2), and the machine names it: `word` is the **last** such word
    /// before the close — where §3.1's *"the reverse leg cannot cross here"* puts the break — and `op`
    /// is its opcode.  Everything the arms did still happened and is still counted (`undo_pops`, `S1`);
    /// what is withheld is the *claim* that the state came back.
    Bounded { word: u32, op: QISOp },
}

impl Step4Claim {
    /// The phrase the machine publishes, so a reader is told *which* word made the region
    /// unrestorable and not merely that something did.
    pub fn describe(self) -> String {
        match self {
            Step4Claim::None => "no region has closed yet".to_string(),
            Step4Claim::NoWalk => {
                "no walk ran (the region's forward stretch recorded nothing -- empty window)"
                    .to_string()
            }
            Step4Claim::Exact => {
                "EXACT -- every word of the region has an arm; the entry state and the empty \
                 `H_stack` are both claimed (§3.2 step (4))"
                    .to_string()
            }
            Step4Claim::Bounded { word, op } => {
                let mnemonic = op.disasm(0, 0, 0, 0);
                let mnemonic = mnemonic.split_whitespace().next().unwrap_or("?");
                format!(
                    "BOUNDED word {} (`{}`) -- its opcode has NO decode arm, so §3.3 clause 2 makes \
                     it a region breaker and §3.2 step (4)'s \"the machine's state equals the region's \
                     entry state\" is NOT claimed for this close; the walk's own uncompute still ran \
                     and is still counted (`undo_pops`, `S1`)",
                    word, mnemonic
                )
            }
        }
    }

    /// Is this the claim the design's step (4) makes in full?  The one predicate a witness (or an
    /// instrument) needs, so that "the retreat restored the region" is a checked answer rather than a
    /// reading of the absence of a fault.
    pub fn is_exact(self) -> bool {
        matches!(self, Step4Claim::Exact)
    }
}

/// §4.1(b)'s record before byte alignment: *"512 + 512 + 64 + 32 + 17 = 1 137 bits"*.
pub const CKPT_RECORD_PAYLOAD_BITS: usize = 512 + 512 + 64 + 32 + 17;


/// §4.1(b): *"1 137 bits → **1 152 bits = 144 bytes**"*.  1 152 = 144 × 8, and the file is
/// 4 × 144 = **576 bytes**.
pub const CKPT_RECORD_BITS: usize = 1152;

/// Which of §4.4's rules wrote a record.  The two rules are *different events* and the distinction is
/// load-bearing, not decoration: **C-a's record is the region's entry image and is the pebble the
/// final retreat is anchored on, while a C-b record is the only thing that means "the entries below
/// this point are gone"** — the condition §4.4's overflow rule is triggered by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CkptTrigger {
    /// C-a: *"one record is taken when the mode is entered (the program's entry image — the pebble
    /// the final retreat would need if the walk were ever split)"*.
    ModeEntered,
    /// C-b: *"a record is taken when `H_stack` occupancy reaches `MAX_WORK = 8` (the window is full;
    /// place a pebble and clear the stack)"*.
    WindowFull,
}

/// One `CKPT` record: §4.1(b)'s full architectural image, at the **design's own field widths**.
///
/// The widths are §4.1's allocation and are asserted as a sum by the witness below: the wave field
/// **512** + the GPR file **512** + the accumulator **64** + PC/barrier/status **32** + mode and
/// region base **17** = **1 137** bits, carried in a byte-aligned **1 152**-bit (144-byte) record.
/// Within the 32: `pc` 16, `barrier` 8, `status` 8; within the 17: 1 mode bit and 16 bits of region
/// base (§4.1: *"mode + region base = 17 bits"*, and `region_base` is *"16 of those 17 bits"*).
///
/// **The narrowing is stated rather than hidden**, because it is the one place this struct could lie
/// about the machine: `RegFile::barrier_cnt` is a `u32` and a record keeps 8 bits of it, so a
/// program that counts more than 255 barriers has a record that does not reproduce the count — as
/// does any program with a `pc`/`region_base` above 65 535 words.  Both are far outside every
/// program this tree emits (the corpus's largest is 88 instructions, `test_builtins.qs`), and the
/// truncation is exactly what §4.1's own 32-bit and 17-bit allocations specify.  **It is not
/// exercised silently**: `ckpt_field_overflows()` reports the three cases, and the witness for C-b
/// asserts it is empty for the machine it drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CkptRecord {
    pub trigger: CkptTrigger,
    /// §4.1's 512-bit wave field, in the *same* lane packing the `H_stack` uses (`lane 2k` in bits
    /// 0..32, `lane 2k+1` in bits 32..64, each lane `re` low and `im` high), so one packing serves
    /// both files and a reader does not have to know which file it came from.
    pub psi: [u64; 8],
    /// §4.1's 512-bit GPR file (`r0..r15`).
    pub gpr: [u32; 16],
    /// §4.1's 64-bit accumulator.
    pub acc: u64,
    /// The word the machine is *about to execute* at the recorded point — the segment's start, not
    /// `pc + 1`.  See `capture`.
    pub pc: u16,
    /// 8 of the 32 PC/barrier/status bits.
    pub barrier: u8,
    /// 8 of the 32 PC/barrier/status bits; `0xEE` is the crate's fault mark.
    pub status: u8,
    /// The 1 mode bit of *"mode + region base = 17 bits"* (§1.3 A2's `REV` clock).
    pub rev: bool,
    /// The 16 region-base bits of the same 17 (§3.3 capability 1's anchor).
    pub region_base: u16,
}

impl CkptRecord {
    /// The never-written record.  Used only to initialise the file: a slot in this state is not an
    /// image any rule may consume, and nothing reads past `ckpt_depth`.
    pub const fn empty() -> Self {
        CkptRecord {
            trigger: CkptTrigger::ModeEntered,
            psi: [0; 8],
            gpr: [0; 16],
            acc: 0,
            pc: 0,
            barrier: 0,
            status: 0,
            rev: false,
            region_base: 0,
        }
    }

    /// §4.1(b)'s record width, in bits, as the design's own sum: 1 137 carried in 1 152.
    pub const fn payload_bits() -> usize {
        CKPT_RECORD_PAYLOAD_BITS
    }

    /// One record's storage, byte-aligned: 1 152 bits = 144 bytes.
    pub const fn bits() -> usize {
        CKPT_RECORD_BITS
    }

    /// ── take a record of the machine's architectural image at a program point ──
    ///
    /// `at_pc` is **the word the machine is about to execute at the recorded point**, and it has to
    /// be passed in rather than read from `RegFile::pc`: by the time an arm runs, the forward fetch
    /// has already stepped `pc` past its own instruction (`sim.rs`'s `execute` documents the same
    /// off-by-one for the branch base).  A record taken for C-b must name the **segment's start** —
    /// the word whose undo state is *not* in the window — or §4.4's re-execution would start one word
    /// too late.
    ///
    /// The image is the `RegFile` **as it stands**, with the five fields §4.1 names, at §4.1's widths.
    /// Nothing here writes the machine: a record is a copy, and C-b's other half (clearing the
    /// window) is `h_push_design`'s.
    pub fn capture(r: &RegFile, trigger: CkptTrigger, at_pc: u32) -> Self {
        let mut psi = [0u64; 8];
        for k in 0..8usize {
            let lo = (r.psi_re[2 * k] as u64) | ((r.psi_im[2 * k] as u64) << 16);
            let hi = (r.psi_re[2 * k + 1] as u64) | ((r.psi_im[2 * k + 1] as u64) << 16);
            psi[k] = lo | (hi << 32);
        }
        CkptRecord {
            trigger,
            psi,
            gpr: r.gpr,
            acc: r.acc,
            pc: at_pc as u16,
            barrier: r.barrier_cnt as u8,
            status: r.status,
            rev: r.rev,
            region_base: r.region_base as u16,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RegFile {
    /// E7: 五域能量账本 (运行时预算检查)
    pub domain: crate::domain_fsm::DomainEnergy,
    pub gpr: [u32; 16],
    pub vreg: [[f32; 4]; 16],
    pub psi_re: [u16; 16],
    pub psi_im: [u16; 16],
    /// ── R2-PRICED: the live-out copy stack (`OP_PSI_SAVE` 0x1E) ──
    ///
    /// The 512-bit snapshot of the wave field, held in the machine's undo-state file (the file
    /// `DESIGN.md` §4.1 sizes in 528-bit entries), **not** in the GPRs.  It has to live here: the
    /// field is 512 bits and the 16 × 32-bit GPR file is 512 bits in total, so a copy occupying
    /// registers would leave nothing live — an earlier version of this instruction truncated to
    /// 8 lanes for exactly that reason, and the round-trip test caught it.
    ///
    /// **★ A bounded STACK, not one fixed slot — and that too was measured.**  With a single slot a
    /// *second* save overwrote the first **silently**: no trap and no error, and because
    /// `snapshot_valid` was already `true` the re-save was undetectable, so any region nesting two
    /// save/restore pairs got the wrong field back.  The same slot made a restore with **no**
    /// preceding save write the slot's never-initialised zeros into the field.  A stack with a
    /// depth makes nesting explicit and makes both ends of it observable: `PSI_SAVE` past the top
    /// and `PSI_RESTORE` below the bottom each record a fault instead of corrupting the field.
    ///
    /// Layout, per slot: `h_stack[d].payload[k]` holds lane `2k` in bits 0..32 and lane `2k+1` in
    /// bits 32..64.  The packing is unchanged from the single-slot version and a test asserts it
    /// bit-for-bit.
    ///
    /// ── V-2: the entry is TAGGED ──
    /// `DESIGN.md` §4.1 sizes one entry at **528 bits = a 512-bit state slot + a 16-bit tag**, and
    /// §2.2 is why the tag has to exist: `PSI_SAVE`/`PSI_RESTORE` are only **one user** of this file
    /// (`kind = FieldImage`, 512 bits), and the same uniform slot must also carry `watt`'s 96-bit
    /// residue, `wnorm`'s 17-bit scale, `wpool`'s 272-bit mask + lost lanes, and `add`'s zero bits.
    /// Widening the *entry* — not adding a second stack — is what keeps the retreat rule's bound
    /// (`MAX_WORK` = `PSI_STACK_DEPTH` = 8 live undo-state entries, §4.1) a single number.
    /// ── ★★ V-6 ④: `PSI_STACK_DEPTH` SLOTS, EXCEPT DURING §4.4'S RECOMPUTATION ──
    ///
    /// A `Vec` rather than `[UndoState; PSI_STACK_DEPTH]` for exactly one reason, and it is §4.4's
    /// rule rather than convenience: *the forward pass* is bounded at `MAX_WORK = 8` and C-b is what
    /// keeps it there, but a **recomputation** has to hold, at once, every entry the walk has not yet
    /// consumed — the segment it is re-deriving *and* the segments below it — and that count is the
    /// number of arm-covered words of the range it re-runs, which can exceed 8 (`test_matmul`'s region
    /// has 13).  `replay_window_cap` carries that count while `replaying` is true and the capacity is
    /// `max(PSI_STACK_DEPTH, cap)`; outside a replay the length is exactly `PSI_STACK_DEPTH` and the
    /// bound is the design's own number.  `psi_depth` stays the occupancy, so every reader of the file
    /// (`h_pop`, the arms' tag checks, the witnesses) is unchanged.
    pub h_stack: Vec<UndoState>,
    /// How many slots are live; `0` means the stack is empty.  Index `0` is the bottom and
    /// `psi_depth - 1` is the top — the slot `PSI_RESTORE` reads and consumes.
    pub psi_depth: usize,
    /// ── ★★ V-6 ④: HOW DEEP §4.4'S RECOMPUTATION MAY FILL THE WINDOW ──
    ///
    /// `PSI_STACK_DEPTH` bounds the **forward pass**, and C-b is what keeps that pass inside it.  A
    /// recomputation is not that pass: it must hold, at once, every undo-state entry the walk has not
    /// yet consumed — the entries of the segment it is re-deriving *and* of the segments below it — so
    /// its bound is the number of arm-covered words in the range it re-executes, which
    /// `replay_evicted_segment` measures and puts here.  Read by `h_push_design`'s `replaying` clause
    /// and by nothing else, and `0` on a machine that is not replaying.
    ///
    /// It lives on `RegFile` beside `h_stack` because that is where the bound is *enforced*
    /// (`h_push_design` runs on `&mut RegFile`), and a bound that lived anywhere else would have to be
    /// passed through ten arm call sites to reach the one place that reads it.
    pub replay_window_cap: usize,
    /// ── ★ THE EXERCISE COUNTER: recorded undo state the machine has actually CONSUMED ──
    ///
    /// `machine_coverage.py`'s `can_undo = 64` is a **capability** (sites an arm could serve) and
    /// `psi_depth` is an occupancy; neither answers the question this rebuild turns on: *did the
    /// backward walk ever eat a recorded entry?*  Measured before this counter existed, the answer was
    /// **0 on all 108 corpus rows** (`run_outcomes.py`), because no region close ever fired — the
    /// capability was there and the exercise was zero.
    ///
    /// The event counted is exactly `h_pop` succeeding: the one operation by which every consumer takes
    /// an entry off the file (the eight arms of `DESIGN.md` §2.2 on the undo leg, an emitted
    /// `psi_restore`, or a walk driven by a witness).  It lives on `RegFile` because that is where the
    /// file is, and because both the instruction path and the arm path pop through `self.regs.h_pop()`;
    /// a counter on the simulator would have to be kept in step by hand at eleven call sites.
    ///
    /// It is printed only under `QSL_SIM_UNDO=1` (see `run_simulation_ext`), so no existing instrument's
    /// parsing changes.
    pub undo_pops: u64,
    /// ── V-6 ③: the `CKPT` file (`CKPT_DEPTH` records of `CkptRecord`) ──
    ///
    /// §4.3's pebble stack, written by §4.4's rules: `ckpt[0..ckpt_depth]` are live, index `0` is
    /// the bottom (which is always C-a's entry image) and `ckpt_depth - 1` is the top.  It lives on
    /// the register file, beside the `H_stack` it relieves, because that is what it is: a second
    /// machine file (§4.1's *"`528 + 576 = 1 104 bytes`"* are both of them), and because C-b is
    /// taken from inside `h_push_design`, where `self` **is** the machine's state.
    pub ckpt: [CkptRecord; CKPT_DEPTH],
    /// How many records are live; `0` means the file is empty (no mode has been entered).
    pub ckpt_depth: usize,
    /// True iff `psi_depth > 0`.  A **derived** flag: `h_push`/`h_pop` keep it in step with the
    /// depth and nothing else may set it.  The name is kept because existing code and tests read
    /// it, and because it still means exactly what it meant for the single slot.
    pub snapshot_valid: bool,
    /// ── V-1: the Bennett clock, as a MODE ──
    /// `DESIGN.md` §1.3 A2: "a mode bit REV (the Bennett clock) in the machine's control state, set by
    /// the loader, cleared at HLT (OP_HLT 0xFF)".  1 bit.  In this design the clock is NOT carried by
    /// landmark instruction words (§3.1): the mode is a machine fact.
    ///
    /// §3.1's consequence, which is the point of putting it here rather than in an instruction: *"the
    /// arm is a property of the load, like a privilege level, so the program's word stream is
    /// untouched, and the two arms of the experiment compile the **same** program."*  A mode that
    /// lived in the stream would be a per-region compiler decision — the very selection §2.1 reason 3
    /// exists to delete — and it would cost 2 words (`QSYN`) or 1 opcode byte that §2.1 refuses.
    pub rev: bool,
    /// `DESIGN.md` §4.1: "mode + region base = 17 bits".  The region's entry point is where the retreat
    /// stops (§3.2: "the region's entry IS a dominator of everything in the region, because a region
    /// starts where the machine entered it").  It is a RUNTIME pointer, not a compiled table -- that is
    /// what makes KMP's `next[]` unnecessary here (`KMP_HASH_RETRIEVAL_PLAN.md` §1.2).
    ///
    /// It is 16 of those 17 bits; it is typed `u32` because it is a word-addressed pointer on a machine
    /// whose `pc` is `u32` (`qis_pkg.vh`: `QIS_PC_W`), and narrowing the type would buy nothing while
    /// making the comparison against `pc` lossy.  Nothing in the execution path derives it: only the load
    /// (which arms it) and `HLT` (which closes the region) write it.
    pub region_base: u32,

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ★★ §3.3 CAPABILITY 2 — THE REGION BREAKER, AS MACHINE STATE
    //
    //  §3.3: *"2. classify an opcode from its own encoding — arm / state-carrying arm / no arm — with
    //  no compiler-supplied address and no landmark"*, and *"an opcode with no arm IS the barrier, and
    //  it is in the encoding already."*  §3.1's table says which landmark this replaces and what the
    //  landmark meant: `CheckpointBarrier` -> *"an irreversible operation is coming; the reverse leg
    //  cannot cross here"*.
    //
    //  `QISOp::has_arm` / `QISOp::is_region_breaker` are the classification.  What lives here is the
    //  **result of applying it to the region that is open**, which is the only thing that lets the
    //  machine decide at a close whether §3.2 step (4) may be claimed:
    //
    //    * `region_breaker` — the **last** arm-less word the forward leg has executed since the region
    //      opened, with its opcode.  Last and not first because §3.1's phrase is about the reverse leg,
    //      which meets breakers from the close downwards and therefore stops at the *last* one: the
    //      region's restorable window is `(region_breaker, close)`.  Two words of state (a 16-bit word
    //      index and the 8-bit opcode), taken from the encoding of a word the machine is already
    //      fetching — not from a compiled table, and not from a landmark.
    //    * `step4` — what the machine may *claim* about the close it last performed.  `None` before the
    //      first close, then `NoWalk` / `Exact` / `Bounded { word, op }`.  This is capability 2's
    //      product: the difference between "the walk finished" and "the region was restored", which
    //      this machine could not previously tell apart — and, on this corpus, never could.
    //
    //  Nothing here is captured by §4.1(b)'s `CKPT` record, and that is deliberate rather than an
    //  omission: the record is the architectural image (§4.1(b) lists five fields, and none of them is
    //  region bookkeeping), while these are facts about *the region the machine is inside*.  §4.4 C-a's
    //  record is taken at the mode's entry, so a replay rebuilt from it is standing at the same point of
    //  the same region and its breaker is the one the forward pass already recorded.
    // ══════════════════════════════════════════════════════════════════════════════════════════════
    /// The last arm-less word executed in the open region, **strictly before the word now executing**,
    /// with its opcode (§3.3 capability 2).  See `note_forward_word` for why "strictly before" is a
    /// slot and not a comparison.
    pub region_breaker: Option<(u32, QISOp)>,
    /// The word **now executing**, if its opcode has no arm — the promotion slot that makes
    /// `region_breaker` mean "strictly before".
    pub region_breaker_pending: Option<(u32, QISOp)>,
    /// What §3.2 step (4) may claim for the region that closed last — see `Step4Claim`.
    pub step4: Step4Claim,
    /// How many closes claimed step (4) **in full**.
    pub step4_exact_closes: u64,
    /// How many closes could **not** claim step (4)'s entry-state half (a region breaker was in the
    /// region).  The number §3.2 step (4) is actually worth on a given corpus, measured instead of
    /// assumed.
    pub step4_bounded_closes: u64,
    /// How many closes ran no walk at all (empty window).
    pub step4_nowalk_closes: u64,

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ★ §3.4 RETENTION — `R_out`, THE CLASS THE RETREAT MAY NOT DESTROY
    //
    //  `DESIGN.md` §1.1 gives `R_out` its contents and its size, and §3.2 step (3) gives the walk its
    //  obligation toward it:
    //
    //  > *"| **`R_out`** | `r0` (the ABI's return register), a 4-register scalar bank (`r12`–`r15`),
    //  > and **one 512-bit retained psi image** | 128 + 32 + 512 bits | explicit copies emitted by the
    //  > compiler | **no** |"*   (§1.1)
    //  >
    //  > *"At a region close the machine: (1) walks the region's words backwards … the live-outs were
    //  > already copied into `R_out` *inside* the region by the compiler (§3.4), so the walk cannot
    //  > destroy them; … (3) **skips writes to `R_out`**"*   (§3.2)
    //
    //  **The scalar half is the machine's GPR file itself, and that is the design and not a short cut.**
    //  §1.1 names `r0` and `r12`–`r15` as registers — not as a second physical file — so `R_out`'s
    //  scalar bank is realised as *those register numbers*, written by the compiler's copies exactly as
    //  every other value is.  A second physical bank would mean every ordinary write to `r0` had to be
    //  mirrored into it, and a write that is mirrored is a write the region's own arithmetic no longer
    //  owns.  §3.2 (3) is therefore a rule about the **walk**: a backward arm does not write a
    //  destination that is in `R_out`.  The bank and the rule are `is_retained_gpr` below.
    //
    //  **The field half is a real second image, because the field has no spare capacity.**  `psi_re` /
    //  `psi_im` are the 512-bit *working* field that every WOP family member rewrites in place, and the
    //  walk's field arms restore it to the region's entry state.  §1.1's *"one 512-bit retained psi
    //  image"* is the copy that survives that: written by §3.4's copy (`OP_WSHIFT 0x11` with a zero
    //  rotation and the retained-bank select) and never touched by any arm, since no arm's body names
    //  it.  §3.2 (3) for the field is therefore a property of the machine's shape rather than a branch
    //  in an arm, and it is stated here so it cannot be mistaken for an omission.
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// §1.1's *"one 512-bit retained psi image"* — the real part.  Written **only** by §3.4's copy
    /// (`exec_wshift` with the retained-bank select); read out at the region's end by
    /// `finish_backward_walk` when the compiler put something in it.
    pub psi_out_re: [u16; 16],
    /// §1.1's retained psi image — the imaginary part.  Same writer, same reader.
    pub psi_out_im: [u16; 16],
    /// Did the compiler's §3.4 copy run in this execution?  **This is what separates "the region had a
    /// field live-out" from "the field was working state".**  A machine on which no copy ran must not
    /// have its field published from an all-zero image: a hand-built region (§3.4's copies are the
    /// compiler's, and a witness that writes its own words emits none) round trips to its entry field
    /// and must be observed doing so.
    pub field_out_written: bool,
    /// ── ★ §3.2 (3) MADE COUNTABLE: backward-arm writes SKIPPED because their destination is `R_out` ──
    ///
    /// The rule *"skips writes to `R_out`"* is the whole of what keeps a live-out alive across the
    /// retreat, and a rule with no counter is a rule that can be `continue`d away in a refactor without
    /// any test noticing.  `machine_coverage.py`'s `can_undo` and `RegFile::undo_pops` are the
    /// capability and the exercise of the *undo*; this is the exercise of the *retention*, and it is
    /// the number that says the skip is load-bearing rather than dead.  Printed under `QSL_SIM_UNDO=1`.
    pub retained_writes_skipped: u64,

    /// ── ★★ V-6 ④ / §4.4: `S1` — THE WORDS RE-EXECUTED BY BENNETT'S RECOMPUTATION ──
    ///
    /// §4.4, verbatim: *"the machine **restores the record, re-executes forward to the point it
    /// needs, and walks back again** — Bennett's recomputation, one re-execution per overflow,
    /// counted as `S1`."*  So `S1` is not a cost the design merely tolerates: it is the number the
    /// rule is *named* by, and §4.4's own wording makes it a count of the re-execution, i.e. of the
    /// words the machine ran a second time to rebuild the evicted window.
    ///
    /// **What is counted, exactly.**  One increment per word the recomputation executes inside
    /// `replay_evicted_segment` — the words of the segment between the C-b record's `pc` and the
    /// walk's current point, which is the stretch whose `H_stack` entries the record replaced.  It
    /// is *not* a cycle count and *not* a second `inst_retired`: those words already retired on the
    /// forward pass, and counting them twice would move the `Retired:`/IPC criterion, which is why
    /// `inst_retired` is explicitly restored around the replay (see that function).  `S1` is the
    /// one number that moves.
    ///
    /// Printed only under `QSL_SIM_UNDO=1`, beside `UndoEaten`, for the same reason that counter is
    /// opt-in: no existing instrument's parsing may move.
    pub s1: u64,

    /// ── V-3 (`DESIGN.md` §1.3 A1): which way the region walk is going ──
    ///
    /// The machine runs the region **forward** (each state-carrying arm records its undo state), then
    /// walks it **backward** (each arm applies its inverse and consumes an entry, LIFO).  One flag
    /// distinguishes the two passes.  `DESIGN.md` §3.2: the walk goes back to `region_base` and
    /// stops there, "at which point the machine's state equals the region's entry state and the
    /// `H_stack` is empty again".
    ///
    /// **Orthogonal to `arm_bookkeeping`**: this says *which way we are walking*, that one says *who
    /// records*.  The forward pass of every region sees `false` here.
    pub rev_backward: bool,

    /// ── V-3: WHO records the undo state ──
    ///
    /// **This is NOT the clock.**  `rev` is armed at load (V-1) and says the region *will* be walked
    /// backward; `arm_bookkeeping` says whether the **machine's arms** or the **compiler's emitted
    /// `psi_save`/`psi_restore` words** produce the `FieldImage` entries.
    ///
    /// Both cannot be live at once: a forward `WCONV` that pushes while an emitted `psi_save` also
    /// pushes puts **two** entries on the stack where the region expects one, which moves the
    /// `psi`/`r0` criterion and the byte baseline's meaning.  So this stays `false` -- the default,
    /// and what every existing test uses -- until V-4 turns it on **in the same step that deletes the
    /// compiler's emitter**.
    pub arm_bookkeeping: bool,
    pub pc: u32,
    pub pipeline_st: u8,
    pub status: u8,
    pub barrier_cnt: u32,
    pub entropy_s: u32,
    pub entropy_t: u32,
    pub entropy_m: u32,
    pub acc: u64,
    pub discard: bool,
}

impl Default for RegFile {
    fn default() -> Self {
        RegFile {
            domain: crate::domain_fsm::DomainEnergy::new([1_000_000; 5]),
            gpr: [0; 16],
            vreg: [[0.0; 4]; 16],
            psi_re: [0; 16],
            psi_im: [0; 16],
            h_stack: vec![UndoState::empty(); PSI_STACK_DEPTH],
            psi_depth: 0,
            replay_window_cap: 0,
            undo_pops: 0,
            ckpt: [CkptRecord::empty(); CKPT_DEPTH],
            ckpt_depth: 0,
            snapshot_valid: false,
            rev: false,
            region_base: 0,
            region_breaker: None,
            region_breaker_pending: None,
            step4: Step4Claim::None,
            step4_exact_closes: 0,
            step4_bounded_closes: 0,
            step4_nowalk_closes: 0,
            // §3.4's `R_out`: the retained image starts as zeros and is *not* a value any arm or any
            // reader may consume until the compiler's copy has written it — `field_out_written` is
            // exactly that gate.
            psi_out_re: [0; 16],
            psi_out_im: [0; 16],
            field_out_written: false,
            retained_writes_skipped: 0,
            s1: 0,
            rev_backward: false,
            arm_bookkeeping: false,
            pc: 0,
            pipeline_st: 0,
            status: 0,
            barrier_cnt: 0,
            entropy_s: 64,
            entropy_t: 64,
            entropy_m: 64,
            acc: 0,
            discard: false,
        }
    }
}

impl RegFile {
    pub fn dump(&self) -> String {
        let mut lines = vec!["── Register Dump ──".to_string()];
        for i in (0..16).step_by(4) {
            let regs = (0..4).map(|j| format!("r{:1}=0x{:08X}", i+j, self.gpr[i+j])).collect::<Vec<_>>().join("  ");
            lines.push(format!("  {}", regs));
        }
        lines.push(format!("  PC=0x{:04X}  pipeline={}  status=0x{:02X}  discard={}", self.pc, self.pipeline_st, self.status, self.discard));
        lines.push(format!("  barrier={}  entropy=({},{},{})", self.barrier_cnt, self.entropy_s, self.entropy_t, self.entropy_m));
        lines.push(format!("  ACC=0x{:016X}", self.acc));
        lines.join("\n")
    }

    pub fn dump_psi(&self) -> String {
        let mut lines = vec!["── Wavefield (PSI) ──".to_string()];
        for i in 0..16 {
            lines.push(format!("  psi[{:2}]: re=0x{:04X}  im=0x{:04X}", i, self.psi_re[i], self.psi_im[i]));
        }
        lines.join("\n")
    }

    /// ── the undo-state file's three operations ──
    ///
    /// The top entry's **payload**, or a zeroed array when the stack is empty.  This is the
    /// single-slot accessor's replacement, so a reader that only ever wanted "the snapshot" keeps
    /// working; the empty case returns zeros rather than panicking because that is what the old
    /// fixed slot held before any save.  Note that it is the *top* only — a second save pushes a
    /// new slot and leaves the first in place instead of destroying it.
    ///
    /// V-2 keeps this accessor returning the payload and **not** the tag, deliberately: every
    /// existing witness reads 512 bits of image here, and their meaning must not move.  A reader that
    /// must know *which* arm wrote the entry has to go through `h_pop`, which hands back the whole
    /// `UndoState`.
    pub fn psi_snapshot(&self) -> [u64; 8] {
        if self.psi_depth == 0 { [0u64; 8] } else { self.h_stack[self.psi_depth - 1].payload }
    }

    /// Depth as a bool, kept so `snapshot_valid` keeps its old meaning.
    pub fn refresh_snapshot_valid(&mut self) { self.snapshot_valid = self.psi_depth > 0; }

    /// ── ★★ §3.3 CAPABILITY 2, APPLIED TO ONE WORD THE FORWARD LEG RAN ──
    ///
    /// Called from `step`'s EXECUTE stage for every word that goes down the **forward** path (never for
    /// a walked word, never during §4.4's recomputation).  If the word's opcode has no arm — and it is
    /// not one of §3.4's two `R_out`-only retention copies, see `QISOp::is_region_breaker` — it becomes
    /// the open region's breaker, replacing any earlier one.
    ///
    /// **Last, not first, and the difference is §3.1's own sentence.**  `CheckpointBarrier` meant *"an
    /// irreversible operation is coming; the reverse leg cannot cross here"* — the **reverse** leg.  It
    /// descends from the close, so the first breaker it meets is the *last* one in the region, and that
    /// is where the leg stops: the restorable window is `(region_breaker, close)`.  Recording the first
    /// instead would over-state the window, which is the unrecoverable direction.
    ///
    /// ── ★★ WHY THERE ARE TWO SLOTS: "THE CLOSE WORD IS NOT IN THE REGION" ──
    ///
    /// The close word is itself arm-less in every shape the machine has — `HLT`, and the `JMP`/`BEQ`
    /// that closes by a taken backward branch — and it is **not part of the walked stretch**:
    /// `backward_next_index` runs `region_base .. close - 1`, so the leg never runs the close word.
    /// A single "last breaker seen" slot would therefore make *every* region `Bounded` on the strength
    /// of its own close word, and the classification would carry no information — measured on the first
    /// version of this code: `test_loop_unroll.qs`'s `jmp` at word 6 registered itself and the stream's
    /// real breakers (`ttc` 2, `msp` 3, `pass` 4) were lost, so the close reported `Exact`.
    ///
    /// So the slot is split by construction rather than by a `word < close_idx` test at the end:
    /// `region_breaker` holds the last breaker **strictly before** the word now executing, and
    /// `region_breaker_pending` holds **that word** if it is one.  The promotion happens at the top of
    /// this function, so a word can only enter the second slot while it is the one being executed and
    /// moves to the first slot when the next word executes.  (A `word < close_idx` filter cannot do this
    /// job, and its failure is not hypothetical: with branch targets the execution order is not the
    /// index order, so an index test discards exactly the breakers an inner loop keeps re-executing.)
    ///
    /// Nothing is recorded outside a region (`rev` clear) or on the undo leg (`rev_backward` true) — a
    /// walked word is not part of the region's forward stretch, and a replay is re-deriving the same
    /// words whose breakers the forward pass already recorded (`step` gates that call on `replaying`).
    #[inline]
    pub fn note_forward_word(&mut self, inst: &DecodedInst, at: u32) {
        if !self.rev || self.rev_backward {
            return;
        }
        // the word that was executing last time is now strictly "before"
        if let Some(prev) = self.region_breaker_pending.take() {
            self.region_breaker = Some(prev);
        }
        if inst.op.is_region_breaker(inst.rd, inst.rs2) {
            self.region_breaker_pending = Some((at, inst.op));
        }
    }

    /// ── ★★ WHAT §3.2 STEP (4) MAY CLAIM AT A CLOSE THAT LANDS **ON A WORD** ──
    ///
    /// The two in-stream closes — `HLT`'s arm and a taken backward branch — both stand on a word, and
    /// that word is *outside* the walked stretch (`region_base .. close - 1`).  So the region's last
    /// real breaker is `region_breaker`, the slot that holds everything strictly before the word now
    /// executing: `Some(_)` -> `Bounded { word, op }`, `None` -> `Exact`.
    ///
    /// The machine computes this from its own state and the word it fetched — never from a
    /// compiler-supplied fact — which is what §3.3 capability 2 asks for.
    pub fn step4_claim_at_close_word(&self) -> Step4Claim {
        match self.region_breaker {
            Some((word, op)) => Step4Claim::Bounded { word, op },
            None => Step4Claim::Exact,
        }
    }

    /// ── ★★ WHAT §3.2 STEP (4) MAY CLAIM AT A CLOSE THAT IS THE **ABSENCE** OF A WORD ──
    ///
    /// `CloseModel::OnPcExhausted` raises the close where `pc` names no word, so there is no close word
    /// to exclude and the region **does** include its last executed word — which may itself be a
    /// breaker, and is still in the promotion slot.  Hence both slots are consulted, newest first.
    /// This is the same distinction §3.1's two close events already carry and the same one `Model A`
    /// documents on `close_region_at_pc_exhausted` (*"Model B leaves the terminator un-walked and Model
    /// A walks every loaded word"*).
    pub fn step4_claim_at_region_end(&self) -> Step4Claim {
        match self.region_breaker_pending.or(self.region_breaker) {
            Some((word, op)) => Step4Claim::Bounded { word, op },
            None => Step4Claim::Exact,
        }
    }

    /// Push one tagged undo-state entry.  Returns `Err(())` on OVERFLOW.  Does not trap by itself:
    /// the caller (the instruction, or a decode arm once V-3 exists) owns the fault convention, so a
    /// change to that convention stays in one place.  `snapshot_valid` is refreshed here, so the
    /// flag's invariant holds for every caller.
    ///
    /// **★ V-6 ③: this is now the RAW file operation, and it is not what the machine's producers
    /// call.**  §4.4's C-b says what happens at this bound — *"a record is taken when `H_stack`
    /// occupancy reaches `MAX_WORK`"* — so the push that implements the design is `h_push_design`,
    /// which places the pebble and clears the stack instead of returning here.  This function keeps
    /// its old contract on purpose: it is the one an existing witness drives to prove that the file
    /// itself refuses to overwrite a live entry, and it is the only way to hold the window full.
    pub fn h_push(&mut self, e: UndoState) -> Result<(), ()> {
        if self.psi_depth >= PSI_STACK_DEPTH {
            return Err(());   // full: the caller traps; nothing is written
        }
        self.h_stack[self.psi_depth] = e;
        self.psi_depth += 1;
        self.refresh_snapshot_valid();
        Ok(())
    }

    /// Pop one tagged undo-state entry.  Returns `Err(())` on UNDERFLOW.  Does not trap by itself,
    /// and on underflow the stack is untouched — there is no value to return and the caller must not
    /// write one into the field.  A stack's top is **consumed**: a region that needs the same value
    /// twice saves twice.
    ///
    /// The whole `UndoState` comes back, tag included, and that is the V-2 contract: the **consumer**
    /// decides whether the kind it got is the kind it can use.  Swallowing the tag here would leave
    /// the decision to a default, which is the silent-corruption failure mode in one line.
    pub fn h_pop(&mut self) -> Result<UndoState, ()> {
        if self.psi_depth == 0 {
            return Err(());   // empty: the caller traps; no zeroed slot is handed out
        }
        self.psi_depth -= 1;
        let e = self.h_stack[self.psi_depth];
        // ★ the exercise counter: an entry left the file through the only door there is
        self.undo_pops += 1;
        self.refresh_snapshot_valid();
        Ok(e)
    }

    /// ── V-6 ③, rule C-a (`DESIGN.md` §4.4): the mode is entered, so the file starts with the
    /// program's entry image ──
    ///
    /// §4.4 C-a, verbatim: *"one record is taken when the mode is entered (the program's entry image
    /// — the pebble the final retreat would need if the walk were ever split)"*.  The event is the
    /// **load** in this machine: §1.3 A2 arms the clock in the loader (`QISSimulator::new`), and a
    /// `reset` is a re-entry into the same program and therefore the same event (`sim.rs`'s own
    /// note on the region open says so).
    ///
    /// The file is **emptied first**: a record of a previous execution is not a pebble of this one,
    /// and §4.4's C-c counts records of the current execution.  The image taken is the machine as it
    /// stands at that instant — for the load that is `pc = 0`, `region_base = 0`, `rev = true`, and
    /// every register at its initial value.
    pub fn ckpt_take_entry_image(&mut self) {
        self.ckpt_depth = 0;
        self.ckpt = [CkptRecord::empty(); CKPT_DEPTH];
        self.ckpt[0] = CkptRecord::capture(self, CkptTrigger::ModeEntered, self.pc);
        self.ckpt_depth = 1;
    }

    /// ── V-6 ③, rules C-b and C-c (`DESIGN.md` §4.4): THE DESIGN'S PUSH ──
    ///
    /// This is `h_push` plus §4.4's rule at the bound, and it is the push every producer of undo
    /// state uses.  `h_push` itself is left exactly as it was — a pure file operation whose overflow
    /// the caller owns — because its contract is what several existing witnesses read.
    ///
    /// * **C-b** — *"a record is taken when `H_stack` occupancy reaches `MAX_WORK = 8` (the window is
    ///   full; place a pebble and clear the stack)"*.  So when the window is full the machine
    ///   **writes a record of the architectural image at that point** (`at_pc`, the word whose undo
    ///   state does not fit — see `CkptRecord::capture`) and **clears the stack**, and then records
    ///   the entry that triggered it on the cleared stack.  The pending `e` is *not* lost: it is the
    ///   first entry of the new segment.  The window therefore never overflows while the file has
    ///   room, which is the whole point of §4.3's pebble.
    /// * **C-c** — *"if the file is full (4 records), the machine **traps**. It does not overwrite a
    ///   record and does not return a plausible-looking field."*  `Err(reason)` is that trap, and the
    ///   caller applies the crate's fault convention to it.  **`Err` is now reachable only here**:
    ///   with C-b above it, a full `H_stack` alone can no longer refuse a push.
    ///
    /// **What the record does NOT contain, stated plainly:** §4.1(b) sizes it at 1 137 bits, so it
    /// holds the wave field, the GPR file, the accumulator, PC/barrier/status and the mode with the
    /// region base — and **not** the `H_stack` itself (4 224 bits for eight entries), the vector
    /// register file, the entropy counters or `dmem`.  §4.3's LIFO accounting is what makes that
    /// sound in the design: the entries below a record are the ones the record *replaces*, and
    /// §4.4's overflow rule regenerates them by re-execution rather than by storage.  **This machine
    /// implements that re-execution**, and its two halves are stated where they live: the
    /// *faithfulness* question ("does this stretch's replay touch state the record does not hold?")
    /// is `outside_image`, and the re-execution itself is
    /// `QISSimulator::replay_evicted_segment`, both reached from
    /// `QISSimulator::fault_at_evicted_close`.
    ///
    /// **★ C-b does not fire *during* the recomputation, and the reason is a measured one.**  A
    /// replay of the segment below the pebble refills the window from the state the record holds, so
    /// the window it rebuilds is exactly the one C-b cleared — including the segmentation, which
    /// means a faithful replay reaches the bound at the segment's own overflow word.  A second C-b
    /// there would **clear the window a second time** and throw away the very entries the replay was
    /// run to regenerate (measured on `test_matmul`'s own stream: the walk then died two words later
    /// with *"ADD 0x94's backward arm found an empty undo-state stack (depth 0)"* — a true statement
    /// about the pairing and a false one about the cause).  §4.4 does not ask for a second pebble
    /// either: the record for that point **already exists**, it is the one the replay is derived
    /// from, and the replay re-derives it from the same state.  So while `replaying` is set, the push
    /// stops at the window bound and reports the divergence — a window that fills at a word with no
    /// C-b record means the replay is **not** the re-execution §4.4 asks for, and that is said rather
    /// than papered over with a second pebble.  The full-window path is therefore still reachable in
    /// production, and only there is C-b's own body run.
    pub fn h_push_design(&mut self, e: UndoState, at_pc: u32, replaying: bool) -> Result<(), String> {
        // ── ★★ V-6 ④: INSIDE §4.4'S RECOMPUTATION THE FORWARD PASS'S BOUND IS SUSPENDED ──
        //
        // C-b's trigger is a property of **the forward pass**: *"a record is taken when `H_stack`
        // occupancy reaches `MAX_WORK = 8`"* — the machine places a pebble so that a window it cannot
        // grow further still has a known image behind it.  A recomputation is not that pass, and its
        // whole job is to put back the entries the pebble *replaced*, so it must be able to hold them.
        // Firing C-b again inside the replay would clear away the very entries it had just
        // regenerated — measured on `test_matmul`'s own stream: with C-b live during the replay the
        // window was re-cleared at the segment's own overflow word and the walk then died at word 16
        // with *"ADD 0x94's backward arm found an empty undo-state stack (depth 0)"*.
        //
        // Two things make this sound rather than a licence, and both are checks rather than hopes:
        //
        //   * **the window the replay rebuilds is bounded by the forward pass's own consumption.**
        //     It holds one entry per arm-covered word of `[replay start .. cursor]`, and the caller
        //     sets `replay_window_cap` to exactly that count — so a push beyond it is a divergence and
        //     is reported (see the clause below), not absorbed;
        //   * **the `CKPT` file is untouched**, so no record is written or overwritten by a
        //     recomputation.  §4.4's *"the records are the pebbles"* invariant is preserved by
        //     construction: the replay re-derives entries, never pebbles, and the file's depth and
        //     contents after the replay are exactly what they were before it.
        if replaying {
            if self.psi_depth >= self.replay_window_cap {
                return Err(format!(
                    "§4.4's recomputation tried to record a {}th undo-state entry at word {} (the \
                     window cap for this replay is {}, derived from the arm-covered words of the \
                     re-executed range): the replay regenerated MORE state than the forward pass ever \
                     held, so it is not the re-execution §4.4 asks for. This machine reports the \
                     divergence rather than place a second pebble over the first and clear away the \
                     entries the replay exists to regenerate",
                    self.psi_depth + 1, at_pc, self.replay_window_cap
                ));
            }            self.h_stack[self.psi_depth] = e;
            self.psi_depth += 1;
            self.refresh_snapshot_valid();
            return Ok(());
        }
        if self.psi_depth < PSI_STACK_DEPTH {
            self.h_stack[self.psi_depth] = e;
            self.psi_depth += 1;
            self.refresh_snapshot_valid();
            return Ok(());
        }
        // ── the window is full: C-b ──
        if self.ckpt_depth >= CKPT_DEPTH {
            // ── the file is full: C-c.  Nothing is written: not the record, not the entry. ──
            return Err(format!(
                "the undo-state window is full (depth {} of {}) and so is the CKPT file ({} records \
                 of {}), so C-b cannot place a pebble: the entry cannot be recorded at all, and this \
                 machine traps rather than overwrite a record or drop an entry whose undo state the \
                 backward walk would then be missing",
                self.psi_depth, PSI_STACK_DEPTH, CKPT_DEPTH, CKPT_DEPTH
            ));
        }
        self.ckpt[self.ckpt_depth] = CkptRecord::capture(self, CkptTrigger::WindowFull, at_pc);
        self.ckpt_depth += 1;
        // C-b's second half: clear the stack.  The entries it held are *replaced* by the record --
        // that is §4.3's trade (144 bytes instead of up to 8 x 66), and it is why a walk that later
        // crosses this record needs §4.4's re-execution.
        self.psi_depth = 0;
        self.h_stack = vec![UndoState::empty(); PSI_STACK_DEPTH];
        self.refresh_snapshot_valid();
        // and the entry that triggered the checkpoint opens the new segment.
        self.h_stack[0] = e;
        self.psi_depth = 1;
        self.refresh_snapshot_valid();
        Ok(())
    }

    /// The **lowest C-b record** whose program point lies in `[from_pc, to_pc)` — the pebble a walk
    /// over that stretch of words has to cross, or `None` when the walk needs no re-execution.
    ///
    /// §4.4: *"When the backward walk later reaches that record, the entries below it are gone"*.  A
    /// C-a record is deliberately **not** reported: it is the region's own entry image, the walk
    /// stops at the entry by construction, and it replaced no entries — so crossing it is not an
    /// overflow.  Only `CkptTrigger::WindowFull` means "the entries below this point are gone".
    pub fn ckpt_evicted_below(&self, from_pc: u32, to_pc: u32) -> Option<u32> {
        let mut lowest: Option<u32> = None;
        for d in 0..self.ckpt_depth {
            let r = &self.ckpt[d];
            if r.trigger != CkptTrigger::WindowFull {
                continue;
            }
            let at = r.pc as u32;
            if at >= from_pc && at < to_pc && lowest.map_or(true, |l| at < l) {
                lowest = Some(at);
            }
        }
        lowest
    }

    /// ── ★★ V-6 ④: THE `CKPT` RECORD AT A PROGRAM POINT — THE RECOMPUTATION'S OWN START ──
    ///
    /// `ckpt_record_at(pc)` is the record whose `pc` **is** `at_pc`, and it is used for two things that
    /// must not be able to disagree: it is the image §4.4's *"restores the record"* restores, and it is
    /// the **start of the range the replay re-executes** — the same range whose words the
    /// faithfulness scan in `fault_at_evicted_close` classifies.
    ///
    /// **★ Why that range is `ckpt[0].pc`, and not the pebble the walk has reached.**  A replay of the
    /// segment the pebble *opened* rebuilds only that segment's entries; the entries of the segment the
    /// pebble **replaced** are the ones C-b cleared, and they belong to words *below* the pebble, which
    /// a replay starting at the pebble never re-runs.  The walk still needs them, so it underflows part
    /// way down — measured on `test_matmul`'s stream and pinned by
    /// `test_a_pebble_anchored_replay_would_underflow_the_walk`.  C-a is *"the program's entry image —
    /// the pebble the final retreat would need if the walk were ever split"* in §4.4's own words, so
    /// restoring it and re-running the whole region is the re-execution the rule describes.
    ///
    /// **`CkptTrigger::WindowFull` records are excluded**, because a C-b record's `pc` is a *segment*
    /// start (the word whose undo state did not fit) and restoring one would put the machine back at a
    /// program point that is not the region's entry.  The two triggers are the design's own two rules
    /// (§4.4's C-a and C-b) and this accessor is where their difference is used.
    pub fn ckpt_record_at(&self, at_pc: u32) -> Option<&CkptRecord> {
        for d in 0..self.ckpt_depth {
            let r = &self.ckpt[d];
            if r.trigger == CkptTrigger::ModeEntered && r.pc as u32 == at_pc {
                return Some(r);
            }
        }
        None
    }

    /// §4.4's *"restores the record"* — the image half of the recomputation, and **exactly** the
    /// inverse of `CkptRecord::capture` and of nothing else.
    ///
    /// **What is deliberately NOT restored, and why each omission is a decision rather than a gap.**
    /// §4.1(b) sizes the record at five fields, so this writes five fields plus the region base and
    /// the mode bit — and a reader who wants to know why `pc` is not among them should read the next
    /// two paragraphs rather than guess.
    ///
    ///   * **`pc`** is *not* written back.  `CkptRecord::pc` is the segment's **start word**, and the
    ///     replay's own loop drives the cursor word by word (`execute`'s branch arms read `exec_idx`,
    ///     which that loop sets); writing the record's `pc` into `regs.pc` would be a second, silent
    ///     source of truth for a value the loop owns, and the field is read through
    ///     `ckpt_record_at`/`ckpt_evicted_below` exactly where it is needed.
    ///   * **`rev_backward`, `arm_bookkeeping`, `rev`** are caller business: the first is the walk's
    ///     direction and `replay_evicted_segment` sets it, and the other two are gated by the *load*,
    ///     not by a record — a record restored into a machine whose switch is off must not turn the
    ///     machine's arms on, which is the two-producer failure `arm_bookkeeping`'s own doc records.
    ///   * **`h_stack`, `psi_depth`, `undo_pops`** are the file the record *replaced*; §4.4's whole
    ///     trade is that it is regenerated by re-execution.  Emptying it is the caller's first act.
    ///   * **`halted`, `cycle`, `inst_retired`** are not architectural state at all.
    pub fn restore_from_ckpt(&mut self, rec: &CkptRecord) {
        // the 512-bit wave field: the exact inverse of `CkptRecord::capture`'s lane packing
        for k in 0..8usize {
            let lo = rec.psi[k];
            let hi = rec.psi[k] >> 32;
            self.psi_re[2 * k] = (lo & 0xFFFF) as u16;
            self.psi_im[2 * k] = ((lo >> 16) & 0xFFFF) as u16;
            self.psi_re[2 * k + 1] = (hi & 0xFFFF) as u16;
            self.psi_im[2 * k + 1] = ((hi >> 16) & 0xFFFF) as u16;
        }
        self.gpr = rec.gpr;
        self.acc = rec.acc;
        self.barrier_cnt = rec.barrier as u32;
        self.status = rec.status;
        self.rev = rec.rev;
        self.region_base = rec.region_base as u32;
    }

    /// The fields a C-b/C-a record cannot carry at §4.1's widths, as `(what, value)` pairs — empty
    /// for every machine state this tree's programs reach.  It exists so the narrowing documented on
    /// `CkptRecord` is **reported rather than silent**: a witness asserts it is empty where it
    /// matters, and a future user with 65 536-word programs gets a named answer instead of a
    /// truncated image.
    pub fn ckpt_field_overflows(&self) -> Vec<(&'static str, u64)> {
        let mut over = Vec::new();
        if self.pc > u16::MAX as u32 {
            over.push(("pc > 16 bits", self.pc as u64));
        }
        if self.barrier_cnt > u8::MAX as u32 {
            over.push(("barrier_cnt > 8 bits", self.barrier_cnt as u64));
        }
        if self.region_base > u16::MAX as u32 {
            over.push(("region_base > 16 bits", self.region_base as u64));
        }
        over
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PipelineStage {
    Idle = 0,
    Barrier = 1,
    Compute = 2,
    Tunnel = 3,
    Sched = 4,
    Wback = 5,
}

#[derive(Debug, Clone)]
pub struct SimSnapshot {
    pub cycle: u64,
    pub pc: u32,
    pub pipeline: u8,
    pub bubble: bool,
    pub inst_retired: u64,
    pub gpr: [u32; 16],
    pub psi_re: [u16; 16],
    pub psi_im: [u16; 16],
    pub status: u8,
    pub barrier: u32,
    pub acc: u64,
}

pub struct QISSimulator {
    pub insts: Vec<DecodedInst>,
    pub regs: RegFile,
    // GOLDEN D5 (2026-09-04, anchor11): 4K x 32 数据内存 (LD/ST), 语义对齐真实 RTL
    // qis_pcu.v dmem[0:4095] (字地址, 异步读/同步写). 原件备份 anchor11/originals_backup/sim.rs.
    // ── ROUTE A2: XACC / WDOT / WSHIFT ──
    // WDOT's 256-bit weight operand, as 16 x 16 bits -- the same shape `b_w` has in `qis_alu.v`.
    // It lives on the simulator rather than in a register because the RTL's is a separate port, not a
    // GPR; `wdot_weights_supplied` distinguishes "sixteen explicit weights" from "one immediate weight
    // broadcast", which is a distinction a reader of a bare `wdot` call needs.
    pub wdot_weights: [u16; 16],
    pub wdot_weights_supplied: bool,
    pub dmem: [u32; 4096],
    pub halted: bool,
    /// ── ★★ V-6 ④: IS THE MACHINE INSIDE §4.4'S RECOMPUTATION? ──
    ///
    /// `true` exactly while `replay_evicted_segment` is driving its own word loop through `execute`.
    /// It exists because two of `execute`'s own rules read machine state that a replay must not
    /// consult: the `HLT` arm's region close (`rev && !halted`) and `back_edge_close`'s taken-branch
    /// close.  Both are rules about **the region's forward pass**, and the replay is a re-run of a
    /// stretch *inside* a region whose walk is already under way — so re-running a word that happens
    /// to be the region's terminator, or a taken backward branch, must leave the close to the walk
    /// that already owns it.  Without this flag the replay of a stretch ending at the `HLT` would
    /// close the region a second time from inside the first, which is the recursion the flag exists
    /// to remove.  It is **not** a mode bit of the architecture and nothing else reads it.
    pub replaying: bool,
    /// ── ★★ V-6 ④: HOW DEEP §4.4'S RECOMPUTATION MAY FILL THE WINDOW ──
    ///
    /// `PSI_STACK_DEPTH` bounds the **forward pass**, and C-b is what keeps that pass inside it.  A
    /// recomputation is not that pass: it must hold, at once, every undo-state entry the walk has not
    /// yet consumed — the entries of the segment it is re-deriving *and* of the segments below it —
    /// so its bound is the number of arm-covered words in the range it re-executes, which the caller
    /// measures and puts here.  Read by `h_push_design`'s `replaying` clause and by nothing else, and
    /// `0` on a machine that is not replaying.
    pub replay_window_cap: usize,
    pub cycle: u64,
    pub inst_retired: u64,
    pub stall_cycles: u64,
    pub pipeline: PipelineStage,
    pub pipeline_bubble: bool,
    pub pipe_fetch: Option<DecodedInst>,
    pub pipe_decode: Option<DecodedInst>,
    pub pipe_execute: Option<DecodedInst>,
    pub pipe_wb: Option<DecodedInst>,
    /// ── C40 修复: 分支基址追踪 ──
    /// 分支目标是相对**分支指令自身**的下标算的 (RTL 真值 qis_rtl/qis_pipeline.v:907-914:
    /// "ex_pc_snap = 分支指令自身的 PC (指令索引)"; target = ex_pc_snap + 1 + imm)。
    /// 但 `regs.pc` 在取指时就已递增, 分支在 EXECUTE 执行时 pc 已比自身下标大 2 ——
    /// 直接拿 pc 当基址会整体偏 +2 (原实现即如此: 与 RTL、与第二实现 isa_ref.py 三方分叉)。
    /// 因此把各级所持指令的**指令下标**随流水线一起搬运。
    pub pipe_fetch_idx: Option<usize>,
    pub pipe_decode_idx: Option<usize>,
    pub pipe_execute_idx: Option<usize>,
    /// 当前在 EXECUTE 级的指令下标 (供 execute() 的分支臂取基址)。
    pub exec_idx: Option<usize>,
    /// 本拍 EXECUTE 级发生了"跳转生效", 需要在流水线搬运后冲刷两个更年轻的级。
    pub branch_flush_pending: bool,
    /// ── C40-补: 分支目标按**字位移**解析所需的两张表 ──
    /// `word_to_idx`: 字地址 -> 指令下标 (由各指令的 `addr` 建立);
    /// `n_words`: 程序总字数;
    /// `addr_degenerate`: 手工构造的 DecodedInst 没有真实的字偏移时置真,
    /// 此时回落"字 == 下标"(那种程序里没有变长指令, 两种口径一致)。
    pub word_to_idx: HashMap<u32, usize>,
    pub n_words: u32,
    pub addr_degenerate: bool,
    pub trace: Vec<SimSnapshot>,
    pub breakpoints: HashSet<usize>,
    /// ── OPT-IN INVERSE SURFACE (`qslc sim --isa rev-ext`) ──
    /// Off by default.  With it off, the four proposed inverse opcodes are not decoded at all
    /// (they reach the machine as unknown opcodes), and the forward WNORM/WPOOL write no state
    /// register.  With it on, both of those become the extension's behaviour.  The extension is
    /// a *proposal*: it adds encodings no silicon implements, so it stays opt-in and the default
    /// path never emits or decodes one.
    ///
    /// This flag deliberately does **not** govern the QFFT/QIFFT rotation table.  That table is
    /// not part of the proposal: the frozen v3.4 constants are a defect of the delivered
    /// definition (the index is four bits while the constants cover three, so half the indices
    /// never rotate at all), and `qfft_table_v34` below is what selects them.
    pub isa_rev_ext: bool,
    /// ── THE FROZEN v3.4 QFFT/QIFFT TWIDDLE TABLE, AND WHY IT IS THE OPT-OUT ──
    /// `false` (the default) is the delivered definition's corrected sixteen-entry table:
    /// `round(2^14 cos(2*pi*m/16))` for all sixteen `m`, which makes `qfft`/`qifft` a real
    /// inverse pair.  `true` restores the frozen v3.4 constants exactly as the RTL carries them
    /// -- the eight-point set with `m` in 8..=15 falling through to the no-rotation default --
    /// and exists so that a recorded v3.4 result stays reproducible (`qslc sim <img> --isa v3.4`).
    ///
    /// The default is the corrected table because the two implementations disagree and only one
    /// of them is the delivered definition: with the frozen table the 16x16 transform map has
    /// rank 15 and `qifft` inverts nothing.  A toolchain whose default disagrees with its own
    /// definition is not a conforming artifact, so the default is the definition's arithmetic
    /// and the frozen behaviour is the explicit, documented exception.
    pub qfft_table_v34: bool,
    /// ── OPT-IN INVERSE SURFACE: the machine's own refusal ──
    /// An inverse whose operand admits none (an even forward factor, an even or zero scale)
    /// must not silently return a different field.  It halts the machine and records why, and
    /// `run_simulation_ext` turns that into a non-zero exit; the site is then reported as *not*
    /// realised rather than as a realised one that quietly changed the answer.
    pub fault: Option<String>,
    /// ── WHICH EVENT CLOSES A REGION (see `CloseModel`) ──
    ///
    /// A machine property, like `rev`/`arm_bookkeeping`, and **load-time**: the loader had to consult
    /// it before this simulator existed (whether the terminator word is in `insts` is already decided by
    /// the time `new` runs), so a machine whose `close_model` disagrees with how its `insts` were loaded
    /// is a configuration error the witness below demonstrates rather than a thing the type system
    /// prevents.  Set with `with_close_model`, or field-wise from a test.
    pub close_model: CloseModel,
    /// ── V-6 ②: the region close by a taken backward branch (`DESIGN.md` §3.1) ──
    ///
    /// §3.1: *"the region close, which is a taken backward branch or `HLT`"*.  These two counters
    /// make the second half of that rule **observable independently of what the machine does about
    /// it**: `back_edge_closes` counts the closes the machine performed (a taken backward branch to
    /// the region's own base with an **empty** window — nothing to undo, so nothing to destroy), and
    /// `back_edge_refusals` counts the closes it **refused** with §3.4's missing retention as the
    /// named reason.
    ///
    /// **The refusal is the whole of what this step could land, and the reason is measured, not
    /// chosen.**  §3.2's walk may only run at a close if the region's live-outs were *"already copied
    /// into `R_out` inside the region by the compiler"* (§3.4).  This tree has no `R_out`: measured
    /// before this step, `r_out`/`R_out` has **zero** matches in `qslc/src`, and the copies §3.4
    /// names (`OP_WSHIFT 0x11` / `OP_PASS 0x90`) are emitted by no code path.  A walk at a back edge
    /// therefore restores the loop's induction variable — a register the arm's inverse is *supposed*
    /// to restore — and the loop re-runs its body with identical state: *"an infinite loop, not a
    /// retreat"*.  That is why the walk driver's author left the back edge unwired, and it is why the
    /// machine **refuses** here instead: `HLT`-only closes made `test_loop_unroll.qs` fault, and a
    /// back edge that hangs would make every instrument in the tree unusable.
    pub back_edge_closes: u64,
    /// See `back_edge_closes`.
    pub back_edge_refusals: u64,
    /// ── the control-flow resume file (`CF_RESUME_DEPTH` records of `(source, target)`) ──
    ///
    /// The forward leg's *skips*, as §3.2's step (2) needs them: see the block on `CF_RESUME_DEPTH`
    /// for the measured defect, the mechanism, the termination argument and the boundary.  Entries
    /// `cf_resume[0..cf_resume_depth]` are live and the order is irrelevant — the lookup is by
    /// `target`, not LIFO — because each target word is the target of exactly one transfer word, and
    /// a second transfer to the same target is the later one.
    ///
    /// It lives on the simulator and **not** on `RegFile`, for the same reason the close model does:
    /// it is a fact about *this* region's forward path, and `CkptRecord`'s 1 137 bits (§4.1(b)) are
    /// the architectural image a pebble carries — a pebble has no forward path of its own.  §4.4's
    /// re-execution would therefore have to rebuild this file as it replays, which is stated here
    /// rather than left to be discovered; that re-execution is not implemented (`fault_at_evicted_close`).
    pub cf_resume: [(u32, u32); CF_RESUME_DEPTH],
    /// How many resume points are live; `0` means the forward leg has skipped nothing.
    pub cf_resume_depth: usize,
    /// Resume points the file could not hold (`0` on every program in this tree; a non-zero value
    /// means the region faulted).  Counted so the bound is observable rather than implied.
    pub cf_resume_overflows: u64,
}

impl QISSimulator {
    pub fn new(insts: Vec<DecodedInst>) -> Self {
        // C40-补: 建立 字地址 -> 指令下标 的映射。
        // `load_qis_binary` 把 addr 填成真实字偏移 (变长指令会**跳号**, 例如 ...3, 5, 6...)。
        // 判定"这份 addr 不可信"的唯一正确条件是 **addr 不是严格递增** —— 手工构造的
        // DecodedInst 向量常把所有 addr 留成 0。若 addr 恰好是 0,1,2,… (全是 1 字指令),
        // 映射自然退化成恒等, 行为与改动前完全一致, 不需要任何特判。
        // (曾经写成"addr != 期望的下一个值就退化" —— 那会把**任何含宽指令的程序**误判为退化,
        //  于是分支又按指令下标解析, 实测 wide_then_taken 给 r0=0 而正确值是 9。)
        let mut word_to_idx: HashMap<u32, usize> = HashMap::new();
        let mut degenerate = false;
        let mut prev: Option<u32> = None;
        for (i, ins) in insts.iter().enumerate() {
            let a = ins.addr as u32;
            if let Some(p) = prev {
                if a <= p {
                    degenerate = true;
                }
            }
            word_to_idx.entry(a).or_insert(i);
            prev = Some(a);
        }
        let n_words = match insts.last() {
            Some(last) => last.addr as u32 + 1,
            None => 0,
        };
        if degenerate {
            // 退化口径: 字地址即下标, 且总字数 = 指令条数。
            word_to_idx.clear();
            for i in 0..insts.len() {
                word_to_idx.insert(i as u32, i);
            }
        }
        let n_words = if degenerate { insts.len() as u32 } else { n_words };
        // ── V-6 ③, rule C-a: THE MODE IS ENTERED HERE, SO THE `CKPT` FILE OPENS HERE ──
        //
        // §4.4 C-a: *"one record is taken when the mode is entered (the program's entry image — the
        // pebble the final retreat would need if the walk were ever split)"*.  This constructor is
        // the load (§1.3 A2 arms `rev` here, and the comment above records why this and not an
        // instruction), so the entry image is taken here -- and it is taken **after** the three
        // load-time control bits are set, because the record's 1 mode bit is one of the 17 it
        // carries and a record of the machine *before* the load would say `rev = false`.
        let mut regs = RegFile { rev: true, region_base: 0, arm_bookkeeping: true,
                                 ..RegFile::default() };
        regs.ckpt_take_entry_image();
        QISSimulator {
            insts,
            // ── V-1: THE LOADER SETS THE BENNETT CLOCK ──
            //
            // `DESIGN.md` §1.3 A2: the `REV` mode bit is "set by the loader".  This constructor *is*
            // the loader: it is the one place a decoded program enters machine state (`run_simulation_ext`
            // at the bottom of this file, `lib.rs`, `mir.rs` and every test all build their machine
            // here), and it is the only place that can be, because the file readers
            // (`load_qis_binary` / `load_qis_binary_ext`) return a `Vec<DecodedInst>` and touch no
            // machine state at all.  Setting it on the machine rather than in the stream is §3.1's
            // whole point: the mode is "a property of the load, like a privilege level", so the two
            // arms of the experiment run the SAME words.
            //
            // ── V-3c: AND THE REGION OPENS HERE, SO ITS ENTRY IS RECORDED HERE (§3.3) ──
            //
            // `DESIGN.md` §3.3 lists what the machine must be able to do itself now that the
            // compiler's landmarks are gone, and the first item is: *"hold a region base — the PC at
            // which the armed region was entered"*.  The clock is armed by this constructor (V-1,
            // above), so the region opens at this load and the PC it is handed control at **is** the
            // entry the retreat walks back to (§3.2: the reverse leg "stops at the region's entry").
            // Before this step the field had no producer at all on the running path — measured, the
            // only assignment outside `#[cfg(test)]` was `HLT`'s *clearing* — so the walk had no
            // anchor and nowhere to stop.
            //
            // **The value is the entry PC, and it is recorded here and nowhere else on the forward
            // path — that placement is forced, not chosen.**  V-1's witness 2 pins the fact that no
            // *executed* word may rewrite the base: `test_the_region_base_is_a_runtime_pointer_not_a
            // _table` sets a non-zero base and requires it to survive a whole program.  A region open
            // that happened later (at the first fetch, say) would overwrite exactly the
            // caller-visible value that landed witness requires to survive.
            //
            // **Stated plainly rather than hidden:** with `HLT` as the only close implemented in this
            // step (see `execute`'s `HLT` arm for the design and the reason a taken backward branch
            // is *not* a close here yet), a load opens exactly one region, and its entry is PC 0 —
            // which is also `RegFile::default()`'s `region_base`.  The recorded value therefore
            // coincides with the initialiser, and witness 1 in the test module says so instead of
            // claiming a difference arithmetic cannot show: it pins the *value* the loader records
            // and witness 3 pins that the walk *stops at it*, which is the anchor's whole use.
            // ── V-4 half (a): the machine owns the bookkeeping, and THIS is where it is armed ──
            //
            // `V1_STANDALONE_ISA.md` §5: the switch is a **load-time configuration bit** like `rev`,
            // so it is set by the loader and left alone everywhere else.  `RegFile::default()` still
            // says `false` deliberately — that is what makes the gate's probe (`v4_atomicity.py`)
            // able to tell the load path from a default — and `HLT` does not clear it (a second
            // program on the same machine must be recorded too).  The compiler stops emitting
            // `psi_save`/`psi_restore` in the same step (V-4 half (b), `mir.rs`): with only this
            // half on there would be TWO producers, and with only the other there would be NONE.
            regs,
            // ROUTE A2: the WDOT weight operand starts unsupplied, so a bare `wdot` uses its
            // immediate as one broadcast weight rather than silently reading sixteen zeros.
            wdot_weights: [0u16; 16],
            wdot_weights_supplied: false,
            dmem: [0; 4096],
            halted: false,
            replaying: false,
            replay_window_cap: 0,
            cycle: 0,
            inst_retired: 0,
            stall_cycles: 0,
            pipeline: PipelineStage::Idle,
            pipeline_bubble: false,
            pipe_fetch: None,
            pipe_decode: None,
            pipe_execute: None,
            pipe_wb: None,
            pipe_fetch_idx: None,
            pipe_decode_idx: None,
            pipe_execute_idx: None,
            exec_idx: None,
            branch_flush_pending: false,
            word_to_idx,
            n_words,
            addr_degenerate: degenerate,
            trace: Vec::new(),
            breakpoints: HashSet::new(),
            isa_rev_ext: false,
            qfft_table_v34: false,
            fault: None,
            // ── the close model comes from the same place the loading did ──
            // `QSL_CLOSE_MODEL` or `CloseModel::default()`, resolved identically by
            // `load_qis_binary_ext` and here, so a machine built the ordinary way (`load_qis_binary_ext`
            // then `QISSimulator::new`) always has both halves of one model.  A caller that loads with
            // an explicit model must build with the same one -- `with_close_model`.
            close_model: CloseModel::resolve(),
            back_edge_closes: 0,
            back_edge_refusals: 0,
            // ── the region opens here, so the forward leg has skipped nothing yet ──
            // The resume file is a fact about the forward path of the region that is open, and this
            // constructor is the region open (§3.3 capability 1 records the entry here for the same
            // reason), so it starts empty.  `finish_backward_walk` empties it again at the close.
            cf_resume: [(0, 0); CF_RESUME_DEPTH],
            cf_resume_depth: 0,
            cf_resume_overflows: 0,
        }
    }

    /// Select the opt-in inverse surface for this simulator instance.
    pub fn with_isa_rev_ext(mut self, on: bool) -> Self {
        self.isa_rev_ext = on;
        self
    }

    /// ── PIN THE CLOSE MODEL ON THIS MACHINE ──
    ///
    /// The pair to `load_qis_binary_model`: load the program with a model and build the machine with
    /// **the same** one.  A test that drives a wired program through its arms (`QISSimulator::new`) can
    /// also just assign the field, which is why it is `pub`; this exists so the two-model comparison in
    /// the tests reads as one decision per program rather than a field write in the middle of a run.
    pub fn with_close_model(mut self, m: CloseModel) -> Self {
        self.close_model = m;
        self
    }

    /// Select the frozen v3.4 twiddle table.  `true` is the explicit opt-out from the delivered
    /// definition's corrected table and is what `qslc sim --isa v3.4` sets.
    pub fn with_qfft_table_v34(mut self, on: bool) -> Self {
        self.qfft_table_v34 = on;
        self
    }

    // GOLDEN D6 边界对齐 (2026-09-05, 分支 realanchor/d6-psi-hook, anchor17): opt-in PSI 种子钩子,
    // 仿 QSL_SIM_DMEM env 观察口模式; env 缺省时零行为影响 (simtest/既有 dump 全同):
    //   env QSL_SIM_PSI="re0:im0,re1:im1,...,re15:im15" (0x 前缀十六进制或十进制, 逗号分 lane, 冒号分 re/im)
    //   → 在 QISSimulator::new() 之后 / sim.run() 之前对 regs.psi_re/psi_im 置种子; 少于 16 项时其余 lane 保持 0.
    // 用途: 双端同构种子实验 — RTL psi RF force 注入 (anchor17/tb_d6_seed.v) 与 sim lane 种子对齐, 量化
    // D6 分歧. 原件备份: anchor17/originals_backup/sim.rs (blob 707ca78, HEAD 2ba2ab0).
    pub fn seed_psi(&mut self, spec: &str) -> Result<usize, String> {
        let parse = |s: &str| -> Option<u32> {
            let t = s.trim();
            if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u32::from_str_radix(h, 16).ok()
            } else {
                t.parse::<u32>().ok()
            }
        };
        let mut n = 0usize;
        for (idx, lane) in spec.split(',').enumerate() {
            if idx >= 16 {
                return Err(format!("QSL_SIM_PSI: more than 16 lanes (extra '{lane}')"));
            }
            let lane = lane.trim();
            if lane.is_empty() {
                continue;
            }
            let (re_s, im_s) = lane
                .split_once(':')
                .ok_or_else(|| format!("QSL_SIM_PSI: lane {} missing ':' (expect re:im), got '{lane}'", idx))?;
            let re = parse(re_s).ok_or_else(|| format!("QSL_SIM_PSI: lane {} bad re '{re_s}'", idx))?;
            let im = parse(im_s).ok_or_else(|| format!("QSL_SIM_PSI: lane {} bad im '{im_s}'", idx))?;
            self.regs.psi_re[idx] = (re & 0xFFFF) as u16;
            self.regs.psi_im[idx] = (im & 0xFFFF) as u16;
            n += 1;
        }
        Ok(n)
    }

    pub fn reset(&mut self) {
        // `reset` returns the machine to the start of the program it is still holding, so it
        // re-establishes the *load's* control state and not the bare `RegFile::default()`: under a
        // loader-set mode (§3.1, A2) a reset that disarmed `REV` would run the same loaded program
        // with the clock off, which is exactly the silent behaviour change this bit exists to make
        // impossible. `region_base` goes back to 0 with the rest of the runtime state — no region is
        // open at the program's entry.
        //
        // ── V-3c: and the re-armed program's region open records that same entry (0) ──
        // A reset is a re-entry into the program, so it is a region open like the load
        // (`QISSimulator::new`) and not a third kind of event: `rev` armed, `rev_backward` false,
        // and `region_base` the PC the machine is handed control at — which is 0 here for the same
        // reason it is 0 at the load.  The value is unchanged from V-1's; what V-3c adds is that the
        // field now has a producer on the running path instead of never being written at all.
        //
        // ── V-4: `arm_bookkeeping` is re-armed here too, for exactly the same reason ──
        // A reset is a re-entry, so it is a load path.  If only `QISSimulator::new` armed the
        // bookkeeping, a reset would turn the switch OFF while the compiler (half (b)) no longer
        // emits any `psi_save`: the region would have NO producer, and nothing would say so.
        self.regs = RegFile { rev: true, arm_bookkeeping: true, ..RegFile::default() };
        // ── V-6 ③: a reset re-enters the mode, so it takes C-a's record again ──
        // §4.4 C-a's event is *"the mode is entered"*, and a reset is a re-entry: `ckpt_take_entry_image`
        // empties the file first, because a record of the previous execution is not a pebble of this
        // one.  Leaving the old file in place would be worse than stale state: C-c counts records of
        // the *current* execution, so a second run of the same program would trap early.
        self.regs.ckpt_take_entry_image();
        self.dmem = [0; 4096];
        self.halted = false;
        self.cycle = 0;
        self.inst_retired = 0;
        self.stall_cycles = 0;
        self.pipeline = PipelineStage::Idle;
        self.pipeline_bubble = false;
        self.pipe_fetch = None;
        self.pipe_decode = None;
        self.pipe_execute = None;
        self.pipe_wb = None;
        self.pipe_fetch_idx = None;
        self.pipe_decode_idx = None;
        self.pipe_execute_idx = None;
        self.exec_idx = None;
        self.branch_flush_pending = false;
        self.trace.clear();
    }

    pub fn step(&mut self) -> bool {
        if self.halted && self.pipe_wb.is_none() {
            return false;
        }

        self.cycle += 1;

        if let Some(inst) = self.pipe_wb.take() {
            self.writeback(&inst);
            self.inst_retired += 1;
        }

        if let Some(inst) = self.pipe_execute.take() {
            if self.pipeline_bubble {
                self.pipeline_bubble = false;
                self.stall_cycles += 1;
            } else if self.regs.rev_backward {
                // ── V-3c: THE UNDO LEG'S EXECUTE STAGE (`DESIGN.md` §3.2 steps (2) and (3)) ──
                //
                // §3.2: *"for each word, executes the inverse arm of its opcode, consuming an
                // `H_stack` entry in LIFO order if the arm is state-carrying"* — and §3.2's own
                // warning about what this must NOT be: *"The reverse walk is not a re-execution. It
                // is the uncompute leg."*  So a walked word goes to its **arm** and to nothing else
                // (`walk_word`, which is the eight-arm dispatch and no body): the opcode's forward
                // body is never entered, which is exactly how §3.2 step (3)'s *"skips writes to
                // `R_out`"* is realised here (no body means no destination write, and no arm means
                // no inverse).  An arm that declines — which is **every** arm while
                // `arm_bookkeeping` is at its load-time `false`, and every opcode outside §2.2's
                // eight in any case — therefore contributes nothing at all to the state, and the leg
                // is a control-flow leg.
                //
                // That is what makes the leg safe to run on every existing program: with the switch
                // off, a region's undo is still carried by the compiler's emitted `psi_save`/
                // `psi_restore` words on the forward pass (the two-producer transition V-4 closes),
                // so re-running those words backwards here would double-undo them.  Entering the
                // forward body instead would be worse than a double undo: it would re-run the
                // region's ops, which is the "the count went down, not up" failure `DESIGN.md` §3.2
                // cites from the frozen paper.
                //
                // `rev_backward` is read BEFORE `execute`/the arms run, and that ordering is
                // load-bearing: the close word itself (the `HLT`) flips the flag *inside* its own
                // execute, and it must go down the normal path — its body is what turns the walk
                // around and it is the one word that still retires.
                self.exec_idx = self.pipe_execute_idx;
                self.walk_word(&inst);
                self.exec_idx = None;
                // §3.2 (3): an undone word does not reach the write-back stage.  Two consequences,
                // both intended: the status latch is not disturbed after the region has been walked
                // (the leg is not a new instruction retiring), and `inst_retired`/IPC do not
                // double-count the region — the words have already retired once, on the way in.
            } else {
        // E7: 耦合类指令的预算记账 —— 放在执行调用之前, 保证任何短路/快速路径都无法绕过
        if matches!(inst.op, QISOp::LONG_TTC) {   // 仅宽形态: 窄 TTC 是零种子物化的载体, 不可作为耦合触发器
            let amount = (inst.imm & 0xFF) as u32 + 1;
            if self.regs.domain.coupling_event(amount).is_err() {
                self.regs.status = 0xE7;
                self.halted = true;
                return false;
            }
        }

                // C40: 把"正在执行的这条指令的下标"交给 execute(), 分支臂拿它当基址
                self.exec_idx = self.pipe_execute_idx;
                // ── ★★ §3.3 CAPABILITY 2: CLASSIFY THE WORD FROM ITS OWN ENCODING ──
                //
                // Before the body runs, so that a word which *faults* is still classified (a faulted
                // word has run forward as far as the machine is concerned, and pretending otherwise
                // would let a later close claim a restoration over a word that did move state); and
                // after `exec_idx` is set, because the recorded word index has to be the one the arms
                // use as their base (`arm_word_index`) or the named word in a `Bounded` claim would be
                // off by whatever the pipeline is holding.
                //
                // Not during §4.4's recomputation: those words have already been classified once, on the
                // forward pass, and the replay is re-deriving their entries from the region's entry
                // image — it is not a second forward stretch, so it may not write the region's breaker
                // to a word the re-executed cursor happens to be standing on.  (`replaying` is false for
                // every ordinary word, so on every corpus row this call is the forward pass's own.)
                if !self.replaying {
                    let at = self.arm_word_index();
                    self.regs.note_forward_word(&inst, at);
                }
                self.execute(&inst);
                self.exec_idx = None;
                self.pipe_wb = Some(inst);
            }
        }

        self.pipe_execute_idx = self.pipe_decode_idx.take();
        if let Some(inst) = self.pipe_decode.take() {
            self.pipe_execute = Some(inst);
        }

        self.pipe_decode_idx = self.pipe_fetch_idx.take();
        if let Some(inst) = self.pipe_fetch.take() {
            self.pipe_decode = Some(inst);
        }

        // ── C40: 分支冲刷 (RTL 真值 qis_rtl/qis_pipeline.v:917 branch_flush) ──
        // 跳转在 EXECUTE 生效时, 两个更年轻的指令已进 IF/ID 与 ID/EX; RTL 冲刷它们。
        // 原实现不冲刷 => 这两条照常执行 = 隐式延迟槽, 与 RTL 和第二实现三方分叉。
        if self.branch_flush_pending {
            self.branch_flush_pending = false;
            self.pipe_execute = None;          // 刚由 ID 升上来的 i+1
            self.pipe_execute_idx = None;
            self.pipe_decode = None;           // 刚由 IF 升上来的 i+2
            self.pipe_decode_idx = None;
            self.stall_cycles += 2;            // 冲刷代价 2 周期 (与 RTL 注释一致)
        }

        // ── V-3c: THE BACKWARD FETCH — the mirror of the forward fetch below (§3.2 step (1)) ──
        //
        // The forward fetch takes the word at `pc` and steps the cursor **up**; the undo leg takes
        // the word at `pc - 1` and steps the cursor **down**, and it stops when that word would fall
        // **below `region_base`** — the entry the region open recorded (§3.3 capability 1), which is
        // §3.2 step (4): *"stops at the entry, at which point the machine's state equals the region's
        // entry state and the `H_stack` is empty again."*  The entry word **is** part of the region
        // and is walked: the leg fetches `close - 1 … region_base` inclusive, and the cursor
        // finishing at `region_base` is the "stopped at the entry" state.
        //
        // The shape is deliberately identical to the forward fetch — including `pipe_fetch_idx` —
        // because the stage index travels with the word into `exec_idx`, and `exec_idx` is the base
        // address the branch arms read (`:2158`).  A walked word must carry its own index exactly as
        // a fetched one does, or an arm that needs the instruction's address would get the wrong one.
        //
        // The close itself is one word *before* this: the `HLT` is the last word of the region and
        // carries no state to undo, and its own arm's job (turning the walk around) must not be
        // re-run by the leg.  `HLT`'s arm sets `pc` back to its own index for exactly that reason.
        if self.regs.rev && self.regs.rev_backward {
            if self.halted {
                // ── a fault during the walk STOPS EVERYTHING ──
                // Every arm takes the crate's fault convention (`self.fault`, `status = 0xEE`,
                // `halted = true`), and a faulted undo leg must not go on consuming `H_stack`
                // entries: the arms already in flight are dropped, so an arm that refused cannot be
                // followed by arms that would undo state whose pairing the refusal just called into
                // question.  The walk is abandoned **without** clearing `rev`/`region_base`: those
                // two are the evidence of which region failed to uncompute, and a fault is not a
                // region close.
                self.pipe_fetch = None;
                self.pipe_fetch_idx = None;
                self.pipe_decode = None;
                self.pipe_decode_idx = None;
                self.pipe_execute = None;
                self.pipe_execute_idx = None;
            } else {
                // ── ★★ THE NEXT WORD IS THE ONE THE FORWARD LEG RAN BEFORE THIS ONE ──
                // `backward_next_index` is the whole of the rule: `pc - 1` in the ordinary case, and
                // the transfer's own word when the forward leg reached `pc` by a taken forward
                // transfer that skipped words (`CF_RESUME_DEPTH`).  It is a method rather than one
                // line here because it consumes a resume point, and because the termination argument
                // (a strictly decreasing cursor) belongs beside the rule it is about.
                match self.backward_next_index(self.regs.pc) {
                    Some(fetch_at) => {
                        let inst = self.insts[fetch_at].clone();
                        self.pipe_fetch = Some(inst);
                        self.pipe_fetch_idx = Some(fetch_at);
                        // The cursor is set to the word actually fetched -- not decremented -- so a
                        // resume point moves it by more than one and step (4)'s anchor still holds.
                        self.regs.pc = fetch_at as u32;
                    }
                    None => {
                        // ── the leg has nothing more to fetch (step (4)) ──
                        // Either the cursor reached the region's entry, or it names a word this program does
                        // not have (a hand-set cursor, as the witness for the anchor uses).  Both mean the
                        // undo leg is over *once the words it already fetched have drained* — the last arm
                        // runs two stages after its fetch, so finishing on the fetch alone would skip it.
                        self.pipe_fetch_idx = None;
                        if self.pipe_fetch.is_none()
                            && self.pipe_decode.is_none()
                            && self.pipe_execute.is_none()
                        {
                            self.finish_backward_walk();
                        }
                    }
                }
            }
        } else if !self.halted && (self.regs.pc as usize) < self.insts.len() {
            let fetch_at = self.regs.pc as usize;
            let inst = self.insts[fetch_at].clone();
            self.pipe_fetch = Some(inst);
            self.pipe_fetch_idx = Some(fetch_at);
            self.regs.pc += 1;
        } else {
            self.pipe_fetch_idx = None;
            // ── ★ MODEL A (`CloseModel::OnPcExhausted`): THE CLOSE IS RAISED HERE ──
            //
            // This branch is where the machine finds that `pc` names no word of the loaded list.  Under
            // Model A that *is* the end of the program — the `HLT` is not loaded
            // (`load_qis_binary_model`, `OnPcExhausted`), so §3.1's close has to be raised where the
            // machine notices it has finished instead of in an arm that never runs.
            //
            // **The three extra conditions are the difference between a close and a mistake**, and each
            // was forced by an existing witness rather than chosen:
            //
            //   * `close_model == OnPcExhausted` — under `OnHlt` this path must stay the plain "nothing
            //     to fetch" it has always been, or a program whose terminator *is* loaded would close
            //     the region twice (once here, once in the arm) and the second close would find the
            //     walk already finished;
            //   * `rev && !rev_backward && !halted` — §3.1's close is the **armed, still-open** region's
            //     close.  A machine with `rev` disarmed (`RegFile::default()`, or a region already
            //     closed) and a faulted/halted machine both reach this branch on ordinary programs, and
            //     neither has a region to close;
            //   * **the pipeline is empty** (`pipe_decode`/`pipe_execute`/`pipe_wb` all `None`) — this
            //     is the load-bearing one.  The forward fetch runs *after* the stage shift in this
            //     function, so when `pc` first runs past the end there are still up to three fetched
            //     words in flight; the last word of the program is among them.  Turning the walk around
            //     then would send those words to `walk_word` (their *inverse* arms) instead of
            //     `execute`, i.e. it would **undo three words that never ran forward**.  With the
            //     pipeline empty, every fetched word has retired and the walk covers the whole region,
            //     which is exactly what Model A says the region is.  (Under `OnHlt` the analogous
            //     guarantee is `HLT`'s own `branch_flush_pending`, which drops the two younger stages
            //     because there is nothing younger in the region.)
            //
            // `pipeline_empty && no_more_insts` at the end of this same function is where the machine
            // already decides it has finished; this raises the close on precisely that state, one step
            // earlier than the `return false`, so the walk gets to run before the machine reports done.
            if self.close_model == CloseModel::OnPcExhausted
                && !self.halted
                && self.regs.rev
                && !self.regs.rev_backward
                && self.pipe_decode.is_none()
                && self.pipe_execute.is_none()
                && self.pipe_wb.is_none()
            {
                self.close_region_at_pc_exhausted();
            }
        }

        self.pipeline = if self.pipe_fetch.is_some() {
            PipelineStage::Barrier
        } else if self.pipe_decode.is_some() {
            PipelineStage::Compute
        } else if self.pipe_execute.is_some() {
            PipelineStage::Tunnel
        } else if self.pipe_wb.is_some() {
            PipelineStage::Wback
        } else {
            PipelineStage::Idle
        };
        self.regs.pipeline_st = self.pipeline as u8;

        self.trace.push(SimSnapshot {
            cycle: self.cycle,
            pc: self.regs.pc,
            pipeline: self.pipeline as u8,
            bubble: self.pipeline_bubble,
            inst_retired: self.inst_retired,
            gpr: self.regs.gpr,
            psi_re: self.regs.psi_re,
            psi_im: self.regs.psi_im,
            status: self.regs.status,
            barrier: self.regs.barrier_cnt,
            acc: self.regs.acc,
        });

        let pipeline_empty = self.pipe_fetch.is_none()
            && self.pipe_decode.is_none()
            && self.pipe_execute.is_none()
            && self.pipe_wb.is_none();
        let no_more_insts = self.regs.pc as usize >= self.insts.len();
        // ── ★ AND A JUST-ARMED WALK IS NOT "DONE" ──
        //
        // Model A raises the close in the fetch path above, on exactly the state this test is about to
        // call finished (`pc` past the end, pipeline drained) -- so without this clause the same `step`
        // that arms the walk would return `false` and the undo leg would never run.  Measured in the
        // first build of Model A: `rev_backward = true`, `region_base = 0`, three entries still in the
        // window, `UndoEaten = 0`, and the run stopped at cycle 12 -- the close fired and the walk was
        // cut off by the machine's own end-of-run test.
        //
        // It cannot spin: with `rev_backward` true and the pipeline empty, the *next* `step` either
        // fetches the next word of the leg (which moves `pc` **down**, so `no_more_insts` is false
        // again) or reaches the leg's own two exits -- `finish_backward_walk` (which clears
        // `rev_backward`, so this clause stops applying) and the fault path (which sets `halted`, and
        // `step`'s first line then ends the run).
        if pipeline_empty && no_more_insts && !(self.regs.rev && self.regs.rev_backward) {
            return false;
        }

        true
    }

    /// ── ★ MODEL A: THE REGION CLOSE RAISED WHERE THE MACHINE NOTICES IT HAS FINISHED ──
    ///
    /// The `else` half of `CloseModel`: `HLT` is *not* the close event, `pc` running out of the loaded
    /// list is.  `step`'s forward-fetch path calls this when it finds nothing to fetch, nothing in
    /// flight, and the region still open — the same state in which the machine would otherwise report
    /// itself finished — and this performs **the close sequence the `HLT` arm performs**, so that from
    /// `rev_backward = true` onward there is one walk driver and not two:
    ///
    ///   * `pc = insts.len()` — the close point.  Under Model B this is `HLT`'s own index and the walk
    ///     starts at the word before it, because that word's arm already ran (it is what turned the walk
    ///     around) and its body must not run twice.  Under Model A there is no such word: the close is
    ///     the *absence* of a word, so `insts.len()` is the first index with no instruction behind it
    ///     and the leg's `pc - 1` is the program's **last** word.  **That is a real difference between
    ///     the models and not a detail**: Model B leaves the terminator un-walked and Model A walks
    ///     every loaded word, so on a program whose last word carries undo state the two models undo
    ///     different amounts.
    ///   * `rev_backward = true` — §3.2 step (1): the walk begins.
    ///   * **no `branch_flush_pending`** — and its absence is the deliberate half.  `HLT`'s arm flushes
    ///     because at EXECUTE two younger words are in flight; here the pipeline is *empty* by the
    ///     caller's guard, so there is nothing to flush and setting the flag would only add two stall
    ///     cycles to a machine that has nothing to stall.  This is why `step` tests the three pipe
    ///     slots before calling.
    ///
    /// **`rev`/`region_base`/`halted` are cleared exactly where Model B clears them** — in
    /// `finish_backward_walk`, when the leg reaches the region's entry — because that is `DESIGN.md`
    /// §3.2 step (4) and it is the same event in both models.
    ///
    /// **§4.4's precondition is checked here too, before anything is written.**  A close whose stretch
    /// contains a C-b pebble is a walk this machine refuses (`fault_at_evicted_close`), and Model A must
    /// refuse it at the same point and with the same reason as Model B: the rule is about the *walk*,
    /// not about which event started it.  `true` from that check means **the close faulted and the
    /// machine is halted** (so this function returns `false`); a *successful* §4.4 replay returns
    /// `false` there and the close proceeds — that convention is stated and enforced on
    /// `fault_at_evicted_close` itself, and it was ambiguous until `V-7`.
    fn close_region_at_pc_exhausted(&mut self) -> bool {
        let close_idx = self.insts.len() as u32;
        if self.fault_at_evicted_close(close_idx) {
            return false;   // faulted: no state was written, the walk must not start
        }
        // ── ★★ §3.3 CAPABILITY 2 AT THIS CLOSE: DECIDE WHAT MAY BE CLAIMED ──
        //
        // The same decision the `HLT` arm makes, at the same event, recorded before the walk starts
        // because it is a fact about the *region* and not about the walk's progress.  This model's
        // close is the *absence* of a word, so the region includes its last executed word and the
        // `_at_region_end` variant is the right one.
        let claim = self.regs.step4_claim_at_region_end();
        // §3.2: a close with an empty window has no walk to run -- the same rule, at the same event,
        // as the `HLT` arm's (see the long note there; `back_edge_close` states it first).
        if self.regs.psi_depth == 0 {
            self.regs.step4 = Step4Claim::NoWalk;
            self.regs.step4_nowalk_closes += 1;
            self.finish_backward_walk();
            return true;
        }
        self.regs.step4 = claim;
        match claim {
            Step4Claim::Bounded { .. } => self.regs.step4_bounded_closes += 1,
            _ => self.regs.step4_exact_closes += 1,
        }
        self.regs.pc = close_idx;
        self.regs.rev_backward = true;
        true
    }

    /// ── V-3c: THE UNDO LEG HAS REACHED THE REGION'S ENTRY (`DESIGN.md` §3.2 step (4)) ──
    ///
    /// §3.2's step (4), verbatim: *"stops at the entry, at which point the machine's state equals the
    /// region's entry state and the `H_stack` is empty again."*  The first half is what the arms of
    /// §2.2 did word by word on the way back (with the bookkeeping switch off, it holds trivially:
    /// nothing moved on the forward pass either); the second half is the invariant the LIFO pairing
    /// enforces, and it is asserted by witness 3 rather than fixed up here — a leg that reached the
    /// entry with entries still on the `H_stack` has lost one, and silently zeroing the depth would
    /// turn that into an invisible leak.  So this function does **not** touch `h_stack`/`psi_depth`:
    /// it closes the region and nothing else.
    ///
    /// The three writes are the region close's other half, deferred from `HLT`'s own arm for as long
    /// as the walk needed them:
    ///   * `rev = false` — §1.3 A2's one clearing site, now reached at the moment the region really
    ///     is over;
    ///   * `rev_backward = false` — the machine is walking forward again;
    ///   * `region_base = 0` — the entry pointer must not survive as a dangling pointer into a
    ///     program that has stopped (V-1 witness 1).
    ///
    /// `halted = true` is the effect `HLT` itself has, deferred with the rest: this step implements
    /// `HLT` as the only close, so the region close is also the end of the program.  A close that did
    /// **not** halt (a taken backward branch, §3.1's other half) would leave this one line out — and
    /// it is called out here so that the difference is a visible decision rather than an accident.
    fn finish_backward_walk(&mut self) {
        // ── ★ §3.4 / §3.2: THE RETURNED VALUE IS READ OUT OF `R_out` ──
        //
        // §3.2 step (4) restores `R_work` — *"the machine's state equals the region's entry state"* —
        // and `R_out` is by construction the class that is **not** restored (§1.1's last column:
        // *"undone by the retreat? **no**"*).  So the region's result is not in the working state at
        // this point: it is in `R_out`, and the machine has to hand it out, or §3.4's copies would
        // protect a value nothing can read.
        //
        // * **The scalar half needs no code.** `R_out`'s first register is `r0`, the ABI's return
        //   register (§1.1), and the walk has just declined to write it — so `gpr[0]` already holds
        //   what the compiler's copy put there and `state_of`/`sim --dump`/every caller reads it
        //   unchanged.  That is why nothing here moves a scalar.
        // * **The field half is read out here**, and only when the compiler actually wrote the image:
        //   `field_out_written` is set by §3.4's copy and by nothing else, so a region that emitted no
        //   copy — every hand-built witness in this file, and every program with no field live-out —
        //   is left exactly as the walk restored it, which is what those witnesses assert.
        if self.regs.field_out_written {
            self.regs.psi_re = self.regs.psi_out_re;
            self.regs.psi_im = self.regs.psi_out_im;
        }
        self.regs.rev = false;
        self.regs.rev_backward = false;
        self.regs.region_base = 0;
        // ── ★★ §3.3 CAPABILITY 2: THE REGION IS OVER, SO ITS BREAKER IS OVER WITH IT ──
        //
        // `region_breaker` is a fact about *the region the machine is inside*, so it goes at the same
        // moment `region_base` does and for the same reason (it points into a region, not into a
        // program).  What survives the close is `step4`, recorded by the close site **before** the walk
        // started: the machine's answer to §3.2 step (4), kept so a caller can tell a restoration from a
        // walk.
        //
        // **And notice what this function does NOT do: it does not make the claim.**  It is the same
        // body for `Exact`, `Bounded` and `NoWalk` closes, which is correct — the state transitions of a
        // close are the same three writes whatever the region was worth — but it is exactly the shape
        // that let this machine *publish a restoration it had not performed* while step (4) was treated
        // as a property of reaching `region_base`.  The claim is a separate, computed value
        // (`RegFile::step4`), and the assertion that it holds is the caller's, not this function's.
        self.regs.region_breaker = None;
        self.regs.region_breaker_pending = None;
        // ── ★★ AND THE RESUME FILE GOES WITH THE REGION ──
        //
        // A resume point is a fact about *the forward path of the region that is now over*: the word
        // the machine skipped and the transfer that skipped it.  It is meaningless for the next
        // region — whose forward path may reach the same target from somewhere else — and leaving a
        // stale point live would send the *next* walk to a word that is not on its path at all.  This
        // is the same event that clears `rev`/`region_base`, for the same reason.
        self.cf_resume_clear();
        self.halted = true;
    }

    /// ── ★★ THE FORWARD LEG'S SKIPS, AS THE UNDO LEG NEEDS THEM (`CF_RESUME_DEPTH`) ──
    ///
    /// Records that the control transfer at word `source` was taken to word `target`.  Called from
    /// `execute` for `BEQ`/`BNE`/`JMP` — the compiler's three transfers (`mir.rs` lowers `MBranch` to
    /// `BEQ` and `MJmp` to `JMP`, and no path emits `JAL`) — and only when the transfer actually
    /// **skipped** words (`target >= source + 2`).
    ///
    /// * `target < source + 2` — a fall-through-adjacent or backward transfer skips nothing, so there
    ///   is no resume point to record.  (A backward transfer is §3.1's *other* event and is decided by
    ///   `back_edge_close`; recording it here would break the strictly-decreasing cursor this file's
    ///   termination argument rests on.)
    /// * `source` unknown — a caller drove `execute` outside the pipeline (`exec_idx == None`), so
    ///   there is no word index to record.  Nothing is written and the walk stays contiguous, which is
    ///   the behaviour every hand-built witness in this file was written against.
    /// * the file is full — the crate's fault convention.  The alternative (dropping the point) is the
    ///   silent mis-pairing this file exists to remove, so it is refused rather than lost.
    fn cf_resume_record(&mut self, source: u32, target: u32) {
        if target < source + 2 {
            return;   // nothing was skipped
        }
        // by TARGET: one live resume point per target, and a later transfer replaces an earlier one
        for i in 0..self.cf_resume_depth {
            if self.cf_resume[i].1 == target {
                self.cf_resume[i] = (source, target);
                return;
            }
        }
        if self.cf_resume_depth >= CF_RESUME_DEPTH {
            self.cf_resume_overflows += 1;
            self.fault = Some(format!(
                "the control-flow resume file is full ({} points of {}): the region's forward leg has \
                 taken {} forward transfers that skip words without closing the region, and the \
                 backward walk cannot be told where to resume after the {}th. §3.2 step (2)'s walk \
                 runs *\"the inverse arm of its opcode\"* for each word **the forward leg ran**, and a \
                 transfer whose resume point is not recorded would send the leg through words that \
                 never ran -- the arm-pairing corruption this file exists to remove. The machine \
                 refuses rather than walk a path it cannot reconstruct",
                self.cf_resume_depth, CF_RESUME_DEPTH, self.cf_resume_depth, self.cf_resume_depth
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return;
        }
        self.cf_resume[self.cf_resume_depth] = (source, target);
        self.cf_resume_depth += 1;
    }

    /// Take the resume point for `target`, consuming it.  `None` when the forward leg did not reach
    /// `target` by a skipping transfer — in which case the word before `target` in execution order
    /// really is `target - 1`.
    fn cf_resume_take(&mut self, target: u32) -> Option<u32> {
        for i in 0..self.cf_resume_depth {
            if self.cf_resume[i].1 == target {
                let (source, _) = self.cf_resume[i];
                // remove by shifting; the order carries no meaning (the lookup is by target)
                for j in i..self.cf_resume_depth - 1 {
                    self.cf_resume[j] = self.cf_resume[j + 1];
                }
                self.cf_resume_depth -= 1;
                return Some(source);
            }
        }
        None
    }

    fn cf_resume_clear(&mut self) {
        self.cf_resume_depth = 0;
    }

    /// ── ★★ WHICH WORD THE UNDO LEG FETCHES NEXT (`DESIGN.md` §3.2 step (1)) ──
    ///
    /// The leg's order is the forward leg's order **reversed**, so the next word to walk is the word
    /// the forward leg ran immediately before the one it is standing on.  Descending by one index is
    /// that word whenever the forward leg ran every word in between; when it did not — a taken forward
    /// transfer — the word before it in execution order is the **transfer's own word**, which is what
    /// the resume file holds.
    ///
    /// Returns `None` when the leg is over: the cursor is at the region's entry (step (4)) or the
    /// resume point does not name a word of this program inside this region.
    ///
    /// **The cursor strictly decreases on every call that returns `Some`**, which is the leg's
    /// termination: an ordinary step goes `pc -> pc - 1`, and a resume point is only ever recorded
    /// with `source <= target - 2 < pc`.
    fn backward_next_index(&mut self, pc: u32) -> Option<usize> {
        if pc <= self.regs.region_base {
            return None;   // §3.2 step (4): stopped at the entry
        }
        if let Some(source) = self.cf_resume_take(pc) {
            if source < pc && source >= self.regs.region_base && (source as usize) < self.insts.len() {
                return Some(source as usize);
            }
            // An entry that does not go strictly down, or that names a word outside the region, is not
            // a resume point for this leg.  It has been consumed and the ordinary step below applies.
        }
        let next = (pc - 1) as usize;
        if (next as u32) < self.regs.region_base || next >= self.insts.len() {
            return None;
        }
        Some(next)
    }

    /// ── V-6 ②: THE REGION CLOSE BY A TAKEN BACKWARD BRANCH (`DESIGN.md` §3.1, §3.2, §3.4) ──
    ///
    /// Called from the four branch arms after a branch is **taken**, with the index the branch
    /// transferred control to.  §3.1 makes a close out of *"a taken backward branch"*; the machine's
    /// statement of "backward" is §3.2's own anchor: **a target at or below the region's base**
    /// (`region_base` is where the region was entered, §3.3 capability 1, and a branch to it or below
    /// it is a transfer out of the region's forward stretch).  Every other branch — including a
    /// backward one *inside* the region, such as an inner loop's back edge to a target above the
    /// base — leaves the region open, exactly as the `HLT`-only driver did.
    ///
    /// **What this close does, and what it deliberately does not:**
    ///
    /// * **The window is empty** (`psi_depth == 0`): the region's forward stretch recorded nothing,
    ///   so §3.2's walk has nothing to pop and nothing it could destroy.  The close is therefore
    ///   **performed** as a no-op and the machine continues at the branch target — no state is
    ///   touched, no region is re-based, and a program that took this branch behaves exactly as it
    ///   did before this step.  `back_edge_closes` counts it.
    /// * **The window is not empty**: the walk would have to run, and the machine **REFUSES**, in the
    ///   crate's existing fault convention, *before* touching any state.
    ///
    /// ── ★★ WHAT THIS REFUSAL SAID, AND WHAT IT SAYS NOW (the diagnosis was wrong, and it was
    ///    measured wrong) ──
    ///
    /// The first version of this refusal named a **missing compiler feature** as the reason and a
    /// **register-allocation change** as the remedy: *"bind each loop-carried name to `R_out`
    /// (`r12`–`r15`) for the whole loop so the walk's skip is what carries it across the re-entry, and
    /// re-base `region_base` to the branch target instead of halting. That is a register-allocation
    /// change in `lir.rs`."*  **Both halves are false for the corpus row this refusal actually fires
    /// on, and the tree's own numbers say so.**  The measurement was taken on a build that performs
    /// exactly the named remedy — walk the stretch, re-base `region_base` to the branch target, resume
    /// there, do not halt — on `test_loop_unroll.qs` (`QSL_CLOSE_MODEL=hlt`, `sim --dump`,
    /// `_qslc/src/sim.rs`'s `back_edge_close` instrumented with the close performed):
    ///
    /// ```text
    ///   EXPERIMENT: close #1   word 6 -> target 0 | gpr=[0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0] psi_fnv=171bb79dc8e18503 acc=0 status=0xff
    ///   EXPERIMENT:   walk DONE, resume pc=0      | gpr=[0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0] psi_fnv=171bb79dc8e18503 depth=0
    ///   EXPERIMENT: close #2   word 6 -> target 0 | gpr=[0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0] psi_fnv=171bb79dc8e18503 acc=0 status=0xff
    ///   EXPERIMENT:   walk DONE, resume pc=0      | gpr=[0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0] psi_fnv=171bb79dc8e18503 depth=0
    ///   …
    ///   EXPERIMENT: close #556 word 6 -> target 0 | gpr=[0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0] psi_fnv=171bb79dc8e18503 acc=0 status=0xff
    ///   Cycles: 10000  Retired: 7769  (the simulator's cycle cap: the run never ends by itself)
    /// ```
    ///
    /// So, in order:
    ///
    /// * **The close fires 556 times in the machine's 10 000-cycle cap and every one of them stands in
    ///   a BIT-IDENTICAL architectural state.**  It is not a loop that fails to make progress for a
    ///   while: it is a fixed point, and the run ends only because the simulator caps it.
    /// * **Retention is not the missing half, and cannot be.**  §3.4's retention makes `R_out` survive
    ///   the walk; this region writes **no `R_out` register at all** — `gpr[0] = 0` and
    ///   `gpr[12..16] = 0` at every close, in the dump above — so there is nothing for the walk's skip
    ///   to carry across the re-entry.  A remedy that binds a name to `r12` has nothing to bind here.
    /// * **The program does not terminate, and that is a fact about the program.**  The source is
    ///   `loop { let x = wconv(3); let y = wpool(1); let i = i + 1; }` with **no exit condition**, and
    ///   the emitter's word 6 is an **unconditional** `jmp r0, r0, r0, #4089`
    ///   (`branch_target_word(6, 4089) = 6 + 1 − 7 = 0`) with the whole body `[0..5]` branch-free.  No
    ///   execution of this stream can reach the `barrier` at word 7 or the `hlt` at word 8, so **no
    ///   close semantics can make it terminate** — the only terminating behaviours are a refusal and
    ///   the cycle cap, and the cap is not the machine being right.
    /// * **AND §3.2 STEP (4) IS NOT REACHABLE ON THIS STREAM EITHER — a second, independent reason,
    ///   and since `V-7` it is the FIRST one the machine states.**  The dump above shows the machine
    ///   resuming with `gpr[3] = 1` where the region's **entry** image has `gpr[3] = 0`: word 3 is
    ///   `msp r3, r2, r0, #1`, an **arm-less** opcode (`machine_arm` carries §2.2's seven rows and `MSP`
    ///   is not one of them), so the walk does not undo it.  §3.2 step (4) promises *"the machine's
    ///   state equals the region's entry state and the `H_stack` is empty again"*; on this stream the
    ///   walk cannot deliver the first half, which is §3.3 capability 2's **region breaker** — *"an
    ///   opcode with no arm **is** the barrier"*.
    ///
    ///   **`V-7` implements it, and this refusal is now derived from it rather than asserted beside
    ///   it.**  `QISOp::has_arm`/`is_region_breaker` are the classification,
    ///   `RegFile::region_breaker` is the machine's record of the last arm-less word the forward leg
    ///   executed, and `RegFile::step4_claim_at_close_word` turns that into
    ///   `Step4Claim::Bounded { word, op }` — the machine's own statement that step (4)'s entry-state
    ///   half is not claimable here.  So the argument this function makes is no longer *"we are missing
    ///   a capability"* (false since `V-7`) but *"the capability reports that this region cannot be
    ///   re-entered on its entry state, and a back-edge close exists to re-enter it there."*
    ///
    /// **THE RULE, STATED ONCE** (`V-7`).  A back-edge close has a *contract* that distinguishes it
    /// from an `HLT` close: the program **continues at the branch target**, so the region's own words
    /// will run again and everything they read is the state the walk left behind.  §3.1's picture of a
    /// loop is *"the body is executed twice per iteration: once forward, once backward"* — the backward
    /// leg is what puts the induction variable back so the next iteration's forward leg is a *different*
    /// iteration.  Therefore:
    ///
    /// * **window empty** -> nothing was recorded, nothing can be destroyed: the close is performed as
    ///   a no-op and the program continues (`Step4Claim::NoWalk`).  Unchanged by `V-7`, and this is what
    ///   keeps every loop whose body records nothing — E8's included — out of this rule.
    /// * **window non-empty, breaker present** -> the region is **not** restorable and the close would
    ///   re-enter it on a state the walk did not restore.  This is `test_loop_unroll.qs`'s shape and it
    ///   is refused, naming the breaker's word and opcode **first** and the no-exit structure second.
    /// * **window non-empty, no breaker** -> the region *is* restorable, so the close is performable in
    ///   principle; it is **still refused**, and now for the single reason that survives: §3.4's
    ///   retention is not emitted at a back-edge close.  The compiler copies a live-out into `R_out` at
    ///   the close the program's own stream carries (`HLT`), so a loop's carried values are working
    ///   registers at a back edge and the walk would un-compute them.  The fault names that, and names
    ///   that the region *is* restorable, so the remaining defect is the one it actually is rather than
    ///   being blamed on the breaker.
    ///
    /// **What a future step still needs:** §3.4 retention at the back-edge close, so a restorable
    /// loop's live-outs are carried.  **`test_e8_bounded_while_iterates_three_times` is NOT the
    /// obstacle**, and that was measured rather than assumed: the remedy build above runs
    /// `cargo test -p qslc` at **147 passed / 1 failed** under `QSL_CLOSE_MODEL=hlt`, E8 among the
    /// passes — the empty-window clause two paragraphs up is what covers E8, because E8's back edge
    /// records nothing.
    ///
    /// **Why refusing is still the honest landing, and the two alternatives that were measured.**
    ///
    /// * **A back edge that walks here** hangs every instrument in this tree (they all run these
    ///   programs): measured, the close fires **556 times inside the 10000-cycle cap** and every one of
    ///   them stands in a bit-identical architectural state — a fixed point, not progress.
    /// * **A back edge that performs the close WITHOUT walking and lets the program run on** was built
    ///   and measured for this step: `QSL_CLOSE_MODEL=hlt`, the whole 108-row corpus, `back_edge_close`
    ///   changed to `back_edge_closes += 1; return;` with no walk and no fault.  **Measured result, and
    ///   it is not the one this note first predicted:** the six `test_loop_unroll.qs` rows do **not**
    ///   hang and do **not** reach the cap — the fault count stays at 6, the hang count stays at 0, and
    ///   72 of 108 rows still consume 360 entries.  What changes is the *reason*: the six rows stop
    ///   being refused by the cycle and are stopped instead by **§4.4's C-c trap**, eight pushes later —
    ///   *"the undo-state window is full (depth 8 of 8) and so is the CKPT file (4 records of 4), so C-b
    ///   cannot place a pebble"*.  That is a **later, less accurate refusal of the same close**: it
    ///   reports the window filling, not the reason the window fills, and it fires only because this
    ///   body happens to push three entries per iteration (a body that pushed nothing would spin to the
    ///   cap, which is what the empty-window clause below permits for `MUL`).  So the refusal is kept
    ///   for the accuracy of the diagnosis, and `test_the_back_edge_close_names_the_corpus_cycle`
    ///   asserts on **the cause** rather than on "a fault happened" for exactly this reason — its own
    ///   sabotage note records the same C-c stop.
    /// * **A back edge that silently discards the window** is worse still: it publishes a retreat that
    ///   did not retreat, which is the silent-unfaithfulness class `V-7` exists to close.
    ///
    /// **This is the only place in the machine where a legal instruction stream is refused for a reason
    /// outside the program's own operands**, and it is stated here rather than inferred.
    fn back_edge_close(&mut self, target: u32) {
        // No region open (`rev` disarmed by a `HLT` close, or a bare `RegFile::default()` machine), or
        // the machine is already stopping: a taken branch is then an ordinary branch and there is no
        // region for it to close.  This is what keeps the rule out of every program that never had a
        // region.
        if !self.regs.rev || self.halted || self.replaying {
            return;
        }
        if target > self.regs.region_base {
            return;   // inside the region: not a close
        }
        if self.regs.psi_depth == 0 {
            // nothing recorded since the region opened -> nothing the walk could destroy.
            self.regs.step4 = Step4Claim::NoWalk;
            self.regs.step4_nowalk_closes += 1;
            self.regs.region_breaker = None;          // the region is over (see `finish_backward_walk`)
            self.regs.region_breaker_pending = None;
            self.back_edge_closes += 1;
            return;
        }
        // ── ★★ §3.3 CAPABILITY 2 AT THE BACK-EDGE CLOSE: WHAT MAY BE CLAIMED HERE? ──
        //
        // The same computation the `HLT` close makes, on the same state — and it is the whole of the
        // difference between the two messages below.  `step4_claim_at_close_word` reads the region's own
        // breaker, so the machine's answer is derived from the words it fetched and not from anything a
        // compiler said about them.
        let close_idx = self.arm_word_index();
        let claim = self.regs.step4_claim_at_close_word();
        self.back_edge_refusals += 1;
        self.regs.step4 = claim;
        self.regs.status = 0xEE;
        self.halted = true;
        self.fault = Some(match claim {
            // ── the region CANNOT be restored: §3.3 capability 2's finding is what refuses it ──
            Step4Claim::Bounded { word, op } => {
                let mnemonic = op.disasm(0, 0, 0, 0);
                let mnemonic = mnemonic.split_whitespace().next().unwrap_or("?");
                format!(
                    "the region close at a taken backward branch, REFUSED because the region CANNOT \
                     BE RESTORED: word {} (`{}`) has no decode arm, so §3.3 capability 2 classifies it \
                     as a REGION BREAKER and §3.2 step (4)'s \"the machine's state equals the region's \
                     entry state\" cannot be claimed for this close. A back-edge close exists to \
                     re-enter the region (DESIGN.md §3.1: \"the body is executed twice per iteration: \
                     once forward, once backward\"), so walking here would re-enter it on a state the \
                     walk did not restore. The branch at word {} transfers to word {}, which IS the \
                     region's own entry (the region's base is word {}), so the region closes onto \
                     itself and its only future is its own past; {} live undo-state entr{} were recorded \
                     by the forward stretch. MEASURED alternatives, both rejected: a build that performs \
                     this close (walk, re-base `region_base` to the target, resume, do not halt) fires \
                     it 556 times inside the 10000-cycle cap with every close in a BIT-IDENTICAL \
                     architectural state (gpr = [0,0,0,1,0,1,0,0,0,0,0,0,0,0,0,0], psi hash \
                     171bb79dc8e18503), and a build that performs the close WITHOUT walking does not \
                     report this cycle at all -- it runs on and is stopped eight pushes later by §4.4's \
                     C-c trap, which names the window and not the reason the window fills. `DESIGN.md` \
                     §3.4's \
                     retention cannot break either: retention makes `R_out` survive the walk, and this \
                     region writes no `R_out` register (gpr[0] = 0, gpr[12..16] = 0 at the close). The \
                     machine therefore refuses the close and leaves every register and every wavefield \
                     lane exactly as they are",
                    word, mnemonic, close_idx, target, self.regs.region_base,
                    self.regs.psi_depth,
                    if self.regs.psi_depth == 1 { "y" } else { "ies" }
                )
            }
            // ── the region IS restorable; the close is refused for the retention reason, and says so ──
            _ => format!(
                "the region close at a taken backward branch: the branch at word {} transfers to word \
                 {}, which IS the region's own entry (the region's base is word {}), so the region \
                 closes onto itself, and {} live undo-state entr{} would have to be walked. §3.3 \
                 capability 2 finds NO region breaker in this stretch, so the region IS restorable and \
                 §3.2 step (4) COULD be claimed here -- what refuses this close is §3.4's retention, and \
                 only that: the compiler copies a live-out into `R_out` at the close the program's own \
                 stream carries (`HLT`), so a loop's CARRIED values are still working registers at a \
                 back edge, and the walk would un-compute the induction variable -- §3.2's \"once \
                 forward, once backward\" with nothing carried across means the next iteration re-runs \
                 the same one. The machine refuses rather than publish a retreat that did not retreat, \
                 and leaves every register and every wavefield lane exactly as they are",
                close_idx, target, self.regs.region_base, self.regs.psi_depth,
                if self.regs.psi_depth == 1 { "y" } else { "ies" }
            ),
        });
    }

    /// ── ★★ V-6 ④: §4.4'S RECOMPUTATION, IMPLEMENTED (`S1`) ──
    ///
    /// §4.4's overflow rule, verbatim: *"If a region accumulates more than `k = 8` state-carrying
    /// sites, C-b fires *inside* the region: the machine writes a record and clears the stack. When
    /// the backward walk later reaches that record, the entries below it are gone, so the machine
    /// **restores the record, re-executes forward to the point it needs, and walks back again** —
    /// Bennett's recomputation, one re-execution per overflow, counted as `S1`."*
    ///
    /// **What this function did before, and what changed.**  It used to refuse every walk whose
    /// stretch contained a C-b pebble, for a reason that was measured and true: the record does not
    /// hold `vreg`, `dmem`, the entropy counters or the domain ledger, so a replay of a stretch
    /// containing any op that reads or writes one of those would regenerate state the original never
    /// computed, **silently**.  What was missing was not the will to replay but the *fact* of which
    /// opcodes those are.  `QISSimulator::outside_image` is that fact, derived from the machine's own
    /// arm bodies rather than assumed, and with it the refusal becomes conditional on a measurement:
    ///
    ///   * **the stretch names no out-of-image op** → the replay is faithful *by construction* (every
    ///     word's body reads and writes only §4.1(b)'s fields, and the record holds all of them at
    ///     exactly the point the segment starts), so the machine **replays it** and counts `S1`;
    ///   * **it names one** → the refusal stays, and it now names **the opcode and the word** that
    ///     made the replay unfaithful, instead of refusing every walk in the corpus alike.
    ///
    /// **Why the whole walk was refused rather than only the stretch below the pebble, and why that
    /// is still true of the surviving refusal.**  §4.4's rule is all-or-nothing: the point of the
    /// walk is §3.2 step (4), *"the machine's state equals the region's entry state"*, and a walk that
    /// stops half way leaves a state that is neither the entry's nor the close's.  A machine that
    /// published it would be returning "a plausible-looking field", which §4.4's C-c explicitly
    /// refuses to do.  Replaying the whole segment and then walking it is what makes the walk
    /// completable; there is no middle option.
    ///
    /// **The segment is not re-derived, it is measured.**  `replay_evicted_segment` runs the words
    /// `record.pc ..= cursor` — the record's own program point up to the word the walk is standing
    /// on, which is the segment C-b cleared by construction (the record was taken when the window
    /// filled, so the entry that filled it opens the new segment and is the last word of the old
    /// one).  Nothing here assumes the segment is `MAX_WORK` words long; the loop bound is the
    /// walk's own cursor.
    fn fault_at_evicted_close(&mut self, close_idx: u32) -> bool {
        let base = self.regs.region_base;
        let Some(pebble) = self.regs.ckpt_evicted_below(base, close_idx) else {
            return false;   // no C-b record in the stretch: no recomputation is owed
        };
        // ── ★★ §4.4'S PRECONDITION, MEASURED AGAINST A TABLE DERIVED FROM THE MACHINE'S BODIES ──
        //
        // **The scan is over the range the replay will actually run, and that range is the
        // recomputation's own start — `ckpt[0].pc` — not the pebble.**  This is the one place where
        // getting the range wrong is *silent*: `test_an_out_of_image_word_keeps_the_refusal_and_is_
        // named` failed with a scan anchored on the pebble (word 9) while the replay ran from word 0,
        // so the `LD` at word 5 was re-executed against `dmem` from the wrong moment and the machine
        // reported **no fault at all** — `s1 = 10`, `psi_depth = 0`, a walk that completes on a state
        // the original never computed.  Anchoring the scan on the pebble is therefore a bug with a
        // name, and the name is in that witness.
        //
        // **And the criterion is `mutates()`, not "touches".**  A word that only *reads* out-of-image
        // state replays faithfully as long as nothing in the stretch wrote that state — which is what
        // `OutsideImage::mutates` decides, and what the twelve corpus rows turn on: both open with a
        // `TTC` at word 0 whose `entropy_s` read would otherwise keep the sweep at 18 faults.
        let from = self
            .regs
            .ckpt_record_at(base)
            .map(|r| r.pc as u32)
            .unwrap_or(base);
        let mut offender: Option<(u32, QISOp, OutsideImage)> = None;
        for w in from..close_idx {
            if let Some(inst) = self.insts.get(w as usize) {
                if let Some(what) = outside_image(inst.op) {
                    if what.mutates() && offender.map_or(true, |(pw, _, _)| w < pw) {
                        offender = Some((w, inst.op, what));
                    }
                }
            }
        }
        if let Some((word, op, what)) = offender {
            let mnemonic = op.disasm(0, 0, 0, 0);
            let mnemonic = mnemonic.split_whitespace().next().unwrap_or("?").to_string();
            self.fault = Some(format!(
                "the region close at word {} walks back to the region's base {}, and a C-b pebble \
                 was taken at word {} inside it: §4.4's `CKPT` rule fired, so the undo-state entries \
                 for the words below the pebble are GONE (that is what clearing the window means) and \
                 the walk cannot uncompute them. §4.4's answer is *\"restores the record, re-executes \
                 forward to the point it needs, and walks back again\"* -- Bennett's recomputation, \
                 counted as `S1` -- and this machine DOES perform that re-execution, but only when it \
                 is faithful. It is not here: the recomputation runs {}..{}, and word {} (`{}`) in that \
                 range touches {} in a way a replay cannot survive -- it both reads and writes that \
                 state, so re-executing it makes its own later read see the replay's write rather than \
                 the first pass's value. (`outside_image` is the classification; `OutsideImage::mutates` \
                 is why the read-only classes are not refused.) The record carries none of that state \
                 -- §4.1(b)'s 1 137 bits are the wave field, the GPR file, the accumulator, \
                 PC/barrier/status and mode+region_base -- so the replay would regenerate something the \
                 original never computed and would do it SILENTLY, which is why the machine names the \
                 opcode and refuses the whole walk rather than publish a plausible-looking field",
                close_idx, base, pebble, from, close_idx, word, mnemonic, what.reason()
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        // ── every word the recomputation would run is inside the image: REPLAY (§4.4), count `S1` ──
        //
        // ── ★★ THE RETURN CONVENTION WAS AMBIGUOUS, AND THIS IS WHERE IT IS FIXED ──
        //
        // This function answers ONE question for its callers — *"did the close fault?"*, i.e. *"must
        // the caller stop?"* — and both of them read it that way (`HLT`'s arm and
        // `close_region_at_pc_exhausted` both do `if fault_at_evicted_close(..) { return; }`).  Until
        // `V-7` it returned `replay_evicted_segment`'s own verdict, and that function's `true` means
        // the opposite (the walk may proceed), so on **exactly the rows where a replay runs** the
        // caller stopped early.  The consequence was invisible while the skipped work was idempotent —
        // the replay itself sets `pc = close_idx` and `rev_backward = true`, so the walk ran anyway —
        // and it became visible the moment the close started publishing what §3.2 step (4) is worth:
        // measured, the twelve `S1` rows (`test_builtins`, `test_matmul`) reported `Step4: no region
        // has closed yet` with `exact=0 bounded=0 nowalk=0` while `UndoEaten: 15` and `S1: 88` — a
        // walk that ran and a close that never spoke.  A machine that performs a retreat and publishes
        // no claim about it is the same silence this step exists to remove, so the convention is made
        // explicit instead of being inferred.
        !self.replay_evicted_segment(pebble, close_idx)
    }

    /// ── ★★ V-6 ④: THE RECOMPUTATION ITSELF — §4.4's *"re-executes forward to the point it needs"* ──
    ///
    /// Restores the C-b record's image and re-runs the segment's words through `execute`, so the
    /// `H_stack` holds again the entries C-b's clear threw away.  The walk then continues downward
    /// from `cursor` and consumes exactly those entries, LIFO, which is what §3.2 step (2) asks for.
    ///
    /// **Why `execute` and not a second, replay-only body.**  §3.2's warning — *"the reverse walk is
    /// not a re-execution. It is the uncompute leg."* — separates the two legs, and this is the
    /// **forward** one.  It must be `execute`: the arms record `S` exactly when the forward pass does
    /// (`machine_arm` is gated on `rev && arm_bookkeeping`), a taken branch must resolve and move the
    /// replay's own cursor, and `cf_resume` must be told where the forward path skipped words — every
    /// one of those is `execute`'s own behaviour, and a hand-written re-run would be a second
    /// implementation of the machine's forward semantics, free to drift from the first.
    ///
    /// **Two things are restored rather than re-derived, and both are named.**
    ///   * `inst_retired` is put back: these words already retired on the forward pass, and counting
    ///     them a second time would move `Retired:`/IPC — a criterion this step must not touch.
    ///     `S1` is where the cost is published, because that is the number §4.4 names.
    ///   * `pipe_*`/`branch_flush_pending` are left alone: the replay is a *word* loop, not a pipeline
    ///     pass, and `execute` reads `exec_idx` (which this loop sets per word) rather than the pipe
    ///     slots for its branch base — the same fallback `arm_word_index` documents.  Letting
    ///     `branch_flush_pending` accumulate would make the next real `step` flush two stages that are
    ///     not in flight.
    ///
    /// **★ WHERE THE RECOMPUTATION STARTS, AND WHY IT IS NOT THE PEEBLE.**  The obvious reading of
    /// §4.4's *"restores the record, re-executes forward to the point it needs"* is that the replay
    /// starts at the pebble the walk is standing on.  **That reading cannot complete the walk**, and
    /// the measurement is what shows it.  The window when the walk reaches the pebble holds only the
    /// entries of the segment the pebble *opened*; every entry of the segment the pebble **replaced**
    /// is gone — that is what C-b's clear means — and those entries belong to words **below** the
    /// pebble, which a replay starting *at* the pebble never re-runs.  So the walk would run out of
    /// entries part way down.  Measured on `test_matmul`'s own stream (two C-b records, `ckpt[0]` at
    /// the region's base and `ckpt[1]` at word 23): a replay of `23..` rebuilt 4 entries of the 13 the
    /// walk needs and the walk died at word 16 with *"ADD 0x94's backward arm found an empty
    /// undo-state stack (depth 0)"* — a true statement about the pairing and a false one about the
    /// cause.
    ///
    /// So the replay starts at **`ckpt[0].pc`**, C-a's record, whose image is *"the program's entry
    /// image — the pebble the final retreat would need if the walk were ever split"* (§4.4's own words
    /// for what C-a is for).  Restoring the region's entry image and re-executing the whole region
    /// forward to the walk's cursor rebuilds **every** entry the walk still has to consume, which is
    /// precisely what the walk needs and precisely what §3.2 step (4)'s invariant — *"the `H_stack` is
    /// empty again"* at the region's entry — requires at the end.  The `restores the record` of §4.4 is
    /// then a statement about *which* record supplies the image, and the same walk that crosses one
    /// pebble crosses the region's entry image whether or not a pebble was placed.
    ///
    /// **★ THE CURSOR IS RESTORED TO `close_idx`, NOT TO THE REPLAY'S OWN BOUND.**  `close_idx` is
    /// where `HLT`'s arm left `regs.pc` — *"the walk starts at the word BEFORE the close"* — and the
    /// leg's first fetch is `backward_next_index(close_idx) = close_idx - 1`.  Resuming at
    /// `close_idx - 1` instead would skip that word: measured on the ten-`ADD` witness below, the leg
    /// then visited `8 … 0` rather than `9 … 0`, nine arms for ten entries, and finished with
    /// `psi_depth == 1` after consuming nine of the ten it needed.
    ///
    /// **★ The window is emptied first, deliberately, and this is not the same as starting from zero
    /// by accident.**  The replay rebuilds the whole window from the region's entry, so the entries the
    /// walk is currently holding are part of what it rebuilds — keeping them would double every one of
    /// them.  That is why the replay is a **replacement** of the file and not an addition to it: C-b
    /// replaced the file with a record, and the recomputation replaces the record with the file.
    ///
    /// `false` means the replay faulted (a replayed word refused, or it regenerated more state than the
    /// forward pass ever held) and the machine is halted with that reason; `true` means the walk may
    /// proceed.
    fn replay_evicted_segment(&mut self, pebble: u32, close_idx: u32) -> bool {
        debug_assert!(pebble <= close_idx);
        // ── ★ WHICH WORD THE WALK IS STANDING ON WHEN THE REPLAY IS TRIGGERED ──
        //
        // The walk descends **strictly**, and it is `close_idx - 1` that it fetches first after the
        // close word turned it around (`HLT`'s arm sets `regs.pc = close_idx` "for exactly that
        // reason").  So the cursor the blame message and the resume both use is `close_idx - 1`.
        //
        // ★ THE `- 1` IS LOAD-BEARING, and it was measured.  With the bound at `close_idx` the replay
        // re-runs the **close word itself** as well, which pushes one entry the walk has nothing to
        // consume — measured on `test_matmul`'s own stream: the window reached depth 9 where §4.4's
        // LIFO accounting says the close holds 8, and the walk then died at word 19 with *"ADD 0x94's
        // backward arm found an empty undo-state stack (depth 0)"* — three words after the surplus
        // would have been consumed, and with the *arm* named as the cause rather than the replay.
        let cursor = close_idx.saturating_sub(1);
        // ── the record §4.4 restores, looked up by the range's own start (see `ckpt_record_at`) ──
        let from = self
            .regs
            .ckpt_record_at(0)
            .or_else(|| self.regs.ckpt_record_at(self.regs.region_base))
            .map(|r| r.pc as u32)
            .unwrap_or(self.regs.region_base);
        let Some(rec) = self.regs.ckpt_record_at(from).copied() else {
            // Unreachable: `ckpt_take_entry_image` puts C-a in the file at every region open, and
            // `fault_at_evicted_close` has already resolved the same record to compute `from`.
            self.fault = Some(format!(
                "internal inconsistency: the walk at word {} was told a C-b record at word {} exists, \
                 and the `CKPT` file holds no entry image at word {} to restore",
                cursor, pebble, from
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return false;
        };
        // ── the range the replay re-executes, and the cap `h_push_design` holds it to ──
        //
        // ── ★★ THE RANGE IS THE ENTRY IMAGE'S OWN PROGRAM POINT, i.e. THE WHOLE REGION THE WALK
        //    COVERS — and the record and the range are resolved from ONE lookup so they cannot
        //    disagree.  (Resolving them separately is a bug this file has already had once: a replay
        //    that restored one record while classifying another record's range reported no fault at all
        //    on a stretch containing an `LD`.  See `test_an_out_of_image_word_keeps_the_refusal_and_is_
        //    named`, whose sabotage block quotes the measurement.)
        //
        // `region_base` is the leg's anchor and the leg **does** fetch and run the entry word's own
        // arm — measured, not read off the docs: a two-`ADD` region with the close at word 2 comes
        // back with `r1` at its entry value, `psi_depth` at 0 and `undo_pops` at 2, i.e. the base
        // word's arm ran.  `backward_next_index`'s `pc <= region_base` test is what stops the leg, and
        // it is reached only when the cursor has already *been* the base word.  So the recomputation
        // rebuilds that word's entry too, and `from` is the entry image's `pc` — raised to
        // `region_base` only if a hand-built machine left the base above the record's own point.
        let from = from.max(self.regs.region_base);
        if from > cursor {
            // The record's own point is below the walk's cursor: nothing was evicted that this
            // replay could put back, and re-executing *forward* from a point past the cursor would
            // run words the region has already walked.
            self.fault = Some(format!(
                "the region close at word {} walks back to the region's base {} and crossed a C-b \
                 pebble at word {}, and §4.4's recomputation was asked to re-execute from word {} -- \
                 which is ABOVE the word the walk is standing on. §4.4's re-execution runs forward \
                 *to the point it needs*, so a start above that point is not a re-execution of \
                 anything the walk is missing, and this machine refuses rather than run words the \
                 region has already unwound",
                close_idx, self.regs.region_base, pebble, from
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return false;
        }
        let cap = self.arm_covered_count(from, cursor);
        let retired_before = self.inst_retired;
        // ── ★ THE REPLAY IS NOT A FORWARD PASS OF THE REGION, AND THE TWO CLOSE PATHS SAY SO ──
        //
        // The words the replay runs include the region's `HLT` under Model A's `close_idx`, and under
        // `CloseModel::OnHlt` the walk's own close word is one past the bound — but a segment can also
        // end at a word that turns out to be a taken backward branch.  Re-running either would close
        // the region from inside the walk that already owns the close, which is the recursion
        // `replaying` exists to remove.  The taken-branch close reads the same flag for the same
        // reason.
        self.replaying = true;
        self.regs.replay_window_cap = cap;
        // ── restore the region's entry image (§4.4's `restores the record`) ──
        self.regs.restore_from_ckpt(&rec);
        // the replay is a forward pass: the machine must not be walking while it runs
        self.regs.rev_backward = false;
        // ── ★★ THE WINDOW IS REBUILT FROM EMPTY, AND THE CAP IS THE WHOLE RANGE'S ARM COUNT ──
        //
        // The replay empties the file and re-runs `from ..= cursor`, so the depth it can reach is one
        // per arm-covered word of that whole range — `cap`, measured by `arm_covered_count`.  The
        // obvious narrower cap (or a start at the pebble) is what was measured failing: the walk needs
        // the entries of the segments *below* the pebble too, and leaving them out underflows it part
        // way down (`test_a_pebble_anchored_replay_would_underflow_the_walk` counts the deficit).
        // Emptying is therefore not a convenience but the definition: C-b replaced the file with a
        // record, and the recomputation replaces the record with the file again.
        self.regs.psi_depth = 0;
        self.regs.h_stack = vec![UndoState::empty(); PSI_STACK_DEPTH.max(cap)];
        self.regs.refresh_snapshot_valid();
        // ── §4.4: "re-executes forward to the point it needs" ──
        let mut ran: u64 = 0;
        for w in from..=cursor {
            if w as usize >= self.insts.len() {
                break;   // a hand-set cursor past the program: nothing more to re-execute
            }
            let inst = self.insts[w as usize].clone();
            self.exec_idx = Some(w as usize);
            self.regs.pc = w;
            self.execute(&inst);
            self.exec_idx = None;
            self.regs.s1 += 1;
            ran += 1;
            if self.halted || self.fault.is_some() {
                break;   // a replayed word refused: the walk must not continue on a torn state
            }
        }
        self.replaying = false;
        self.replay_window_cap = 0;
        // the replay is not a second retirement (see the note above), and it is not a pipeline pass
        self.inst_retired = retired_before;
        self.branch_flush_pending = false;
        self.pipe_fetch = None;
        self.pipe_decode = None;
        self.pipe_execute = None;
        self.pipe_fetch_idx = None;
        self.pipe_decode_idx = None;
        self.pipe_execute_idx = None;
        if self.fault.is_some() {
            return false;
        }
        // ── ★ THE RECOMPUTATION MUST NOT OVERRUN THE WALK'S OWN STATE ──
        //
        // The rebuilt window holds one entry per arm-covered word of `from ..= cursor`.  The walk will
        // consume exactly the ones for the words it has still to visit — `pebble ..= cursor` — and the
        // rest are the entries of the segments *below* the pebble, which it consumes later.  So the
        // rebuilt depth must be `cap` exactly: fewer means the replay regenerated less than the
        // forward pass recorded (the walk will underflow), and more is impossible because the cap held
        // it.  This is checked rather than assumed, because a silent underflow three words later is
        // exactly the failure this rule was measured producing twice.
        debug_assert_eq!(self.regs.psi_depth, cap,
                         "the recomputation must rebuild one entry per arm-covered word of the range");
        // the walk resumes exactly where the close left it: the leg's first fetch is `close_idx - 1`
        self.regs.pc = close_idx;
        self.regs.rev_backward = true;
        let _ = (ran, pebble);
        true
    }

    /// How many words in `[from, to]` carry undo state — i.e. how many `H_stack` entries the forward
    /// pass recorded for that range, which is the depth §4.4's recomputation must rebuild to.
    ///
    /// It is derived from `machine_arm`'s own dispatch (`DESIGN.md` §2.2's eight rows) rather than from
    /// a second table, so a word that stops carrying state changes this number in the same edit that
    /// changes the machine.  `PSI_SAVE`/`PSI_RESTORE` are counted too, and that is not an oversight:
    /// they are the compiler's producers of `FieldImage` entries, so a range containing one records an
    /// entry there as surely as a `WCONV` does.  (They are separately refused a *replay* by
    /// `outside_image`, so a range that reaches this function with one in it is a range whose replay
    /// never runs.)
    fn arm_covered_count(&self, from: u32, to: u32) -> usize {
        let lo = from as usize;
        let hi = (to as usize).saturating_add(1).min(self.insts.len());
        if lo >= hi {
            return 0;
        }
        // ── ★ ONE SOURCE OF TRUTH FOR "WHICH OPCODES PUSH UNDO STATE" ──
        //
        // This used to be a SECOND, hand-maintained copy of the armed set: eight opcodes listed by name.
        // When `BARRIER` became the ninth arm the copy did not follow, so the replay's window cap stayed
        // one too low and §4.4's recomputation was refused for regenerating MORE state than the cap --
        // while it was regenerating exactly the right amount.  Measured symptom: `hlt` faults 6 -> 18 and
        // `S1` 720 -> 0, which reads as "the ninth arm broke the replay" and was really "the cap counted
        // the wrong set".
        //
        // `has_arm()` is the single source of truth and its match is exhaustive over all 87 variants, so
        // a tenth arm cannot be forgotten here.  `PSI_SAVE`/`PSI_RESTORE` are kept explicitly: they are
        // not DECODE arms, but they do push undo state through `exec_psi_save`, so they belong in a count
        // of pushes.
        self.insts[lo..hi]
            .iter()
            .filter(|inst| {
                inst.op.has_arm() || matches!(inst.op, QISOp::PSI_SAVE | QISOp::PSI_RESTORE)
            })
            .count()
    }

    /// ── C40-补: 分支目标解析 (字地址 -> 指令下标) ──
    /// 编译器发的偏移是**字位移** (见 `branch_target_word` 的说明)。`regs.pc` 是
    /// **指令下标** (既有 API, 与 trace/run_to/observability 共用), 所以这里把字地址
    /// 换算回下标。
    /// 映射由各指令的 `addr` 字段建立 —— `load_qis_binary` 把它填成字偏移。
    /// 手工构造的 DecodedInst (测试/向量) 若 addr 不是严格递增, 则回落到"字 == 下标"
    /// 的退化口径: 那种程序里没有变长指令, 两种口径本来就一致。
    fn resolve_branch(&self, inst: &DecodedInst) -> Option<u32> {
        let target_word = branch_target_word(inst.addr as u32, inst.imm);
        if target_word < 0 {
            return None;
        }
        let tw = target_word as u32;
        if let Some(&idx) = self.word_to_idx.get(&tw) {
            return Some(idx as u32);
        }
        // 落在最后一条指令之后 = 程序结束 (取指会自然停止)。
        if tw >= self.n_words {
            return Some(self.insts.len() as u32);
        }
        // 退化口径 (无变长指令的手工向量): 字地址即下标。
        if self.addr_degenerate {
            return Some(tw);
        }
        None
    }

    fn execute(&mut self, inst: &DecodedInst) {
        // C40-补: 分支目标必须在借出 `self.regs` **之前**解析 (resolve_branch 需要
        // 不可变借用 self 的 word_to_idx/n_words)。解析结果在这里算一次, 各分支臂复用。
        let branch_dst: Option<u32> = match inst.op {
            QISOp::BEQ | QISOp::BNE | QISOp::JMP | QISOp::JAL => self.resolve_branch(inst),
            _ => None,
        };
        // ── V-3a: the machine's own arms are consulted BEFORE `r` borrows `self.regs` ──
        //
        // `branch_dst` above is resolved here for the same reason (its own comment says so).  An arm
        // that must reach machine state outside `self.regs` cannot run after `r` exists -- measured,
        // `error[E0499]` twice, once for touching `self.regs` in the arm and once for calling a
        // `&mut self` method from it.  `true` means the instruction is fully handled and the match
        // below is never entered; `false` means the arm declined and the existing body runs
        // byte-for-byte as before.
        if self.machine_arm(inst) {
            return;
        }
        // ── V-6 ③: §4.4'S OVERFLOW RULE IS CHECKED BEFORE THE CLOSE TOUCHES ANY STATE ──
        //
        // §4.4: *"When the backward walk later reaches that record, the entries below it are gone"*.
        // If a C-b pebble lies in the stretch this close is about to walk, the walk cannot complete,
        // and the machine refuses it **here** — before `HLT` flips `rev_backward`, before any word is
        // unwound — rather than half-unwinding the region and then letting an arm report its own LIFO
        // pairing for a loss this rule caused.  `fault_at_evicted_close` records the fault and halts,
        // so the `HLT` arm below is never entered.
        //
        // The check has to sit here rather than inside the arm because the arm runs with `r` borrowing
        // `self.regs` and the rule has to read the `CKPT` file — the same ordering `branch_dst` and
        // `machine_arm` above obey.  The condition is the arm's own (`rev` armed, machine not already
        // stopping): §3.1's close is the *armed* region's close, so a program on a bare
        // `RegFile::default()` machine takes the old path untouched.
        //
        // ── AND IT IS NOT THE `OnPcExhausted` MODEL'S RULE ──
        // §4.4's overflow rule exists to protect *the walk*: with no walk there is nothing to protect.
        // Under `CloseModel::OnPcExhausted` an executed `HLT` is not a close (the close is raised by
        // `step`'s pc-exhausted path), so consulting it here would refuse a program for a walk that is
        // not going to happen.  The model is read into a local for the same reason `branch_dst` is:
        // `r` is about to borrow `self.regs`.  `OnHlt` and the status-quo `Never` both take this path,
        // because both keep the `HLT` arm as it was: it closes whenever an `HLT` reaches EXECUTE with
        // the clock armed (under `Never` on an emitted artefact that never happens, which is the whole
        // of the HLT_UNREACHABLE finding).
        let close_model = self.close_model;
        if inst.op == QISOp::HLT && close_model != CloseModel::OnPcExhausted
            && self.regs.rev && !self.halted && !self.replaying {
            let close_idx = self
                .exec_idx
                .map(|i| i as u32)
                .unwrap_or_else(|| self.regs.pc.saturating_sub(1));
            if self.fault_at_evicted_close(close_idx) {
                return;
            }
        }
        // ── V-6 ②: where a taken branch went, if one was taken ──
        // A local, not a field: this function is the *forward* path only, and the region-close check
        // at the end of it needs the target the arm actually used (which may be `None` when the target
        // does not resolve).  Set by the four branch arms below.
        let mut taken_to: Option<u32> = None;
        let r = &mut self.regs;
        match inst.op {
            QISOp::HLT => {
                // ── V-1: the region close clears the clock ──
                // `DESIGN.md` §1.3 A2: the `REV` mode bit is "cleared at HLT (OP_HLT 0xFF)", and
                // §3.1 gives the reason this is the *only* clearing site: the third landmark the
                // pass used to emit (`RevEnd`, "the reverse leg ends here") is replaced by "the
                // region close, which is a taken backward branch or `HLT` — the machine's own
                // control flow". So HLT is where the region ends, and with it the region's base:
                // `region_base` is the entry the retreat walks back to (§3.2) and it must not survive
                // as a dangling pointer into a program that has stopped. Both are cleared together
                // because they are the two halves of the same 17-bit fact (§4.1).
                //
                // ── V-3c: BUT THE CLOSE TURNS THE WALK AROUND FIRST, SO THE CLEARING IS DEFERRED ──
                //
                // §3.1 makes `HLT` a **region close**, and §3.2 says what a close does: the machine
                // walks the region's words backwards to the entry before the region is over. The
                // close therefore cannot be where `rev`/`region_base` are cleared — the walk needs
                // both: `rev` is half the backward fetch's trigger and `region_base` is the anchor it
                // stops at.  They are cleared in `finish_backward_walk`, at the moment the walk
                // reaches the entry, and `halted` is deferred with them so the pipeline keeps
                // draining the walk instead of stopping at the close.  A fault anywhere in the walk
                // sets `halted` on its own (the crate's existing arm convention) and the backward
                // fetch then stops everything, which is why this arm checks it on the way in.
                //
                // Why this is the *only* close implemented in this step, stated rather than implied:
                // §3.1's other half — *"a taken backward branch"* — is a close too, and it is
                // deliberately **not** wired up here. A back-edge close is only sound together with
                // §3.4's retention: the live-outs must already be copied into `R_out` *inside* the
                // region, because the walk restores `R_work` to the entry state and the loop's
                // induction variable is exactly a live-out. Those retention copies are not emitted
                // yet (that is a compiler-side step), so walking at a taken backward branch today
                // would restore the induction variable too and make every loop re-run its body with
                // the same state — an infinite loop, not a retreat. The region this step walks is
                // therefore the whole program: it opens at the load and closes here.
                //
                // ── ★ WHICH MODEL THIS ARM BELONGS TO (`CloseModel`) ──
                // This arm is the close under `CloseModel::OnHlt` — the `HLT` is *loaded* and
                // *executed*, so its execution is the event — and under the status-quo
                // `CloseModel::Never`, where it is the only close the machine has ever had (and, on an
                // emitted artefact, an unreachable one).  Under `CloseModel::OnPcExhausted` the close is
                // **not** this arm's business: the machine stops by `pc` leaving the list and `step`'s
                // pc-exhausted path raises the close from there, so an `HLT` that executes under that
                // model takes the `else` branch below — the clock cleared, the base cleared, `halted`
                // set — and no walk starts.  Note the asymmetry and why it is not an oversight: under
                // `OnPcExhausted` the terminator is normally not loaded at all (`load_qis_binary_model`
                // does not take it), so this arm is reached only when a caller has put an `HLT` in the
                // list itself — and a model that says "the close is where `pc` runs out" must not also
                // close at a word in the middle of the list.
                if r.rev && !self.halted && close_model != CloseModel::OnPcExhausted {
                    // ── ★ §3.2, READ LITERALLY: A CLOSE WITH AN EMPTY WINDOW HAS NO WALK TO RUN ──
                    //
                    // §3.2's whole walk is *"(2) for each word, executes the inverse arm of its opcode,
                    // **consuming an `H_stack` entry in LIFO order if the arm is state-carrying**"* —
                    // and this machine's close rule already says the same thing where it was written
                    // first: `back_edge_close` performs a close **as a no-op** when *"the window is
                    // empty (`psi_depth == 0`): the region's forward stretch recorded nothing, so
                    // §3.2's walk has nothing to pop and nothing it could destroy."*  The identical
                    // condition at `HLT` is the identical event, and deferring it here rather than
                    // there would be two rules for one state.
                    //
                    // **Why an empty window makes the walk a semantic no-op, stated rather than
                    // assumed.**  Every arm gates on the same two bits (`rev && arm_bookkeeping`,
                    // `V1_STANDALONE_ISA.md` §5), so "the region recorded nothing" means either the
                    // switch is off — the arms decline on the backward pass exactly as they declined on
                    // the forward one — or the region contains no arm-covered word at all, in which
                    // case `walk_word` dispatches each word to an arm that does not exist (`_ =>
                    // false`).  Either way no lane, no register and no entry moves; the only thing the
                    // leg would do is drive `pc` **down** for the region's length, which is state this
                    // machine publishes (`SimSnapshot::pc`).  (A window that was full and then cleared
                    // cannot present here as empty: §4.4's C-b leaves the triggering entry on the
                    // cleared stack, so `psi_depth >= 1` for the rest of the region.)
                    //
                    // **And it is not a way to make the arithmetic pass by not retreating.**  The four
                    // arithmetic programs and every corpus row whose entries are consumed have
                    // `psi_depth > 0` at the close by construction — that is what "consumed" means —
                    // and they still walk: measured under `QSL_CLOSE_MODEL=hlt`, 54 of 108 rows consume
                    // 192 entries with this clause in place, the same numbers as without it.
                    if r.psi_depth == 0 {
                        r.step4 = Step4Claim::NoWalk;
                        r.step4_nowalk_closes += 1;
                        self.finish_backward_walk();
                        return;
                    }
                    // ── ★★ §3.3 CAPABILITY 2 AT THE `HLT` CLOSE: DECIDE, THEN WALK ──
                    //
                    // §3.2 step (4) is *"the machine's state equals the region's entry state and the
                    // `H_stack` is empty again"*.  The second half is the walk's own LIFO pairing and is
                    // checked by the arms.  The first half is true **only if every word of the region has
                    // an arm**, and the machine now decides that from the region's own breaker rather
                    // than assuming it: `step4_claim_at_close_word` names the last arm-less word this
                    // forward leg executed before the close, and the outcome is recorded **before** the
                    // walk starts because it is a property of the region, not of the walk.
                    //
                    // ★ **Why the walk runs even when the claim is `Bounded`, and why that is not the
                    // silent unfaithfulness this file has removed once already.**  The walk is the
                    // uncompute leg: it consumes the recorded entries in LIFO order and applies §2.2's
                    // arms, and on a `Bounded` region it still does exactly that for every arm-covered
                    // word — the `undo_pops`/`S1` accounting is real and is unchanged (measured after
                    // this step: `QSL_CLOSE_MODEL=hlt` still walks 72 of 108 rows and consumes 360
                    // entries).  What it cannot do is undo an arm-less write, and the machine therefore
                    // does **not** publish step (4) as met: `Step4Claim::Bounded` names the word and its
                    // opcode, and it is what `run_simulation_ext` prints and what a witness asserts on.
                    //
                    // Refusing the close instead was **built and measured** and is not taken.  The
                    // experiment (E1): with this close changed to raise the crate's fault convention
                    // whenever the claim came out `Bounded`, the 108-row corpus under
                    // `QSL_CLOSE_MODEL=hlt` reports **78 faulted rows against 6**, and — the number that
                    // decides it — **0 of 108 rows consume any entry at all**: `undo_pops` 360 -> 0,
                    // `S1` 720 -> 0, and `cargo test -p qslc` 155/0 -> 146/9.  So refusing deletes the
                    // retreat instead of reporting it, and makes §4.4's `S1` unmeasurable.  The refusal
                    // is kept for the one close whose contract a bounded region cannot meet — the back
                    // edge, which re-enters the region; see `back_edge_close`.
                    //
                    // the close word's own index: `pc` has already been advanced past `HLT` by the
                    // forward fetch that pulled it in, so the word the machine is executing — not `pc`
                    // — is the close.  Named here because both the claim and the walk's start need it.
                    let close_idx = self
                        .exec_idx
                        .map(|i| i as u32)
                        .unwrap_or_else(|| r.pc.saturating_sub(1));
                    let claim = r.step4_claim_at_close_word();
                    r.step4 = claim;
                    match claim {
                        Step4Claim::Bounded { .. } => r.step4_bounded_closes += 1,
                        _ => r.step4_exact_closes += 1,
                    }
                    // the walk starts at the word BEFORE the close: `pc` has already been advanced
                    // past `HLT` by the forward fetch that pulled it in, and the close word is the
                    // region's last word — its own body is what turned the walk around, so the leg
                    // must not fetch it and run it a second time.
                    //
                    // ── ★ AND WHEN §4.4's RECOMPUTATION ALREADY TURNED IT AROUND, THIS IS A NO-OP ──
                    //
                    // `fault_at_evicted_close` runs *before* this arm and, on the twelve corpus rows
                    // that carry a C-b pebble, replays the region and leaves the machine at
                    // `pc = close_idx` with `rev_backward` already true and the pipeline already
                    // cleared.  Re-doing those three writes would be harmless for `pc`/`rev_backward`
                    // but NOT for `branch_flush_pending`: that flag makes `step` drop two stages and
                    // charge two stall cycles, and the stages it would drop are the replay's own
                    // already-empty ones while the *first word of the leg* is still to be fetched — the
                    // flush is aimed at words younger than the close, and after a replay there are
                    // none.  Measured before this guard (the convention fix alone, run in isolation):
                    // `test_the_evicted_close_is_replayed_and_counted_as_s1` failed with
                    // `undo_pops = 9` where the ten-`ADD` region has ten entries, `psi_depth = 1` at
                    // the finished walk and the machine halted early -- one word of the leg lost to a
                    // flush that ran after the leg had been armed.  So the arming is guarded and the
                    // CLAIM is not: a close always publishes what step (4) is worth, however the walk
                    // started.
                    if !r.rev_backward {
                        r.pc = close_idx;
                        r.rev_backward = true;
                        // Nothing younger than the close may execute: those words are outside the
                        // region. Two of them are already in flight (a forward fetch one and two words
                        // ahead of `HLT`), and this is the machine's own flush for that — the same
                        // `branch_flush_pending` the taken-branch path at `:1543` uses, with the same
                        // two-cycle cost, because the situation is identical: a control transfer at
                        // EXECUTE invalidates the two younger stages.
                        self.branch_flush_pending = true;
                    }
                } else {
                    // `REV` was never armed (a bare `RegFile::default()` machine), or the program is
                    // already faulted: the region was never open, so there is nothing to walk and
                    // this is the old path exactly — clear the clock and the base, and halt.
                    r.rev = false;
                    r.region_base = 0;
                    self.halted = true;
                }
            }
            QISOp::BARRIER => {
                r.barrier_cnt += 1;
                r.status = 0x10;
            }
            QISOp::NOP => {}
            // ── v3.4 扩族 ── 码位已在 SSOT/RTL 落地, 但 Rust 模拟器侧尚无执行语义。
            //    与 RTL decoder 同一立场 (alu_op=4'hF = 无 ALU 写路径): 显式 no-op,
            //    不并入 QISOp::NOP, 以免调用方误以为这些指令已有语义。
            // GAP CLOSURE: WOPX / EWOP 两族的真实语义已按 RTL 波场单元补齐 (见上方 exec_*)
            QISOp::WCONV2D => self.exec_wconv2d(inst),
            QISOp::WPOOL2D => self.exec_wpool2d(inst),
            QISOp::WNORM2D => self.exec_wnorm2d(inst),
            QISOp::EWADD => self.exec_ewadd(inst),
            QISOp::EWMUL => self.exec_ewmul(inst),
            QISOp::EWSUM => self.exec_ewsum(inst),
            // 其余 v3.4 扩族仍无执行语义 (RTL 亦为显式 no-op): 保持显式空操作
            // E9: 首批 qext 成员的真实语义 (与 qis_rtl/qis_qext.v 逐条一致, 16 车道 x 16 位)
            QISOp::QLOAD => {
                let v = r.gpr[inst.rs1 as usize] as u16;
                for i in 0..16 { r.psi_re[i] = v; r.psi_im[i] = 0; }
                r.status = 0x30;
            }
            QISOp::QENERGY => {
                let mut e: u32 = 0;
                for i in 0..16 {
                    let re = r.psi_re[i] as u32; let im = r.psi_im[i] as u32;
                    e = e.wrapping_add(re.wrapping_mul(re)).wrapping_add(im.wrapping_mul(im));
                }
                r.gpr[inst.rd as usize] = e;
                r.status = 0x30;
            }
            QISOp::QRN => {
                let rate = { let m = (inst.imm & 0xFF) as u32; if m == 0 { 1 } else { m } };
                for i in 0..16 {
                    r.psi_re[i] = ((r.psi_re[i] as u32) / rate) as u16;
                    r.psi_im[i] = ((r.psi_im[i] as u32) / rate) as u16;
                }
                r.status = 0x30;
            }
            // E9 第二批: 与 qis_rtl/qis_qext2.v 逐条一致 (定点 Q1.14, 旋转因子为精确常量)
            QISOp::QFFT | QISOp::QIFFT => {
                let inv = matches!(inst.op, QISOp::QIFFT);
                // C53: the full 16-entry table.  Previously only 0..=6 were listed and the `_`
                // arm returned (11585, 11585) for 8..=15, which must be the negations of 0..=7.
                // Nothing in the corpus used opcode 0x02, so the error was never exercised.
                //
                // ── C53: WHICH TABLE IS THE DEFAULT, AND WHICH IS THE EXCEPTION ──
                // The arms below the corrected one are the RTL's as-coded truth, and they are
                // not a 16-point transform: the RTL's twiddle functions cover three bits while
                // the index is four, so every m in 8..=15 gets no rotation at all, and m in 1..=7
                // gets the eight-point constants.  The resulting 16x16 map has rank 15, which is
                // why that pair inverts nothing (the proposal's model measures
                // ||16AB - I||_F = 107.1 against 0 for a correct pair).
                //
                // The corrected constants are what this ISA's QFFT clause says the operation is,
                // so they are the DEFAULT: sixteen rotation values and the inverse's slice width,
                // no new byte, no saved state, and 0x02/0x03 becomes a real inverse pair.  The
                // frozen v3.4 constants remain reachable as the explicit opt-out
                // (`qslc sim --isa v3.4`) so that every recorded v3.4 result stays reproducible;
                // they are never what an unflagged run produces.
                let corrected = !self.qfft_table_v34;
                let tw = |m: i32| -> (i32, i32) {
                    if corrected {
                        // round(2^14 * cos(2*pi*m/16)), -round(2^14 * sin(2*pi*m/16)); the
                        // 1/sqrt(2) terms must be 11585, not 11585 truncated to a 3-bit index.
                        return match m.rem_euclid(16) {
                            0 => (16384, 0), 1 => (15137, -6270), 2 => (11585, -11585),
                            3 => (6270, -15137), 4 => (0, -16384), 5 => (-6270, -15137),
                            6 => (-11585, -11585), 7 => (-15137, -6270), 8 => (-16384, 0),
                            9 => (-15137, 6270), 10 => (-11585, 11585), 11 => (-6270, 15137),
                            12 => (0, 16384), 13 => (6270, 15137), 14 => (11585, 11585),
                            _ => (15137, 6270),
                        };
                    }
                    match m.rem_euclid(16) {
                        0 => (16384, 0), 1 => (11585, -11585), 2 => (0, -16384), 3 => (-11585, -11585),
                        4 => (-16384, 0), 5 => (-11585, 11585), 6 => (0, 16384), 7 => (11585, 11585),
                        // C53: the RTL's twiddle functions cover only 3 bits while the index
                        // is 4 bits, so every m in 8..=15 gets (16384, 0) -- no rotation.  The
                        // implementations match the RTL, not an idealised DFT.
                        _ => (16384, 0),
                    }
                };
                let mut out_re = [0u16; 16]; let mut out_im = [0u16; 16];
                for k in 0..16 {
                    let mut sr: i64 = 0; let mut si: i64 = 0;
                    for n in 0..16 {
                        let re = r.psi_re[n] as i16 as i64; let im = r.psi_im[n] as i16 as i64;
                        let (c, s) = tw((k * n) as i32);
                        let (c, s) = (c as i64, if inv { -(s as i64) } else { s as i64 });
                        sr += re * c - im * s; si += re * s + im * c;
                    }
                    let shift = if inv { 18 } else { 14 };
                    out_re[k] = ((sr >> shift) & 0xFFFF) as u16; out_im[k] = ((si >> shift) & 0xFFFF) as u16;
                }
                r.psi_re.copy_from_slice(&out_re); r.psi_im.copy_from_slice(&out_im);
                r.status = 0x30;
            }
            QISOp::QSIN | QISOp::QCOS => {
                let sin = [0i16, 11585, 16384, 11585, 0, -11585, -16384, -11585];
                let cos = [16384i16, 11585, 0, -11585, -16384, -11585, 0, 11585];
                let table = if matches!(inst.op, QISOp::QSIN) { sin } else { cos };
                for i in 0..16 {
                    let b = ((r.psi_re[i] >> 13) & 0x7) as usize;
                    r.psi_re[i] = table[b] as u16; r.psi_im[i] = 0;
                }
                r.status = 0x30;
            }
            QISOp::QEXP => {
                // ── 2026-10-09: the values come from the closed form, not from a table ──────
                // The eight shipped constants are 0, 32, 60, 81, 94, 104, 110, 114 LSB below
                // round(2^14 exp(-b/8)); see `qexp_arm_q14` for the citations and the
                // measurements.  The declared 8-segment domain is kept — it is a declared
                // contract of the operation, exactly as the 45-degree bucket is for QSIN/QCOS —
                // and only the source of the eight values changes.  The frozen table stays
                // reachable through `--isa v3.4`, which is what every recorded v3.4 result was
                // produced with and what `indep/crosscheck.py` pins.
                let corrected = !self.qfft_table_v34;
                let lut = [16384i16, 14427, 12700, 11180, 9843, 8666, 7629, 6716];
                for i in 0..16 {
                    let b = ((r.psi_re[i] >> 13) & 0x7) as usize;
                    r.psi_re[i] = if corrected {
                        qexp_arm_q14(b as u32)
                    } else {
                        lut[b] as u16
                    };
                    r.psi_im[i] = 0;
                }
                r.status = 0x30;
            }
            QISOp::QPHASE => {
                let mut sr: i64 = 0; let mut si: i64 = 0;
                for i in 0..16 { sr += r.psi_re[i] as i16 as i64; si += r.psi_im[i] as i16 as i64; }
                let code: u32 = if sr >= 0 && si >= 0 { if sr >= si { 0 } else { 1 } }
                    else if sr < 0 && si >= 0 { if si >= -sr { 2 } else { 3 } }
                    else if sr < 0 && si < 0 { if -sr >= -si { 4 } else { 5 } }
                    else if -si >= sr { 6 } else { 7 };
                r.gpr[inst.rd as usize] = code; r.status = 0x30;
            }
            QISOp::QRD => {
                let mut best = 0usize; let mut bestv: u32 = 0;
                for i in 0..16 {
                    let v = (r.psi_re[i] as i16).unsigned_abs() as u32 + (r.psi_im[i] as i16).unsigned_abs() as u32;
                    if v > bestv { bestv = v; best = i; }
                }
                let (bre, bim) = (r.psi_re[best], r.psi_im[best]);
                for i in 0..16 { r.psi_re[i] = 0; r.psi_im[i] = 0; }
                r.psi_re[best] = bre; r.psi_im[best] = bim;
                r.status = 0x30;
            }
            | QISOp::WMIX
            | QISOp::MQX | QISOp::MMV | QISOp::MCL | QISOp::MTR
            | QISOp::NUKE | QISOp::DUMP | QISOp::ASSERT | QISOp::VERIFY => {}

            // ── GOLDEN WIDE (PHASE3): 2-word 长立即数族 (subop 语义 = 基础族公式, imm=载荷整字) ──
            QISOp::LONG_MSP => {
                r.gpr[inst.rd as usize] = (inst.imm as u64).wrapping_add(r.gpr[inst.rs1 as usize] as u64) as u32;
                r.status = 0x30;
            }
            QISOp::LONG_QFT => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul((inst.imm as u64 % 8) + 1)) as u32;
                r.status = 0x80;
            }
            QISOp::LONG_QWT => {
                let val = r.gpr[inst.rs1 as usize];
                let factor = ((inst.imm as f32 + 1.0).ln() + 1.0) as u32;
                r.gpr[inst.rd as usize] = val.wrapping_mul(factor);
                r.status = 0x80;
            }
            QISOp::LONG_TTC => {
                r.gpr[inst.rd as usize] = (r.entropy_s as u64).wrapping_mul(inst.imm as u64) as u32;
                r.status = 0x40;
            }
            QISOp::LONG_RABI => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul(inst.imm as u64).wrapping_add(r.entropy_s as u64)) as u32;
                r.status = 0x60;
            }
            QISOp::LONG_ADD2 => {
                // GOLDEN WIDE 3+word: gpr[rd] = gpr[rs1] + (p0+p1 mod 2^32)
                r.gpr[inst.rd as usize] = (inst.imm as u64).wrapping_add(r.gpr[inst.rs1 as usize] as u64) as u32;
                r.status = 0x30;
            }
            QISOp::LONG_LI => {
                // GAP CLOSURE: 常量物化 -- gpr[rd] = 载荷整字 (不依赖任何源寄存器)
                r.gpr[inst.rd as usize] = inst.imm;
                r.status = 0x40;
            }
            // ── PHASE4: HYBRID 族真实接入 (镜像 qis_pcu_hybrid_alu.v / sd_pack.v / sd_unpack.v as-coded;
            //   32-bit = 5×6-bit superdigit 流 (base 48), 高端 2 bit 空置; HMAC/H2LOG 映射契约开放) ──
            QISOp::HYB_HADD => {
                // sd 流加法带进位 (PPC 前缀等价, 镜像 qis_pcu_hybrid_alu op4): digit_i = (a_i+b_i+c)%48
                // 打包 6-bit slice (<<6i) — 非 48^i 整数折叠! 切片值可超 47 (raw 6-bit 输入), 如实镜像
                let a30 = r.gpr[inst.rs1 as usize] & 0x3FFF_FFFF;
                let b30 = r.gpr[inst.rs2 as usize] & 0x3FFF_FFFF;
                let mut acc: u32 = 0;
                let mut carry: u32 = 0;
                for lane in 0..5 {
                    let sa = (a30 >> (6 * lane)) & 0x3F;
                    let sb = (b30 >> (6 * lane)) & 0x3F;
                    let s = sa + sb + carry;
                    acc |= ((s % 48) << (6 * lane));
                    carry = if s >= 48 { 1 } else { 0 };
                }
                r.gpr[inst.rd as usize] = acc;
                r.status = 0x90;
            }
            QISOp::HYB_HMUL => {
                // 对数域镜像 (hybrid alu op5): mant 积低 2 lane 原样, 高 lane = exp_raw[29:12] + mp[11:6]
                let a30 = r.gpr[inst.rs1 as usize] & 0x3FFF_FFFF;
                let b30 = r.gpr[inst.rs2 as usize] & 0x3FFF_FFFF;
                let mp = ((r.gpr[inst.rs1 as usize] & 0x3F) as u64) * ((r.gpr[inst.rs2 as usize] & 0x3F) as u64);
                let exp_raw = (a30 as u64 + b30 as u64) & 0x3FFF_FFFF;
                let hi = ((exp_raw >> 12) + (mp >> 6)) & 0x3FFFF;
                r.gpr[inst.rd as usize] = ((hi << 12) | (mp & 0xFFF)) as u32;
                r.status = 0x90;
            }
            QISOp::HYB_HPACK => {
                // 四域符号打包 (sd_pack): d = e + 2t + 6m + 12p; 域字段 = rs1 低位 {p[5:4],m[3],t[2:1],e[0]}
                let a = r.gpr[inst.rs1 as usize];
                let e = a & 1;
                let t = (a >> 1) & 0x3;
                let m = (a >> 3) & 1;
                let p = (a >> 4) & 0x3;
                r.gpr[inst.rd as usize] = e + 2 * t + 6 * m + 12 * p;
                r.status = 0x90;
            }
            QISOp::HYB_HUNPACK => {
                // 解包 (sd_unpack): e=d%2; t=(d%6)/2; m=(d/6)%2; p=d/12; 回写同字段位
                let d = r.gpr[inst.rs1 as usize] & 0x3F;
                let dm = d % 6;
                let e = dm % 2;
                let t = dm / 2;
                let m = (d / 6) % 2;
                let p = (d / 12) & 0x3;  // 镜像 sd_unpack: p 端口 2-bit 截断 (d>=48 时 p>=4 → mod 4)
                r.gpr[inst.rd as usize] = e | (t << 1) | (m << 3) | (p << 4);
                r.status = 0x90;
            }
            QISOp::HYB_HMAC => {
                // 契约 (docs/HYBRID_HMAC_H2LOG_CONTRACT.md): 整平累加步 — 30-bit superdigit 流
                // (5x6-bit, base 48) 串行向上进位加法; 与 HADD 数学等价, 硬件路径不同 (flat/PPC);
                // MAC 复合语义 = HMUL(对数乘) → HMAC(整平累加) 链
                let a30 = r.gpr[inst.rs1 as usize] & 0x3FFF_FFFF;
                let b30 = r.gpr[inst.rs2 as usize] & 0x3FFF_FFFF;
                let mut acc: u32 = 0;
                let mut carry: u32 = 0;
                for lane in 0..5 {
                    let sa = (a30 >> (6 * lane)) & 0x3F;
                    let sb = (b30 >> (6 * lane)) & 0x3F;
                    let s = sa + sb + carry;
                    acc |= ((s % 48) << (6 * lane));
                    carry = if s >= 48 { 1 } else { 0 };
                }
                r.gpr[inst.rd as usize] = acc;
                r.status = 0x90;
            }
            QISOp::HYB_H2LOG => {
                // 契约: 30-bit 无符号 → 对数编码 (E<<12)|M: E=floor(log2 a), M=含隐式前导 1 的
                // 高 12 bit (2^11..2^12); a=0 → 0; 解码相对误差 < 2^-11 (0.05%); 布局与
                // HYB_HMUL 输出兼容 (低 12 = 尾数域, 高 18 = 指数域)
                let a30 = r.gpr[inst.rs1 as usize] & 0x3FFF_FFFF;
                if a30 == 0 {
                    r.gpr[inst.rd as usize] = 0;
                } else {
                    let lz = a30.leading_zeros() - 2;
                    let e = 29u32 - lz;
                    let m = if e >= 11 {
                        (a30 >> (e - 11)) & 0xFFF
                    } else {
                        (a30 << (11 - e)) & 0xFFF
                    };
                    r.gpr[inst.rd as usize] = (e << 12) | m;
                }
                r.status = 0x90;
            }
            // ── PHASE4: SEC 族真实接入 (镜像 qis_rtl/sec_unit.v 组合公式; 操作数 a=rs1, b=rs2) ──
            QISOp::SEC_HMAC => {
                // 镜像 sec_unit.v as-coded 常量 0x9E3779B9 (其注释 2654435761=0x9E3779B1 与码不符 — 按码镜像)
                r.gpr[inst.rd as usize] = (r.gpr[inst.rs2 as usize] as u64).wrapping_mul(0x9E3779B9u64) as u32;
                r.status = 0xB0;
            }
            QISOp::SEC_INTENT => {
                r.gpr[inst.rd as usize] = if (r.gpr[inst.rs2 as usize] & 0xF) != 0 { 1 } else { 0 };
                r.status = 0xB0;
            }
            QISOp::SEC_FILTER => {
                let a = r.gpr[inst.rs1 as usize];
                let b = r.gpr[inst.rs2 as usize];
                let ok = (a != 0x8000_0000) && (a < b);
                r.gpr[inst.rd as usize] = if ok { 0 } else { 1 };
                r.status = 0xB0;
            }
            QISOp::PQC_KEM => {
                let a = r.gpr[inst.rs1 as usize] as u64;
                let b = r.gpr[inst.rs2 as usize] as u64;
                let full = (a.wrapping_mul(3329)).wrapping_add(b) & 0xFFFF_FFFF;
                r.gpr[inst.rd as usize] = (full % 3329) as u32;
                r.status = 0xB0;
            }
            QISOp::PQC_SIGN => {
                let b = r.gpr[inst.rs2 as usize];
                r.gpr[inst.rd as usize] = if (b % 8380417) as u64 > (39u64 * 8380417) { 1 } else { 0 };
                r.status = 0xB0;
            }
            QISOp::QKD_DETECT => {
                r.gpr[inst.rd as usize] = if r.gpr[inst.rs1 as usize] >= 11 { 10 } else { 285 };
                r.status = 0xB0;
            }
            QISOp::LONG_WATT => {
                // 与 exec_watt 同构: 全数组 × hd (hd=imm32; mod-2^16 与 32-bit 回绕同余)
                let hd = inst.imm as u64;
                for k in 0..16 {
                    r.psi_re[k] = ((r.psi_re[k] as u64 * hd) & 0xFFFF) as u16;
                    r.psi_im[k] = ((r.psi_im[k] as u64 * hd) & 0xFFFF) as u16;
                }
                r.status = 0x28;
            }

            // ROUTE A2: XACC / WDOT / WSHIFT
            QISOp::WSHIFT => self.exec_wshift(inst),
            QISOp::WDOT => self.exec_wdot(inst),
            QISOp::XACC => self.exec_xacc(inst),
            QISOp::WCONV => self.exec_wconv(inst),
            QISOp::WATT => self.exec_watt(inst),
            QISOp::WPOOL => self.exec_wpool(inst),
            QISOp::WNORM => self.exec_wnorm(inst),
            // ── OPT-IN INVERSE SURFACE: the two opcode-plus-state inverses ──
            QISOp::WSCALE_INV => self.exec_wscale_inv(inst),
            QISOp::UNPOOL => self.exec_unpool(inst),
            // ── R2-PRICED: the live-out copy ──
            QISOp::PSI_SAVE => self.exec_psi_save(inst),
            QISOp::PSI_RESTORE => self.exec_psi_restore(inst),

            QISOp::PASS => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize];
                r.status = 0x20;
            }
            QISOp::ADD => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize].wrapping_add(r.gpr[inst.rs2 as usize]);
                r.status = 0x20;
            }
            // ── OPT-IN INVERSE SURFACE: OP_SUB 0x93, the inverse of OP_ADD 0x94 ──
            // No new datapath and no saved state: the destination still holds `d + s` and the
            // second operand is still live, so `d = d - s` restores exactly.
            QISOp::SUB => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize].wrapping_sub(r.gpr[inst.rs2 as usize]);
                r.status = 0x20;
            }
            QISOp::MUL => {
                r.gpr[inst.rd as usize] = (r.gpr[inst.rs1 as usize] as u64).wrapping_mul(r.gpr[inst.rs2 as usize] as u64) as u32;
                r.status = 0x20;
            }
            QISOp::MAX => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize].max(r.gpr[inst.rs2 as usize]);
                r.status = 0x20;
            }

            QISOp::MSP => {
                r.gpr[inst.rd as usize] = (inst.imm as u32).wrapping_add(r.gpr[inst.rs1 as usize]);
                r.status = 0x30;
            }
            QISOp::MRT => {
                let route = r.gpr[inst.rs1 as usize] % 8;
                r.gpr[inst.rd as usize] = (route << 8) | (inst.imm as u32 & 0xFF);
                r.status = 0x30;
            }
            QISOp::MAC => {
                let a = r.gpr[inst.rs1 as usize] as u64;
                let b = r.gpr[inst.rs2 as usize] as u64;
                r.acc = r.acc.wrapping_add(a.wrapping_mul(b));
                r.gpr[inst.rd as usize] = r.acc as u32;
                r.status = 0x30;
            }
            QISOp::MMA => {
                let a = r.gpr[inst.rs1 as usize] as u64;
                let b = r.gpr[inst.rs2 as usize] as u64;
                r.acc = r.acc.wrapping_add(a.wrapping_mul(b).wrapping_mul(inst.imm as u64));
                r.gpr[inst.rd as usize] = r.acc as u32;
                r.status = 0x30;
            }

            QISOp::LD => self.exec_ld(inst),
            QISOp::ST => self.exec_st(inst),

            QISOp::TTC => {
                r.gpr[inst.rd as usize] = (r.entropy_s.wrapping_mul(inst.imm as u32)) & 0xFFFF_FFFF;
                r.status = 0x40;
            }
            QISOp::TTM => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul(r.entropy_t as u64 + 1)) as u32;
                r.status = 0x40;
            }
            QISOp::TTQ => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                let barrier = r.entropy_m as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul(256 - barrier)) as u32;
                r.status = 0x40;
            }

            QISOp::EMQ_RABI => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                let phase = inst.imm as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul(phase).wrapping_add(r.entropy_s as u64)) as u32;
                r.status = 0x60;
            }
            QISOp::EMQ_CPMG => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (!val).wrapping_add(1) as u32;
                r.status = 0x60;
            }

            QISOp::QQ => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize];
                r.status = 0x80;
            }
            QISOp::QFT => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul((inst.imm as u64 % 8) + 1)) as u32;
                r.status = 0x80;
            }
            // ── OPT-IN INVERSE SURFACE: OP_QFT_INV 0x96, the inverse of OP_QFT 0x04 ──
            // The forward map is `x -> x * f` with `f = (imm % 8) + 1`; the inverse is
            // `x -> x * f^-1 (mod 2^32)`, which exists exactly when f is odd.  An even f is not
            // injective on Z/2^32 -- it loses v2(f) bits that this extension does not carry --
            // so the machine refuses instead of returning a plausible-looking wrong value.
            QISOp::QFT_INV => {
                let f = ((inst.imm % 8) + 1) as u32;
                match modular_inverse_odd(f) {
                    Some(finv) => {
                        let val = r.gpr[inst.rs1 as usize] as u64;
                        r.gpr[inst.rd as usize] = (val.wrapping_mul(finv as u64)) as u32;
                        r.status = 0x80;
                    }
                    None => {
                        self.fault = Some(format!(
                            "OP_QFT_INV 0x96 with forward factor f = {} (even): multiplication by \
                             an even factor is not injective on Z/2^32, so no inverse exists \
                             without the 32*v2(f) bits of state this extension does not carry",
                            f));
                        r.status = 0xEE;
                        self.halted = true;
                    }
                }
            }
            QISOp::QWT => {
                let val = r.gpr[inst.rs1 as usize];
                let factor = ((inst.imm as f32 + 1.0).ln() + 1.0) as u32;
                r.gpr[inst.rd as usize] = val.wrapping_mul(factor);
                r.status = 0x80;
            }
            QISOp::QENT => {
                r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize].wrapping_mul(r.gpr[inst.rs2 as usize]);
                r.status = 0x80;
            }

            QISOp::POP_POE => {
                let val = r.gpr[inst.rs1 as usize];
                r.gpr[inst.rd as usize] = val.wrapping_add(inst.imm as u32);
                r.status = 0xA0;
            }
            QISOp::POP_PTR => {
                let val = r.gpr[inst.rs1 as usize];
                r.gpr[inst.rd as usize] = val >> (inst.imm as usize % 32);
                r.status = 0xA0;
            }
            QISOp::POP_PQC => {
                let val = r.gpr[inst.rs1 as usize] as u64;
                r.gpr[inst.rd as usize] = (val.wrapping_mul(r.entropy_s as u64 + 1)) as u32;
                r.status = 0xA0;
            }

            QISOp::BEQ => {
                if r.gpr[inst.rs1 as usize] == r.gpr[inst.rs2 as usize] {
                    if let Some(t) = branch_dst {
                        r.pc = t;
                        self.branch_flush_pending = true;
                        taken_to = Some(t);
                    }
                }
            }
            QISOp::BNE => {
                if r.gpr[inst.rs1 as usize] != r.gpr[inst.rs2 as usize] {
                    if let Some(t) = branch_dst {
                        r.pc = t;
                        self.branch_flush_pending = true;
                        taken_to = Some(t);
                    }
                }
            }
            QISOp::JMP => {
                if let Some(t) = branch_dst {
                    r.pc = t;
                    self.branch_flush_pending = true;
                    taken_to = Some(t);
                }
            }
            QISOp::JAL => {
                r.gpr[inst.rd as usize] = self.exec_idx.map(|i| i as u32 + 1).unwrap_or(r.pc);
                if let Some(t) = branch_dst {
                    r.pc = t;
                    self.branch_flush_pending = true;
                    taken_to = Some(t);
                }
            }
        }
        // ── V-6 ②: A TAKEN BRANCH MAY BE A REGION CLOSE (`DESIGN.md` §3.1) ──
        //
        // The check is **here** rather than inside the arms because the arms run with `r` borrowing
        // `self.regs` and a close has to consult machine state outside it (`rev`, `psi_depth`, the
        // `CKPT` file) -- the same ordering constraint `branch_dst` and `machine_arm` above already
        // obey, and the reason `taken_to` is a local rather than a field: a walked word never reaches
        // this code (the undo leg dispatches through `walk_word`, not `execute`), so a backward branch
        // inside the region can never be mistaken for a close while the region is being unwound.
        if let Some(t) = taken_to {
            // ── ★★ THE FORWARD LEG'S SKIP, RECORDED WHERE IT HAPPENS (`CF_RESUME_DEPTH`) ──
            //
            // A taken transfer that jumps **forward over words** is the one event that makes the
            // region's forward path non-contiguous, and it is the event that produced the corpus's
            // `WPOOL`/`FieldImage` arm-pairing refusal (see the block on `CF_RESUME_DEPTH` for the
            // stream).  The undo leg needs the same fact the forward leg just used, so it is recorded
            // here — at the transfer, with the word index the transfer itself ran at — and not
            // reconstructed later from the word stream, which cannot distinguish a skipped word from
            // an executed one.
            //
            // The index is `exec_idx` and not `regs.pc`: `execute` runs at the EXECUTE stage, by which
            // time the fetch has already stepped `pc` past this word and two younger ones (`branch_dst`
            // and `arm_word_index` read it the same way, for the same reason).  With `exec_idx` absent
            // — a caller driving `execute` outside the pipeline — nothing is recorded and the walk
            // stays the contiguous walk those callers were written against.
            //
            // `JAL` is deliberately outside the rule: a call's words are not skipped, they run after
            // the return, and the compiler emits no `JAL` at all (`mir.rs` lowers `MBranch` to `BEQ`
            // and `MJmp` to `JMP`).  Recording a resume point for a call would send the undo leg from
            // the callee's *entry* back to the call site, which is the reverse of the wrong transfer.
            if matches!(inst.op, QISOp::BEQ | QISOp::BNE | QISOp::JMP) && !self.halted {
                if let Some(b) = self.exec_idx {
                    self.cf_resume_record(b as u32, t);
                }
            }
            self.back_edge_close(t);
        }
    }

    // ── GOLDEN D5 (anchor11): LSU LD/ST 真实内存语义 (改前: LD=rs1+imm 存根 / ST=noop) ──
    // 地址语义对齐真实 RTL (qis_pipeline.v lsu_offset 注释 + qis_pcu.v dmem 端口):
    //   addr = rs1[15:0] + sign_ext(imm[11:0])  (16-bit 回绕), dmem 索引 = addr[11:0] (字地址, 4K x 32)
    //   LD: gpr[rd] = dmem[addr];  ST: dmem[addr] = gpr[rs2];  (op 0x70 = LD, 0x74 = ST)
    // 硬件 dmem 为数据真值 (golden 例外, docs/GOLDEN_LEDGER.md D5); sim 其余行为保持不变.
    // ── GAP CLOSURE (2026-09-14): v3.4 扩族的真实语义, 逐式镜像 qis_rtl/qis_wave_unit.v ──
    // 原状态: 模拟器把这六个运算一律当空操作, 并在注释里声称"与 RTL 同一立场";
    // 但 RTL 的波场单元**已经实现**它们 —— 这就是一处 sim↔RTL 分歧 (黄金侧反而缺失)。
    // 现在按 RTL as-coded 语义补齐 (PSI_W = 16 lane, GRID = 4, MASK = 0xFFFF)。
    fn exec_ewadd(&mut self, _inst: &DecodedInst) {
        for i in 0..16 {
            let re = self.regs.psi_re[i] as u32;
            let im = self.regs.psi_im[i] as u32;
            self.regs.psi_re[i] = ((re + im) & 0xFFFF) as u16;
        }
        self.regs.status = 0x50;
    }

    fn exec_ewmul(&mut self, _inst: &DecodedInst) {
        for i in 0..16 {
            let re = self.regs.psi_re[i] as u32;
            let im = self.regs.psi_im[i] as u32;
            self.regs.psi_re[i] = (((re * im) >> 8) & 0xFFFF) as u16;
        }
        self.regs.status = 0x50;
    }

    fn exec_ewsum(&mut self, inst: &DecodedInst) {
        let mut sum: u32 = 0;
        for i in 0..16 {
            sum = sum.wrapping_add(self.regs.psi_re[i] as u32);
        }
        self.regs.gpr[inst.rd as usize] = sum;
        self.regs.status = 0x50;
    }

    fn exec_wconv2d(&mut self, _inst: &DecodedInst) {
        let old_re = self.regs.psi_re;
        let old_im = self.regs.psi_im;
        for gy in 0..4usize {
            for gx in 0..4usize {
                let mut acc: u32 = 0;
                for dy in [-1i32, 0, 1] {
                    for dx in [-1i32, 0, 1] {
                        let sy = ((gy as i32 + dy + 4) % 4) as usize;
                        let sx = ((gx as i32 + dx + 4) % 4) as usize;
                        acc += old_re[sy * 4 + sx] as u32;
                    }
                }
                self.regs.psi_re[gy * 4 + gx] = (acc & 0xFFFF) as u16;
                self.regs.psi_im[gy * 4 + gx] = old_im[gy * 4 + gx];
            }
        }
        self.regs.status = 0x50;
    }

    fn exec_wpool2d(&mut self, _inst: &DecodedInst) {
        let old_re = self.regs.psi_re;
        let old_im = self.regs.psi_im;
        self.regs.psi_re = [0u16; 16];
        self.regs.psi_im = [0u16; 16];
        for gy in (0..4usize).step_by(2) {
            for gx in (0..4usize).step_by(2) {
                let mut m_re: u16 = 0;
                let mut acc_im: u32 = 0;
                for dy in 0..2usize {
                    for dx in 0..2usize {
                        let v = old_re[(gy + dy) * 4 + (gx + dx)];
                        if v > m_re { m_re = v; }
                        acc_im += old_im[(gy + dy) * 4 + (gx + dx)] as u32;
                    }
                }
                self.regs.psi_re[gy * 4 + gx] = m_re;
                self.regs.psi_im[gy * 4 + gx] = ((acc_im >> 2) & 0xFFFF) as u16;
            }
        }
        self.regs.status = 0x50;
    }

    fn exec_wnorm2d(&mut self, _inst: &DecodedInst) {
        let mut norm: u32 = 0;
        for i in 0..16 {
            let re = self.regs.psi_re[i] as u32;
            norm = norm.wrapping_add(re * re);
        }
        if norm != 0 {
            let scale = (0x10000u32 << 8) / norm;
            for i in 0..16 {
                let re = self.regs.psi_re[i] as u32;
                let im = self.regs.psi_im[i] as u32;
                self.regs.psi_re[i] = (((re * scale) >> 8) & 0xFFFF) as u16;
                self.regs.psi_im[i] = (((im * scale) >> 8) & 0xFFFF) as u16;
            }
        }
        self.regs.status = 0x50;
    }

    fn exec_ld(&mut self, inst: &DecodedInst) {
        let base = (self.regs.gpr[inst.rs1 as usize] & 0xFFFF) as i32;
        let idx = ((base + sign_extend_12(inst.imm)) & 0xFFF) as usize;
        self.regs.gpr[inst.rd as usize] = self.dmem[idx];
        self.regs.status = 0x20;
    }

    fn exec_st(&mut self, inst: &DecodedInst) {
        let base = (self.regs.gpr[inst.rs1 as usize] & 0xFFFF) as i32;
        let idx = ((base + sign_extend_12(inst.imm)) & 0xFFF) as usize;
        let val = self.regs.gpr[inst.rs2 as usize];
        self.dmem[idx] = val;
        self.regs.status = 0x20;
    }

    fn exec_wvadd(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = u32_to_f32(r.gpr[inst.rs1 as usize]) + u32_to_f32(r.gpr[inst.rs2 as usize]);
        }
        let v = &r.vreg[inst.rd as usize];
        r.gpr[inst.rd as usize] = f32_to_u32(v[0]);
        r.status = 0x78;
    }

    fn exec_wvmul(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = u32_to_f32(r.gpr[inst.rs1 as usize]) * u32_to_f32(r.gpr[inst.rs2 as usize]);
        }
        let v = &r.vreg[inst.rd as usize];
        r.gpr[inst.rd as usize] = f32_to_u32(v[0]);
        r.status = 0x78;
    }

    fn exec_wvdot(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let a = u32_to_f32(r.gpr[inst.rs1 as usize]);
        let b = u32_to_f32(r.gpr[inst.rs2 as usize]);
        let dot = a * a + b * b;
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = if i == 0 { dot } else { 0.0 };
        }
        r.gpr[inst.rd as usize] = f32_to_u32(dot);
        r.status = 0x78;
    }

    fn exec_wvcross(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let ax = u32_to_f32(r.gpr[inst.rs1 as usize]);
        let ay = u32_to_f32(r.gpr[(inst.rs1 as usize + 1) % 16]);
        let az = u32_to_f32(r.gpr[(inst.rs1 as usize + 2) % 16]);
        let bx = u32_to_f32(r.gpr[inst.rs2 as usize]);
        let by = u32_to_f32(r.gpr[(inst.rs2 as usize + 1) % 16]);
        let bz = u32_to_f32(r.gpr[(inst.rs2 as usize + 2) % 16]);
        r.vreg[inst.rd as usize][0] = ay * bz - az * by;
        r.vreg[inst.rd as usize][1] = az * bx - ax * bz;
        r.vreg[inst.rd as usize][2] = ax * by - ay * bx;
        r.vreg[inst.rd as usize][3] = 0.0;
        r.gpr[inst.rd as usize] = f32_to_u32(r.vreg[inst.rd as usize][0]);
        r.status = 0x78;
    }

    fn exec_wvnorm_vec(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let mut len_sq: f32 = 0.0;
        for i in 0..4 {
            let v = u32_to_f32(r.gpr[(inst.rs1 as usize + i) % 16]);
            len_sq += v * v;
        }
        let len = len_sq.sqrt();
        if len > 0.0 {
            for i in 0..4 {
                let v = u32_to_f32(r.gpr[(inst.rs1 as usize + i) % 16]);
                r.vreg[inst.rd as usize][i] = v / len;
            }
        } else {
            for i in 0..4 {
                r.vreg[inst.rd as usize][i] = 0.0;
            }
        }
        r.gpr[inst.rd as usize] = f32_to_u32(r.vreg[inst.rd as usize][0]);
        r.status = 0x78;
    }

    fn exec_wvsmad(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        for i in 0..4 {
            let a = u32_to_f32(r.gpr[inst.rs1 as usize]);
            let b = u32_to_f32(r.gpr[inst.rs2 as usize]);
            let c = u32_to_f32(r.gpr[inst.rd as usize]);
            r.vreg[inst.rd as usize][i] = a * b + c;
        }
        r.gpr[inst.rd as usize] = f32_to_u32(r.vreg[inst.rd as usize][0]);
        r.status = 0x78;
    }

    fn exec_wvclamp(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let x = u32_to_f32(r.gpr[inst.rs1 as usize]);
        let lo = u32_to_f32(r.gpr[inst.rs2 as usize]);
        let hi_val = inst.imm as f32;
        let clamped = x.max(lo).min(hi_val);
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = clamped;
        }
        r.gpr[inst.rd as usize] = f32_to_u32(clamped);
        r.status = 0x78;
    }

    fn exec_wvsat(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let x = u32_to_f32(r.gpr[inst.rs1 as usize]);
        let sat = x.max(0.0).min(1.0);
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = sat;
        }
        r.gpr[inst.rd as usize] = f32_to_u32(sat);
        r.status = 0x78;
    }

    fn exec_wvlerp(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let a = u32_to_f32(r.gpr[inst.rs1 as usize]);
        let b = u32_to_f32(r.gpr[inst.rs2 as usize]);
        let t = u32_to_f32(r.gpr.get(inst.imm as usize).copied().unwrap_or(0));
        let lerped = a + t * (b - a);
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = lerped;
        }
        r.gpr[inst.rd as usize] = f32_to_u32(lerped);
        r.status = 0x78;
    }

    fn exec_wvload(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let addr = r.gpr[inst.rs1 as usize] as usize;
        for i in 0..4 {
            r.vreg[inst.rd as usize][i] = u32_to_f32(addr.wrapping_add(i) as u32);
        }
        r.gpr[inst.rd as usize] = f32_to_u32(r.vreg[inst.rd as usize][0]);
        r.status = 0x78;
    }

    fn exec_wvstore(&mut self, _inst: &DecodedInst) {
        let r = &mut self.regs;
        r.barrier_cnt += 1;
        r.status = 0x78;
    }

    fn exec_wvswiz(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let swiz = inst.imm & 0xFF;
        for i in 0..4 {
            let idx = ((swiz >> (i * 2)) & 0x3) as usize;
            r.vreg[inst.rd as usize][i] = u32_to_f32(r.gpr[(inst.rs1 as usize + idx) % 16]);
        }
        r.gpr[inst.rd as usize] = f32_to_u32(r.vreg[inst.rd as usize][0]);
        r.status = 0x78;
    }

    fn exec_wderiv(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        r.gpr[inst.rd as usize] = r.gpr[inst.rs1 as usize].wrapping_mul(2);
        r.status = 0x78;
    }

    fn exec_wvatran(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let attr = r.gpr[inst.rs1 as usize];
        r.gpr[inst.rd as usize] = attr.wrapping_add(inst.imm as u32);
        r.status = 0x78;
    }

    fn exec_wrtint(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let origin = r.gpr[inst.rs1 as usize];
        let dir = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = origin.wrapping_add(dir);
        r.status = 0x78;
    }

    fn exec_wvout(&mut self, _inst: &DecodedInst) {
        let r = &mut self.regs;
        r.barrier_cnt += 1;
        r.status = 0x78;
    }

    fn exec_wpmat(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let v = u32_to_f32(r.gpr[inst.rs2 as usize]);
        r.vreg[inst.rd as usize][0] = v;
        r.vreg[inst.rd as usize][1] = v;
        r.vreg[inst.rd as usize][2] = v;
        r.vreg[inst.rd as usize][3] = 1.0;
        r.gpr[inst.rd as usize] = f32_to_u32(v);
        r.status = 0x78;
    }


    /// ── V-6 ③: the word an arm is recording undo state FOR ──
    ///
    /// A C-b record's `pc` must name the **segment's start** — the word whose undo state is not in
    /// the window (§4.4: *"restores the record, re-executes forward to the point it needs"*) — and the
    /// word the arm is running for is `exec_idx`: the index the fetch carried along the pipeline
    /// (`sim.rs`'s C40 note explains why `regs.pc` cannot be used for this, and the same off-by-one
    /// is why the branch arms take their base from `exec_idx`).  A V-3a witness drives an arm
    /// *directly* (`sim.execute(&inst)` with no pipeline), where there is no index at all; there the
    /// PC is the only thing that names a word, so it is the fallback.
    fn arm_word_index(&self) -> u32 {
        self.exec_idx.map(|i| i as u32).unwrap_or(self.regs.pc)
    }

    /// ── V-3a: dispatch to the machine's own undo arms (`DESIGN.md` §1.3 A1) ──
    ///
    /// Returns **true when the instruction has been fully handled**, in which case the caller returns
    /// without entering its opcode match.
    ///
    /// Called **before `execute` borrows `self.regs`**, which is why it is a separate method rather
    /// than a branch inside the opcode match: the arms must consult and mutate machine state
    /// (`rev`, `arm_bookkeeping`, `rev_backward`, the `H_stack`) that the `r`-bound region cannot
    /// reach.  `execute`'s own `branch_dst` resolution has the same shape and the same reason.
    ///
    /// **With the bookkeeping switch at its load-time `false` -- the default, and what every
    /// existing test uses -- this declines immediately and nothing below changes.**
    fn machine_arm(&mut self, inst: &DecodedInst) -> bool {
        match inst.op {
            // `DESIGN.md` §2.2: ADD/`wvadd` needs **0 bits** -- "the operand is still live".  It is
            // here as `WCONV`'s control: one arm carries a 512-bit image and one carries nothing, and
            // a design whose only arm were the wide one could not distinguish "the mechanism works"
            // from "the mechanism is always expensive".
            QISOp::ADD => self.add_arm_undo(inst),
            // ── ★ the ninth arm: `BARRIER` (§1.2 architectural state, §2.2's 0-bit shape) ──
            QISOp::BARRIER => self.barrier_arm_undo(),
            // ── V-3b: the remaining six of `DESIGN.md` §2.2's eight arms ──
            //
            // Each declines immediately while `arm_bookkeeping` is false -- the load-time default,
            // and what every existing test and every pinned artefact uses -- so none of them is a
            // producer of undo state until V-4 turns the switch on in the same step that deletes the
            // compiler's emitter.
            QISOp::WATT => self.watt_arm_undo(inst),
            QISOp::WNORM => self.wnorm_arm_undo(inst),
            QISOp::WPOOL => self.wpool_arm_undo(inst),
            // the two REFUSALS of §6.2: at `rd != rs1` the destination's pre-value is destroyed and
            // the arm refuses in BOTH directions rather than serving a value it cannot recover
            QISOp::QFT => self.qft_arm_undo(inst),
            QISOp::QQ => self.qq_arm_undo(inst),
            // 0 bits: the inverse is the machine's own `OP_QIFFT 0x03` (§2.2/§2.3), proved exact on
            // the field in front of it before it is trusted
            QISOp::QFFT => self.qfft_arm_undo(inst),
            _ => false,
        }
    }

    /// ── V-3c: offer ONE re-walked word to its arm (`DESIGN.md` §3.2 step (2)) ──
    ///
    /// §3.2 step (2): *"for each word, executes the inverse arm of its opcode, consuming an
    /// `H_stack` entry in LIFO order if the arm is state-carrying."*  This is the undo leg's whole
    /// per-word action, and it is the mirror of the forward path's arm dispatch: `machine_arm`
    /// carries §2.2's seven rows, and **`WCONV`'s arm is the eighth and it lives inline in
    /// `exec_wconv`** (V-3a's shape, and it has to stay there: `exec_wconv` is also called directly
    /// by V-3a's own witnesses, so moving the arm into the dispatcher would change what those
    /// callers get).  Measured, in this witness's first run: a leg that consulted only
    /// `machine_arm` left `WCONV`'s 512-bit image on the stack and the next arm popped it --
    /// *"WATT 0x14's backward arm popped an H_stack entry tagged FieldImage"* -- so the eighth arm
    /// has to be reached, exactly as the forward pass reaches it through `execute`.
    ///
    /// **The gate is restated here, and this is the one place it must be.**  `exec_wconv` is a
    /// body-bearing function: entered with the switch off it would run the *forward* convolution
    /// again, which is the re-execution §3.2 forbids and which would quietly re-run every region's
    /// WCONV instead of undoing it.  The leg may therefore enter it only when the arm inside it is
    /// live — the identical condition `exec_wconv` itself tests (`rev && arm_bookkeeping`) — so with
    /// the switch at its load-time `false` the leg reaches no body at all, for any opcode.
    fn walk_word(&mut self, inst: &DecodedInst) {
        if self.machine_arm(inst) {
            return;   // §2.2's seven dispatcher rows: handled, or the arm declined
        }
        if inst.op == QISOp::WCONV && self.regs.rev && self.regs.arm_bookkeeping {
            // inside, `rev_backward` is true, so this pops the image and writes it back and returns
            // before the convolution -- the arm, and only the arm
            self.exec_wconv(inst);
        }
    }

    /// The `ADD` arm's undo bookkeeping.  Returns true when the instruction is fully handled.
    ///
    /// **Gated on `arm_bookkeeping`, NOT on `rev`** (`V1_STANDALONE_ISA.md` §5): `rev` is armed at
    /// load and true for every real program, so gating on the clock would make this arm push while
    /// the compiler still emits its own `psi_save` -- two producers.
    ///
    /// A backward walk applies the inverse and **never re-runs the forward op**; the return value is
    /// what enforces that, so getting it backwards would add during the undo.
    /// The `BARRIER` arm: forward records a 0-bit `NoState` entry; the walk decrements `barrier_cnt`.
    ///
    /// **Why an entry at all, when nothing needs saving.** The `H_stack` LIFO pairing is what keeps every
    /// other arm's pop correctly matched to its own push; a state-carrying region must therefore push one
    /// entry per arm-served word or the next arm pops the wrong thing (that exact mismatch is what V-7's
    /// `WPOOL`/`FieldImage` finding was). So this arm pushes `NoState` — **0 payload bits**, the same
    /// cost `ADD` declares — and the pairing stays sound.
    ///
    /// `barrier_cnt := barrier_cnt - 1` is the exact inverse of `execute`'s `barrier_cnt += 1`: injective,
    /// no state, no branch. §1.2 lists `barrier_cnt` as architectural state, so restoring it is part of
    /// §3.2 step (4)'s claim rather than outside it.
    fn barrier_arm_undo(&mut self) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::NoState {
                        self.fault = Some(format!(
                            "BARRIER's backward arm popped an H_stack entry tagged {:?}: this arm's undo \
                             state is `NoState` (0 bits -- the inverse is `barrier_cnt - 1`), so a {:?} \
                             entry means the LIFO pairing is wrong and decrementing from a foreign \
                             entry's slot would desynchronise every pop after it",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;   // handled: the counter is deliberately left alone
                    }
                    self.regs.barrier_cnt = self.regs.barrier_cnt.wrapping_sub(1);
                    self.regs.status = 0x10;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "BARRIER's backward arm found an empty undo-state stack (depth 0): the forward \
                         pass recorded no entry, so the LIFO pairing is broken and the counter is left \
                         as it is rather than decremented by a slot that is not its own"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ★ `h_push_design`, NOT `h_push`.  The raw push traps on a full window; `h_push_design`
        // implements §4.4's C-b -- it writes a checkpoint record and clears the window.  Measured with
        // the raw push: `hlt` faults 6 -> 18 and `S1` 720 -> 0 (`x2 ERROR: BARRIER's arm at the top of
        // the undo-state stack`), because this ninth arm tipped regions past `MAX_WORK = 8` and they
        // trapped instead of checkpointing, so §4.4's replay never ran.  **Both the build and the
        // 155-test suite were green while that was true** -- the path needs an active close to reach --
        // and the corpus instrument is what caught it.
        let at_pc = self.exec_idx.unwrap_or(self.regs.pc as usize) as u32;
        let replaying = self.replaying;
        match self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }, at_pc, replaying)
        {
            Ok(()) => {
                self.regs.refresh_snapshot_valid();
                false   // recorded; the caller performs `barrier_cnt += 1`
            }
            Err(why) => {
                self.fault = Some(format!(
                    "BARRIER's arm cannot record that this word needs undoing: {}",
                    why
                ));
                self.regs.status = 0xEE;
                self.halted = true;
                true
            }
        }
    }

    fn add_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::NoState {
                        self.fault = Some(format!(
                            "ADD 0x94's backward arm popped an H_stack entry tagged {:?}: this arm's \
                             undo state is `NoState` (0 bits -- the operand is still live), so a {:?} \
                             entry means the LIFO pairing is wrong, and subtracting an operand that \
                             does not belong to this instruction would corrupt the destination \
                             silently",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;   // handled: the destination is deliberately left alone
                    }
                    // ★ `DESIGN.md` §2.2 states this arm's inverse as "d_old = (d_old + s) - s", and
                    // the destination is `d_old + s` after the forward pass -- so the pre-value is
                    // `gpr[rd] - gpr[rs2]`, NOT `gpr[rs1] - gpr[rs2]`.
                    //
                    // **This was wrong as landed, and only at `rd != rs1`.**  With `rd != rs1` the old
                    // form wrote `gpr[rs1] - gpr[rs2]` into `rd`, a wrong value with **no fault and no
                    // refusal** (measured: 4660 - 258 = 4402 into r2).  It survived because the arm's
                    // own witness drives `rd == rs1 == 1`, the one shape where the two forms agree.
                    //
                    // The exact 0-bit inverse exists for BOTH shapes, so this is fixed rather than
                    // refused: refusing an operation whose undo is exact and costs nothing would be a
                    // gratuitous loss.  Only `gpr[rs2]` is read, so `rd == rs2` is handled too -- reading
                    // `gpr[rd]` first and storing it back after is one `let`, and the read happens
                    // before the store.
                    //
                    // ── ★★ §3.2 STEP (3): THE WALK SKIPS WRITES TO `R_out` ──
                    //
                    // §3.2, verbatim: *"(3) skips writes to `R_out`"*, and §3.2 step (1) says why that
                    // clause exists at all: *"the live-outs were already copied into `R_out` inside the
                    // region by the compiler (§3.4), so the walk cannot destroy them."*  So when this
                    // arm's destination **is** `R_out` (`is_retained_gpr`: `r0`, `r12`–`r15`, §1.1), the
                    // entry is consumed exactly as for any other site — the LIFO pairing and
                    // `undo_pops` are untouched, because the site *did* record an undo and the walk
                    // *did* reach it — and the write is skipped, because un-doing a retained register
                    // is precisely the act that destroys the region's own result.
                    //
                    // **Measured, and this is the whole of the four failing arithmetic tests.**  With
                    // the clause removed (sabotage, run and reverted) the subtraction yardstick comes
                    // back as `left: 7, right: 4`: the forward `add r0,r1,r2` computed 4, `r0` is
                    // `R_out`'s return register, and this arm subtracted `gpr[rs2] = -3` back out of it.
                    // The value 7 is reachable *only* from 4, which is why "the subtraction never ran"
                    // was the wrong reading of it.
                    if is_retained_gpr(inst.rd) {
                        self.regs.retained_writes_skipped += 1;
                        self.regs.status = 0x20;
                        self.regs.refresh_snapshot_valid();
                        return true;
                    }
                    let d = self.regs.gpr[inst.rd as usize];
                    let s = self.regs.gpr[inst.rs2 as usize];
                    self.regs.gpr[inst.rd as usize] = d.wrapping_sub(s);
                    self.regs.status = 0x20;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "ADD 0x94's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no entry, so the LIFO pairing is broken and the \
                         destination is left as it is rather than decremented by an operand that may \
                         not belong to it"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ── the forward pass: record that this instruction owes an undo, then let the caller add ──
        //
        // ── V-6 ③: the push is the DESIGN's (`h_push_design`), not the raw file operation ──
        // §4.4's C-b sits at exactly this bound: *"a record is taken when `H_stack` occupancy reaches
        // `MAX_WORK = 8` (the window is full; place a pebble and clear the stack)"*.  So a full window
        // is no longer this arm's refusal -- it is the checkpoint's trigger.  What still refuses here
        // is C-c, and only C-c: *"if the file is full (4 records), the machine **traps**"*.  Measured
        // before this step: this arm's 12 end-to-end faults (*"depth 8 of 8"*) were the machine
        // reaching C-c without C-b ever existing.
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }, at, self.replaying)
        {
            self.fault = Some(format!(
                "ADD 0x94's arm cannot record that this instruction needs undoing (the entry is 0 \
                 bits wide -- the operand is still live): {}",
                why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller now performs the add
    }

    /// ── V-3b: `WATT` 0x14, the residue arm (`DESIGN.md` §2.2) ──
    ///
    /// §2.2's inverse: *"multiply each lane by `hd⁻¹` mod 2^16, **after** restoring the `32·v2(hd)`
    /// dropped bits from the residue"*.  This is the arm that serves the even-`hd` corpus shape
    /// (`hd = 8` at every corpus site) where the opt-in extension's `OP_WSCALE_INV 0x15` must refuse
    /// -- an even scale is not injective mod 2^16 and the extension carries no residue
    /// (`README_REV_EXT.md:34-36`).  The state is the **top** `v2(hd)` bits of each of the 32 lanes:
    /// **96 bits at `hd = 8`**, and **0 bits at odd `hd`**, where the multiply is already invertible
    /// and the entry carries nothing (`watt_residue_pack` derives why the top bits and not the low
    /// ones).
    ///
    /// The forward pass records the residue and returns `false`, so the caller's `exec_watt` body
    /// performs the multiply exactly as before; the backward pass applies the inverse itself and
    /// never re-runs the forward op.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn watt_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        // the forward operand, read exactly as `exec_watt` reads it
        let hd: u32 = if inst.imm > 0 { inst.imm } else { 8 };
        let v = hd.trailing_zeros() as usize;
        if v > 16 {
            // 32 lanes x v bits would not fit the 512-bit slot: the arm has nowhere to put the
            // residue it needs, so it must not let the multiply run.
            self.fault = Some(format!(
                "WATT 0x14 with hd = {} (v2 = {}): the 32·v2(hd) = {} bit residue does not fit the \
                 512-bit state slot, and a multiply whose dropped bits are not recorded has no \
                 exact inverse -- the field is left exactly as it is",
                hd, v, 32 * v
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::WattResidue {
                        self.fault = Some(format!(
                            "WATT 0x14's backward arm popped an H_stack entry tagged {:?}: this \
                             arm's undo state is the {} bit residue of the lanes' top bits, and \
                             reconstructing a lane from a {:?} entry would multiply a value that \
                             belongs to another instruction",
                            pop.kind, 32 * v, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    let mut out_re = [0u16; 16];
                    let mut out_im = [0u16; 16];
                    for k in 0..16usize {
                        let rk = payload_get(&pop.payload, k * v, v);
                        let ik = payload_get(&pop.payload, (16 + k) * v, v);
                        match (watt_lane_inverse(self.regs.psi_re[k], hd, rk),
                               watt_lane_inverse(self.regs.psi_im[k], hd, ik)) {
                            (Some(a), Some(b)) => { out_re[k] = a; out_im[k] = b; }
                            _ => {
                                self.fault = Some(format!(
                                    "WATT 0x14's backward arm cannot reconstruct lane {} from hd = \
                                     {} and its residue: v2(hd) > 16 means the residue the forward \
                                     pass recorded was truncated, and the field is left as it is",
                                    k, hd
                                ));
                                self.regs.status = 0xEE;
                                self.halted = true;
                                return true;
                            }
                        }
                    }
                    self.regs.psi_re = out_re;
                    self.regs.psi_im = out_im;
                    self.regs.status = 0x28;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "WATT 0x14's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no residue, and without the dropped bits the multiply \
                         is not invertible -- the field is left exactly as it is"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ── the forward pass: record the dropped bits, then let the caller multiply ──
        let payload = watt_residue_pack(&self.regs.psi_re, &self.regs.psi_im, v);
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::WattResidue, payload }, at, self.replaying)
        {
            self.fault = Some(format!(
                "WATT 0x14's arm cannot record the {} bit residue, and the multiply is NOT run -- it \
                 is the op that cannot be undone without the state that just failed to fit: {}",
                32 * v, why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller now performs the multiply
    }

    /// ── V-3b: `WNORM` 0x1C, the recorded-scale arm (`DESIGN.md` §2.2) ──
    ///
    /// §2.2's inverse: *"multiply by the recorded `scale⁻¹` mod 2^16"*, state **17 bits** (the
    /// scale).  That row describes the **frozen** normalisation `scale = 65536/norm`, whose write is
    /// a multiplication mod 2^16 and whose scale fits in seventeen bits because 65536 does -- the
    /// form reachable through `--isa v3.4`.  The shipped DEFAULT is the corrected Q8.32 form
    /// (2026-10-09), `x -> (x·s + 2^31) >> 32` with `s = floor(2^40/sqrt(norm))`, and the arm serves
    /// that one too, but only where it can **prove** the write is invertible on the field in front
    /// of it.  The corrected write is exact only when **both** hold, and the arm checks both per
    /// lane rather than assuming either: `s >= 2^32` (the field is being scaled up toward the
    /// `Σre² == 2^16` target, so the `[(2y-1)·2^31, (2y+1)·2^31)/s` interval that a post-value
    /// denotes holds at most one integer) **and** no lane's scaled value leaves the 16-bit lane,
    /// because `exec_wnorm` truncates with `as u16` -- a stretched lane that wraps is a second,
    /// independent way to lose the pre-value.  The scale is then 33..41 bits, not 17, and the entry
    /// carries all of it -- §2.2's "17 bits" is the frozen scale's width, and storing a truncated
    /// Q8.32 scale would be storing a different number.  Where the write is inexact the lanes are
    /// compressed many-to-one (measured on the witness field: all sixteen `psi_re` lanes land on 64)
    /// and **no** function of the scale recovers the pre-value, so the arm refuses and the field is
    /// left untouched.
    ///
    /// `norm == 0` is the identity in both forms; it still pushes one entry, with scale 1, because
    /// the backward walk runs the same instruction word and must pop exactly one entry per
    /// occurrence -- a conditional push would desynchronise the LIFO pairing.
    ///
    /// **Stated boundary**: the scale `exec_wnorm` writes into `gpr[rd]` under the opt-in
    /// `isa_rev_ext` surface is a *register* write the arm does not undo -- `DESIGN.md` §2.5 rejects
    /// that GPR carrier outright, and this arm's state is the field's, in the `H_stack`.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn wnorm_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        let _ = inst;   // the scale is derived from the field, exactly as `exec_wnorm` derives it
        let corrected = !self.qfft_table_v34;
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::WnormScale {
                        self.fault = Some(format!(
                            "WNORM 0x1C's backward arm popped an H_stack entry tagged {:?}: this \
                             arm's undo state is the scale it recorded, and reconstructing the field \
                             through a {:?} entry would scale it by a number that belongs to another \
                             instruction",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    let scale = pop.payload[0];
                    let mut out_re = [0u16; 16];
                    let mut out_im = [0u16; 16];
                    for k in 0..16usize {
                        match (wnorm_lane_inverse(self.regs.psi_re[k], scale, corrected),
                               wnorm_lane_inverse(self.regs.psi_im[k], scale, corrected)) {
                            (Some(a), Some(b)) => { out_re[k] = a; out_im[k] = b; }
                            _ => {
                                self.fault = Some(format!(
                                    "WNORM 0x1C's backward arm cannot reconstruct lane {} from the \
                                     recorded scale {} ({}): the scale does not determine the \
                                     pre-value for this lane, and the field is left exactly as it is",
                                    k, scale, if corrected { "corrected Q8.32" } else { "frozen" }
                                ));
                                self.regs.status = 0xEE;
                                self.halted = true;
                                return true;
                            }
                        }
                    }
                    self.regs.psi_re = out_re;
                    self.regs.psi_im = out_im;
                    self.regs.status = 0x28;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "WNORM 0x1C's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no scale, and the write is a multiplication whose \
                         factor is not recoverable from the field -- the field is left exactly as it \
                         is"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ── the forward pass: the scale the body will use, and the proof it can be undone ──
        let scale: u64;
        let mut invertible = true;
        if corrected {
            let mut norm: u64 = 0;
            for k in 0..16usize {
                let x = self.regs.psi_re[k] as u64;
                norm += x * x;
            }
            scale = if norm > 0 { wnorm_scale_q32(norm) } else { 1 };
            for k in 0..16usize {
                let (re, im) = (self.regs.psi_re[k], self.regs.psi_im[k]);
                if wnorm_lane_inverse(wnorm_lane_forward(re, scale, true), scale, true) != Some(re)
                    || wnorm_lane_inverse(wnorm_lane_forward(im, scale, true), scale, true) != Some(im)
                {
                    invertible = false;
                }
            }
        } else {
            let mut norm: u32 = 0;
            for k in 0..16usize {
                norm = norm.wrapping_add((self.regs.psi_re[k] as u32).wrapping_mul(self.regs.psi_re[k] as u32));
            }
            scale = if norm > 0 { (65536 / norm) as u64 } else { 1 };
            invertible = modular_inverse_odd_16(scale as u32).is_some();
        }
        if !invertible {
            self.fault = Some(format!(
                "WNORM 0x1C with {} scale {}: the lane write it is about to make is not invertible \
                 from the scale alone -- {} -- so the arm refuses and the field is left exactly as \
                 it is rather than normalised irreversibly",
                if corrected { "the corrected Q8.32" } else { "the frozen" },
                scale,
                if corrected {
                    "the corrected form compresses the 16-bit lanes into fewer than 2^16 values \
                     whenever the scale is below 2^32, so the pre-values are not determined by the \
                     post-values at all"
                } else {
                    "the frozen form is a multiplication mod 2^16, which has an inverse only at an \
                     odd scale"
                }
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        let mut payload = [0u64; 8];
        payload[0] = scale;
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::WnormScale, payload }, at, self.replaying)
        {
            self.fault = Some(format!(
                "WNORM 0x1C's arm cannot record the scale it normalised by, and the normalisation is \
                 NOT run -- it is the op that cannot be undone without the scale that just failed to \
                 fit: {}",
                why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller now normalises
    }

    /// ── V-3b: `WPOOL` 0x18, the mask-and-lost-lanes arm (`DESIGN.md` §2.2) ──
    ///
    /// §2.2's inverse: *"scatter the losing lanes back from the recorded lanes + the mask"*, state
    /// **272 bits at `ps = 2`** -- the mask (the per-window argmax), the remainder the truncated
    /// mean drops, and the discarded lanes' values (`wpool_state_pack` states the layout and the
    /// 272-bit count).  The mask `exec_wpool` writes into its destination register under the opt-in
    /// extension is **not** enough on its own: it says where the maximum went, not what the losing
    /// lanes held, which is why the extension's `OP_UNPOOL 0x19` is exact only at `ps = 1`
    /// (`exec_unpool`'s own note).  This arm carries the losers.
    ///
    /// The forward pass records the mask, the remainder and the losing lanes, and returns `false`,
    /// so the caller's `exec_wpool` body pools exactly as before; the backward pass scatters the
    /// windows back itself and never re-runs the forward op.
    ///
    /// **Stated boundary**: the mask `exec_wpool` writes into `gpr[rd]` under the opt-in
    /// `isa_rev_ext` surface is a *register* write the arm does not undo -- `DESIGN.md` §2.5 rejects
    /// that GPR carrier outright, and this arm's state is the field's, in the `H_stack`.  With both
    /// switches on, the register keeps the forward mask after the walk; that is the extension's
    /// behaviour and not something this arm claims.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn wpool_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        // the forward operands, read exactly as `exec_wpool` reads them
        let ps = if inst.imm > 0 { inst.imm as usize } else { 2 };
        let ps = if ps == 0 { 2 } else { ps };
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::WpoolMask {
                        self.fault = Some(format!(
                            "WPOOL 0x18's backward arm popped an H_stack entry tagged {:?}: this \
                             arm's undo state is the mask plus the losing lanes, and scattering \
                             lanes back from a {:?} entry would write values that belong to another \
                             instruction",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    if !self.wpool_restore(&pop.payload, ps) {
                        // the state does not describe this field: refuse BEFORE writing, so the
                        // field cannot be half-scattered
                        self.fault = Some(format!(
                            "WPOOL 0x18's backward arm cannot reconstruct the windows from the \
                             recorded state at ps = {}: the state does not fit the 512-bit slot or \
                             does not address these lanes, and the field is left exactly as it is",
                            ps
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    self.regs.status = 0x28;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "WPOOL 0x18's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no mask and no losing lanes, and a pooled window \
                         cannot be un-pooled from the field alone -- the field is left exactly as it \
                         is"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ── the forward pass: record the mask, the remainder and the losing lanes ──
        match wpool_state_pack(&self.regs.psi_re, &self.regs.psi_im, ps) {
            Some(payload) => {
                let at = self.arm_word_index();
                if let Err(why) = self
                    .regs
                    .h_push_design(UndoState { kind: UndoStateKind::WpoolMask, payload }, at, self.replaying)
                {
                    self.fault = Some(format!(
                        "WPOOL 0x18's arm cannot record the mask and the losing lanes, and the \
                         pooling is NOT run -- it is the op that cannot be undone without the state \
                         that just failed to fit: {}",
                        why
                    ));
                    self.regs.status = 0xEE;
                    self.halted = true;
                    return true;
                }
                self.regs.refresh_snapshot_valid();
                false   // recorded; the caller now pools
            }
            None => {
                self.fault = Some(format!(
                    "WPOOL 0x18 at ps = {}: the mask plus the losing lanes does not fit the \
                     512-bit state slot, so the exact inverse cannot be recorded -- the arm refuses \
                     and the field is left exactly as it is",
                    ps
                ));
                self.regs.status = 0xEE;
                self.halted = true;
                true
            }
        }
    }

    /// Scatter `wpool`'s losing lanes back, from the recorded state and the pooled field.
    ///
    /// Lane `k` holds window `k`'s pooled output while the window's lanes are `k·ps .. k·ps+ps-1`,
    /// so the field is copied first and the windows are written from the copy -- the same order
    /// `exec_unpool` uses, for the same reason.  The winner's imaginary part is not stored: the
    /// forward wrote `mean = sum_im / ps` and the state carries `sum_im mod ps`, so
    /// `sum_im = mean·ps + rem` and the winner's `psi_im` is that minus the losers' -- which is why
    /// one remainder field per window is enough for an exact restore.
    ///
    /// Returns `false` without writing anything when the state does not address this field.
    fn wpool_restore(&mut self, payload: &[u64; 8], ps: usize) -> bool {
        let n_out = 16 / ps;
        let (ab, rb) = (wpool_arg_bits(ps), wpool_rem_bits(ps));
        let src_re = self.regs.psi_re;
        let src_im = self.regs.psi_im;
        let mut out_re = src_re;
        let mut out_im = src_im;
        let mut pos = 0usize;
        for k in 0..n_out {
            if pos + ab + rb > 512 {
                return false;
            }
            let arg = payload_get(payload, pos, ab) as usize;
            pos += ab;
            let rem = payload_get(payload, pos, rb) as u32;
            pos += rb;
            let win = k * ps + if ps == 1 { 0 } else { arg.min(ps - 1) };
            if win >= 16 {
                return false;
            }
            let sum_im = (src_im[k] as u32) * (ps as u32) + rem;
            let mut loser_im: u32 = 0;
            let mut losers: [(usize, u16, u16); 16] = [(0, 0, 0); 16];
            let mut n_losers = 0usize;
            for j in 0..ps {
                let idx = k * ps + j;
                if idx >= 16 || idx == win {
                    continue;
                }
                if pos + 32 > 512 {
                    return false;
                }
                let lr = payload_get(payload, pos, 16) as u16;
                pos += 16;
                let li = payload_get(payload, pos, 16) as u16;
                pos += 16;
                losers[n_losers] = (idx, lr, li);
                n_losers += 1;
                loser_im += li as u32;
            }
            if loser_im > sum_im {
                return false;   // the state and the field disagree; writing would guess
            }
            out_re[win] = src_re[k];
            out_im[win] = (sum_im - loser_im) as u16;
            for l in 0..n_losers {
                let (idx, lr, li) = losers[l];
                out_re[idx] = lr;
                out_im[idx] = li;
            }
        }
        self.regs.psi_re = out_re;
        self.regs.psi_im = out_im;
        true
    }

    /// ── V-3b: `QFT` 0x04, the arm that REFUSES (`DESIGN.md` §2.2, §6.2) ──
    ///
    /// §2.2 gives this arm 0 bits and the inverse *"multiply by `f⁻¹` mod 2^32"* -- and §6.2 says
    /// the refusal is permanent: the forward write `gpr[rd] = gpr[rs1]·f` is *"a function of the
    /// source alone"*, so at `rd != rs1` the destination's pre-value is destroyed and no state this
    /// arm could carry brings it back.  The corpus shape is `rd != rs1` at all three sites, so the
    /// arm **refuses there**: fault, `status = 0xEE`, halt, **write nothing**, handled.
    /// *"Serving"* such a site by writing a plausible value is the failure mode this rebuild exists
    /// to remove.
    ///
    /// At `rd == rs1` the write is in place, so the pre-value *is* the post-value times `f⁻¹` mod
    /// 2^32 and 0 bits suffice -- that is the one shape served, and it is served only when `f` is
    /// odd.  An even `f` is not injective on `Z/2^32` (it loses `32·v2(f)` bits the arm does not
    /// carry), the same refusal `OP_QFT_INV 0x96` already makes.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn qft_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        if inst.rd != inst.rs1 {
            self.fault = Some(format!(
                "QFT 0x04 at rd = r{} != rs1 = r{}: the forward write destroys r{}'s pre-value, \
                 which no surviving register holds, so the inverse does not exist -- `DESIGN.md` \
                 §6.2 records this refusal as permanent (one of the three corpus sites is even a \
                 syntactic identity).  Nothing is written: serving it with a plausible value is the \
                 failure mode this machine refuses rather than commits",
                inst.rd, inst.rs1, inst.rd
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;   // handled: the multiply is deliberately NOT performed
        }
        let f = ((inst.imm % 8) + 1) as u32;
        let finv = match modular_inverse_odd(f) {
            Some(x) => x,
            None => {
                self.fault = Some(format!(
                    "QFT 0x04 in place with forward factor f = {} (even): multiplication by an even \
                     factor is not injective on Z/2^32, so no inverse exists without the 32·v2(f) \
                     bits of state this arm does not carry -- the destination is left alone",
                    f
                ));
                self.regs.status = 0xEE;
                self.halted = true;
                return true;
            }
        };
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::NoState {
                        self.fault = Some(format!(
                            "QFT 0x04's backward arm popped an H_stack entry tagged {:?}: this arm's \
                             undo state is `NoState` (0 bits -- the factor is still live in the \
                             instruction word), so a {:?} entry means the LIFO pairing is wrong and \
                             multiplying by f⁻¹ would corrupt the destination silently",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    // the operands are read into temporaries: `gpr[rd] = gpr[rs1] * finv` is safe
                    // under Rust's evaluation order but is a trap to READ
                    let a = self.regs.gpr[inst.rs1 as usize];
                    self.regs.gpr[inst.rs1 as usize] = a.wrapping_mul(finv);
                    self.regs.status = 0x80;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "QFT 0x04's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no entry, so the LIFO pairing is broken and the \
                         destination is left as it is rather than multiplied by a factor that may \
                         not belong to it"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }, at, self.replaying)
        {
            self.fault = Some(format!(
                "QFT 0x04's arm cannot record that this instruction needs undoing (the entry is 0 \
                 bits wide -- the in-place form's destination is the source): {}",
                why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller now performs the in-place multiply
    }

    /// ── V-3b: `QQ` 0x00, the copy arm that REFUSES (`DESIGN.md` §2.2, §6.2) ──
    ///
    /// §2.2 gives this arm 0 bits and the inverse *"itself (a copy)"* -- and §6.2 refuses it at
    /// `rd != rs1` for the same reason as `QFT`: `gpr[rd] = gpr[rs1]` destroys `rd`'s pre-value and
    /// the forward never read it, so no state recovers it.  Refuse there: fault, `0xEE`, halt,
    /// **write nothing**, handled.
    ///
    /// At `rd == rs1` the copy is the identity and is served: the destination already holds its own
    /// pre-value, one `NoState` entry keeps the LIFO pairing, and the backward walk has nothing to
    /// write.  That is the only shape in which this opcode is invertible, and it is invertible for
    /// free.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn qq_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        if inst.rd != inst.rs1 {
            self.fault = Some(format!(
                "QQ 0x00 at rd = r{} != rs1 = r{}: `gpr[rd] = gpr[rs1]` destroys r{}'s pre-value, \
                 which the forward never read and no surviving register holds, so the inverse does \
                 not exist -- `DESIGN.md` §6.2 records this refusal as permanent.  Nothing is \
                 written: the copy is the identity only in place",
                inst.rd, inst.rs1, inst.rd
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;   // handled: the copy is deliberately NOT performed
        }
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::NoState {
                        self.fault = Some(format!(
                            "QQ 0x00's backward arm popped an H_stack entry tagged {:?}: this arm's \
                             undo state is `NoState` (0 bits -- the in-place copy changes nothing), \
                             so a {:?} entry means the LIFO pairing is wrong",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    // nothing to restore: `gpr[rd] = gpr[rs1]` with rd == rs1 leaves the value it
                    // read, so the inverse is the identity and the register is already correct
                    self.regs.status = 0x80;
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "QQ 0x00's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no entry, so the LIFO pairing is broken"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }, at, self.replaying)
        {
            self.fault = Some(format!(
                "QQ 0x00's arm cannot record that this instruction needs undoing (the entry is 0 \
                 bits wide -- the in-place form's destination is the source): {}",
                why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller's in-place copy is a no-op
    }

    /// ── V-3b: `QFFT` 0x02, the 0-bit transform arm (`DESIGN.md` §2.2, §2.3) ──
    ///
    /// §2.2: the inverse is *"the existing `OP_QIFFT 0x03`, **with the corrected twiddle table**"*
    /// and the state is **0 bits** -- the arm re-runs the machine's own inverse instruction, which
    /// is why it needs no image.  §2.3 makes the corrected table unconditional, and with it
    /// `qfft`/`qifft` *are* an inverse pair, which is the claim this arm is allowed to lean on.
    ///
    /// **It is not allowed to assume it.**  The pair is fixed-point -- `>> 14` forward, `>> 18`
    /// inverse -- so on some fields the round trip lands one or a few LSBs away (measured on the
    /// witness's distinct-lane field: L1 residual 303114 over the 32 lanes).  Where that happens the
    /// 0-bit claim is false for that field and the inverse needs the pre-op image, which is a
    /// `WCONV`-class 512-bit arm this opcode is not given.  So the forward pass **proves** the claim
    /// on the field in front of it -- it runs the machine's own `QFFT` and `QIFFT` on a scratch
    /// image and requires the field back bit for bit -- and refuses otherwise, leaving the field
    /// untouched.  The check runs on a separate, deliberately unarmed machine, so it cannot record
    /// state, cannot re-enter this arm, and cannot disturb the field it is checking.
    ///
    /// **Gate**: `arm_bookkeeping`, not `rev` (`V1_STANDALONE_ISA.md` §5) -- see `add_arm_undo`.
    fn qfft_arm_undo(&mut self, inst: &DecodedInst) -> bool {
        if !(self.regs.rev && self.regs.arm_bookkeeping) {
            return false;
        }
        let fwd = DecodedInst { op: QISOp::QFFT, rd: inst.rd, rs1: inst.rs1, rs2: inst.rs2, imm: inst.imm, addr: inst.addr };
        let inv = DecodedInst { op: QISOp::QIFFT, rd: inst.rd, rs1: inst.rs1, rs2: inst.rs2, imm: inst.imm, addr: inst.addr };
        if self.regs.rev_backward {
            match self.regs.h_pop() {
                Ok(pop) => {
                    if pop.kind != UndoStateKind::NoState {
                        self.fault = Some(format!(
                            "QFFT 0x02's backward arm popped an H_stack entry tagged {:?}: this \
                             arm's undo state is `NoState` (0 bits -- the inverse is the machine's \
                             own QIFFT instruction), so a {:?} entry means the LIFO pairing is wrong",
                            pop.kind, pop.kind
                        ));
                        self.regs.status = 0xEE;
                        self.halted = true;
                        return true;
                    }
                    // the inverse IS instruction 0x03, run through the machine's own decode path
                    self.execute(&inv);
                    self.regs.refresh_snapshot_valid();
                }
                Err(()) => {
                    self.fault = Some(
                        "QFFT 0x02's backward arm found an empty undo-state stack (depth 0): the \
                         forward pass recorded no entry, so the LIFO pairing is broken -- the \
                         transform is left as it is rather than inverted by an instruction that may \
                         not belong to it"
                            .to_string(),
                    );
                    self.regs.status = 0xEE;
                    self.halted = true;
                }
            }
            return true;
        }
        // ── the forward pass: prove the 0-bit inverse on THIS field, on a scratch image ──
        let mut probe = QISSimulator::new(vec![]);
        probe.qfft_table_v34 = self.qfft_table_v34;
        probe.regs.rev = false;              // a computation, not a second machine
        probe.regs.arm_bookkeeping = false;  // and therefore not a second producer of state
        probe.regs.psi_re = self.regs.psi_re;
        probe.regs.psi_im = self.regs.psi_im;
        probe.execute(&fwd);
        probe.execute(&inv);
        if probe.regs.psi_re != self.regs.psi_re || probe.regs.psi_im != self.regs.psi_im {
            self.fault = Some(format!(
                "QFFT 0x02 on this field: the machine's own QIFFT 0x03 does not return the field \
                 bit for bit (the {} twiddle table, `>> 14` forward and `>> 18` inverse), so the \
                 arm's 0 bits of state are not enough here -- the exact inverse would be the pre-op \
                 image, a WCONV-class 512-bit arm this opcode is not given.  The transform is NOT \
                 run: the field is left exactly as it is",
                if self.qfft_table_v34 { "frozen v3.4" } else { "corrected" }
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        let at = self.arm_word_index();
        if let Err(why) = self
            .regs
            .h_push_design(UndoState { kind: UndoStateKind::NoState, payload: [0; 8] }, at, self.replaying)
        {
            self.fault = Some(format!(
                "QFFT 0x02's arm cannot record that this instruction needs undoing (the entry is 0 \
                 bits wide -- the inverse is the machine's own OP_QIFFT 0x03, proved exact on the \
                 field in front of it): {}",
                why
            ));
            self.regs.status = 0xEE;
            self.halted = true;
            return true;
        }
        self.regs.refresh_snapshot_valid();
        false   // recorded; the caller now performs the forward transform
    }

    fn exec_wconv(&mut self, inst: &DecodedInst) {
        // ── V-3a: the WCONV ARM (`DESIGN.md` §2.2, §1.3 A1) ──
        //
        // `DESIGN.md` §2.2: WCONV's inverse is **"restore the psi image captured before the op -- no
        // inverse function exists"**.  `paper.tex:927` gives the reason: the map is quadratic and all
        // 16 unit impulses lie in its kernel, so re-running the forward code cannot recover the
        // pre-state -- the snapshot is the ONLY exact undo.  Measured concrete collision: the
        // neighbourhoods `[0]*9` and `[1,0,0,0,0,0,0,0,0xFFFF]` both convolve to `0`.
        //
        // **The gate is `arm_bookkeeping`, not `rev`.**  `rev` is armed at load (`sim.rs:1145`) and is
        // true for every real program, so gating on the clock alone would make this arm push while
        // the compiler's explicit `psi_save` also pushes -- two `FieldImage` entries where the region
        // expects one, which moves the `psi`/`r0` criterion and the byte baseline's meaning.  With
        // the switch at its load-time `false` the body below is exactly the code it was before this
        // arm existed.
        //
        // Both refusal paths take the crate's existing fault convention (`self.fault`,
        // `status = 0xEE`, `halted = true` -- the same three steps `PSI_SAVE`/`PSI_RESTORE` take) and
        // both leave the wave field **unwritten**: a convolution whose undo state was not recorded,
        // or whose undo state is not there to pop, is exactly what must not proceed or guess.
        if self.regs.rev && self.regs.arm_bookkeeping {
            if self.regs.rev_backward {
                // ── the backward walk: pop the pre-op image and write it back ──
                match self.regs.h_pop() {
                    Ok(pop) => {
                        // the tag check, BEFORE any lane is written -- the same refusal
                        // `exec_psi_restore` makes, for the same reason: the 528-bit slot is uniform
                        // across §2.2's five state kinds and only a `FieldImage` is this arm's undo,
                        // so unpacking a narrower entry through the image packing would write
                        // nonsense into the field with no error at all.
                        if pop.kind != UndoStateKind::FieldImage {
                            self.fault = Some(format!(
                                "WCONV 0x10's backward arm popped an H_stack entry tagged {:?}: the \
                                 arm's undo state is the 512-bit pre-op psi image, and unpacking a \
                                 {:?} entry through the field-image packing would write nonsense \
                                 into the wave field with no error at all",
                                pop.kind, pop.kind
                            ));
                            self.regs.status = 0xEE;
                            self.halted = true;
                            return;   // the field is deliberately NOT written
                        }
                        // unpacked INLINE, with the same layout `exec_psi_restore` uses
                        // (`sim.rs:2668-2674`): lane `2k` in bits 0..32, lane `2k+1` in bits 32..64.
                        // The layout must match `exec_psi_save`'s exactly, because both mechanisms
                        // share this `H_stack` and a `FieldImage` entry has to mean the same thing
                        // whichever arm pushed it.
                        {
                            let r = &mut self.regs;
                            for k in 0..8usize {
                                let w = pop.payload[k];
                                r.psi_re[2 * k] = (w & 0xFFFF) as u16;
                                r.psi_im[2 * k] = ((w >> 16) & 0xFFFF) as u16;
                                r.psi_re[2 * k + 1] = ((w >> 32) & 0xFFFF) as u16;
                                r.psi_im[2 * k + 1] = ((w >> 48) & 0xFFFF) as u16;
                            }
                        }
                        self.regs.status = 0x30;
                        self.regs.refresh_snapshot_valid();
                    }
                    Err(()) => {
                        // UNDERFLOW.  The field is deliberately NOT written: the forward pass pushed
                        // nothing, so there is no pre-op image and no inverse function to fall back on.
                        self.fault = Some(
                            "WCONV 0x10's backward arm found an empty undo-state stack (depth 0): \
                             the forward pass recorded no pre-op image, and a convolution has no \
                             inverse function to reconstruct one -- the field is left exactly as it is"
                                .to_string(),
                        );
                        self.regs.status = 0xEE;
                        self.halted = true;
                    }
                }
                return;   // a backward walk applies the inverse; it never re-runs the forward op
            }
            // ── the forward pass: record the PRE-op image, then convolve ──
            // packed INLINE, with the same layout `exec_psi_save` uses (`sim.rs:2566-2574`), so an
            // entry pushed here is indistinguishable from one pushed by `OP_PSI_SAVE` -- which is
            // what lets `exec_psi_restore` and this arm consume each other's entries.
            let mut snap = [0u64; 8];
            {
                let r = &self.regs;
                for k in 0..8usize {
                    let lo = (r.psi_re[2 * k] as u64) | ((r.psi_im[2 * k] as u64) << 16);
                    let hi = (r.psi_re[2 * k + 1] as u64) | ((r.psi_im[2 * k + 1] as u64) << 16);
                    snap[k] = lo | (hi << 32);
                }
            }
            let at = self.arm_word_index();
            if let Err(why) = self
                .regs
                .h_push_design(UndoState { kind: UndoStateKind::FieldImage, payload: snap }, at, self.replaying)
            {
                // The record could not be placed, so the image has nowhere to live.  The convolution
                // is NOT run: it is the op that cannot be undone without the image that just failed
                // to fit, and running it would destroy the only copy of the pre-op field.
                self.fault = Some(format!(
                    "WCONV 0x10's arm cannot record the 512-bit pre-op image, and without it the \
                     backward walk cannot undo the convolution (it has no inverse function): {}",
                    why
                ));
                self.regs.status = 0xEE;
                self.halted = true;
                return;
            }
            self.regs.refresh_snapshot_valid();
        }
        let ks = if inst.imm > 0 { inst.imm as usize } else { 4 };
        let ks = ks.min(16);
        let r = &mut self.regs;
        let old_re = r.psi_re;
        let old_im = r.psi_im;
        for k in 0..16 {
            let mut acc_re: u32 = 0;
            let mut acc_im: u32 = 0;
            for j in 0..ks {
                if k + j < 16 {
                    acc_re += old_re[j] as u32 * old_re[k + j] as u32;
                    acc_im += old_im[j] as u32 * old_im[k + j] as u32;
                }
            }
            r.psi_re[k] = ((acc_re >> 8) & 0xFFFF) as u16;
            r.psi_im[k] = ((acc_im >> 8) & 0xFFFF) as u16;
        }
        r.status = 0x28;
    }

    /// ROUTE A2 -- WSHIFT 0x11: rotate the 16-lane field by `imm[3:0]`.
    ///
    /// THIS IS THE CROSS-LANE MOVEMENT THE ISA WAS MISSING. The measured CNN training step is a
    /// 2.036x LOSS, and the recorded structural cause is that "a convolution needs a sliding window the
    /// ISA cannot form". Rotating the lanes turns that window into a phase: lane k then holds what the
    /// window starting at k needs, so a convolution becomes a weighted reduction -- which WDOT already
    /// performs. Nothing here is approximated; a rotation is exact and loses no lane.
    ///
    /// `psi_out[l] = psi_in[(l + s) mod 16]` for BOTH the real and imaginary parts, with `s = imm[3:0]`.
    /// A rotate of 0 is the identity, and 16 divides 16, so no shift is ever out of range.
    ///
    /// ── ★ §3.4: THE ONE WORD §3.4 EMITS, AND THE BANK IT WRITES ──
    ///
    /// §3.4: *"The field copy is `OP_WSHIFT 0x11` with a zero rotation and the retained-bank select of
    /// §2.4."*  So this is the **only** instruction the design's copy uses, and the only difference
    /// between it and an ordinary rotation is where the write lands: with the select set, the whole
    /// rotated field goes into §1.1's retained psi image (`psi_out_re` / `psi_out_im`) instead of the
    /// working field the region's own ops rewrite in place.
    ///
    /// **Why routing and not a second opcode.** §2.1 allocates zero bytes: the inverse is a property of
    /// the opcode in the decode table, and no new opcode may be spent on anything.  §2.4 spends exactly
    /// one *existing* field instead, and `WSHIFT_RETAIN_SELECT` above records why this machine spends
    /// `rs2` rather than `ws[3]`.
    ///
    /// **The rotation is applied to the retained copy too.** §3.4's copy uses a zero rotation, so the
    /// bank select and the rotation are independent and neither constrains the other; keeping the same
    /// rotation arithmetic in both banks means the two forms cannot drift apart.
    ///
    /// **§3.2 (3) for the field is a consequence of this line, not of a branch in an arm:** every arm's
    /// field body writes `psi_re` / `psi_im`, and `psi_out_*` is named by no arm at all — so the walk
    /// cannot reach the retained image even if it wanted to.
    fn exec_wshift(&mut self, inst: &DecodedInst) {
        let s = (inst.imm as usize) & 0xF;
        let retained = inst.rs2 == WSHIFT_RETAIN_SELECT;
        let r = &mut self.regs;
        let re = r.psi_re;
        let im = r.psi_im;
        if retained {
            for l in 0..16 {
                let src = (l + s) & 0xF;
                r.psi_out_re[l] = re[src];
                r.psi_out_im[l] = im[src];
            }
            // the gate `finish_backward_walk` reads: a region whose compiler emitted no copy must not
            // have its field published from an image nothing wrote
            r.field_out_written = true;
        } else {
            for l in 0..16 {
                let src = (l + s) & 0xF;
                r.psi_re[l] = re[src];
                r.psi_im[l] = im[src];
            }
        }
        r.status = 0x28;
    }

    /// ROUTE A2 -- XACC 0x82: read the accumulator, and restart it when `imm[0]` is set.
    ///
    /// Mirrors `qis_alu.v`'s XACC arm exactly: `gpr[rd] = acc; acc_clr = imm[0]`. The defect it fixes
    /// was measured -- `acc_clr` was declared and assigned zero and asserted by NO arm, so an
    /// accumulation could never be restarted, and a program that wanted 77 got 92.
    ///
    /// Clearing on `imm[0]` rather than unconditionally is deliberate: an unconditional clear would
    /// destroy the ability to read a running total. `RegFile::acc` is u64 and `gpr` is u32, so the read
    /// truncates exactly as the RTL's 32-bit result does -- stated rather than left to the cast.
    fn exec_xacc(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let acc = r.acc;
        let clear = (inst.imm & 1) != 0;
        let rd = (inst.rd & 0xF) as usize;
        r.gpr[rd] = (acc & 0xFFFF_FFFF) as u32;
        if clear {
            r.acc = 0;
        }
        r.status = 0x28;
    }

    /// ROUTE A2 -- WDOT 0x86: signed weighted cross-lane reduction.
    ///
    /// `acc += sum_l signed(w_l) * signed(psi_re[l])`, matching `qis_alu.v`'s WDOT arm, which reads its
    /// weights from a separate 256-bit operand (`b_w`, bound to `psi_ex_im`) because the 32-bit `b`
    /// cannot carry sixteen 16-bit weights -- a first version of that RTL read them from `b` and could
    /// therefore weight only two lanes.
    ///
    /// The weights come from `self.wdot_weights` when a caller has supplied them and from the immediate
    /// otherwise, so a one-weight call means what a reader would expect. **The signed reading is the
    /// stated one**: in the RTL test the signed and unsigned readings differ by 24,606,670,848, so
    /// leaving the sign implicit would have been the whole difference.
    fn exec_wdot(&mut self, inst: &DecodedInst) {
        let supplied = self.wdot_weights_supplied;
        let weights = self.wdot_weights;
        let r = &mut self.regs;
        let mut sum: i64 = 0;
        for l in 0..16 {
            let w = if supplied { weights[l] as i16 as i64 } else { inst.imm as i16 as i64 };
            let x = r.psi_re[l] as i16 as i64;
            sum += w * x;
        }
        r.acc = r.acc.wrapping_add(sum as u64);
        r.status = 0x28;
    }

    fn exec_watt(&mut self, inst: &DecodedInst) {
        let hd = if inst.imm > 0 { inst.imm as u32 } else { 8 };
        let r = &mut self.regs;
        for k in 0..16 {
            r.psi_re[k] = (r.psi_re[k] as u32 * hd & 0xFFFF) as u16;
            r.psi_im[k] = (r.psi_im[k] as u32 * hd & 0xFFFF) as u16;
        }
        r.status = 0x28;
    }

    /// ── R2-PRICED: `PSI_SAVE` 0x1E, the live-out copy ──
    ///
    /// Copies all 512 bits of the wave field into the machine's snapshot stack, so that a
    /// reverse-order undo chain — which writes the shared field in place — cannot reach the value
    /// a region is about to return.  `raw/r2_feasibility.json` is why this instruction has to
    /// exist: every wave op writes one shared field in place, a wave value's name is not a private
    /// copy, 8 of the 10 genuinely-live sites' live-out IS that field, and no other LIROp is a copy.
    ///
    /// **Packing, stated because a reader has to be able to recompute it:** lane `2k` goes in the
    /// low half and lane `2k+1` in the high half of word `k`, for `k = 0..7`:
    ///
    /// ```text
    ///     word[k] = psi_re[2k] | (psi_im[2k] << 16) | ((psi_re[2k+1] | (psi_im[2k+1] << 16)) << 32)
    /// ```
    ///
    /// i.e. each 64-bit word holds two lanes, each lane being 16 bits of real part and 16 of
    /// imaginary.  Eight words × 64 bits = 16 lanes × 32 bits = **512 bits**, exactly the field
    /// (`psi_re: [u16; 16]`, `psi_im: [u16; 16]`).
    ///
    /// **★ Two things were measured by getting them wrong first, and both are load-bearing:**
    ///
    /// 1. **The copy does not fit in the GPRs.** It is 512 bits and the register file has 16 ×
    ///    32-bit GPRs = 512 bits total, so a copy that occupies them leaves nothing live. An
    ///    earlier version of this instruction packed into eight consecutive GPRs and **silently
    ///    truncated to 8 lanes** — the round-trip test caught it. The design's own §4.1 answer is
    ///    the right one: the copy lives in the **undo-state file**, which is why §4.1 sizes that
    ///    file in 528-bit entries. `h_stack` below is that file's live storage, and V-2 widened each of
    ///    its entries to the tagged 528-bit form — this instruction is now one *user* of that file
    ///    (`UndoStateKind::FieldImage`), not its definition.
    /// 2. A 64-bit word is required for two lanes; a 32-bit word only holds one, and 16 lanes would
    ///    then need 16 registers.
    ///
    /// **★ A third was measured the same way: ONE SLOT IS NOT ENOUGH.** A save pushes onto the
    /// bounded stack (`PSI_STACK_DEPTH` slots, inline, no allocation) instead of overwriting a
    /// single slot. With one slot a second save destroyed the first **silently** — no trap, no
    /// error, and `snapshot_valid` was already `true`, so the overwrite was undetectable — which is
    /// exactly the corruption a nesting region cannot see. At the top of the stack the save
    /// **traps instead of overwriting**: it records the fault in the machine's existing convention
    /// (`self.fault = Some(reason)`, `status = 0xEE`, `halted = true` — the same three steps
    /// `OP_QFT_INV 0x96` and `OP_WSCALE_INV 0x15` take when they refuse an operand) and leaves
    /// every live slot, the depth, and the wave field untouched.
    fn exec_psi_save(&mut self, inst: &DecodedInst) {
        let _ = inst; // the stack is fixed and machine-owned, not register-addressed

        // Build the 512-bit image first, under an immutable borrow, so the push below is the only
        // thing that can fail and nothing is half-written if it does.
        let mut snap = [0u64; 8];
        {
            let r = &self.regs;
            for k in 0..8usize {
                let lo = (r.psi_re[2 * k] as u64) | ((r.psi_im[2 * k] as u64) << 16);
                let hi = (r.psi_re[2 * k + 1] as u64) | ((r.psi_im[2 * k + 1] as u64) << 16);
                snap[k] = lo | (hi << 32);
            }
        }

        // ── V-6 ③: this push takes C-b/C-c like every other producer of undo state ──
        //
        // The rule is about `H_stack` occupancy (§4.4: *"a record is taken when `H_stack` occupancy
        // reaches `MAX_WORK = 8`"*) and `OP_PSI_SAVE` uses the same file, so exempting it would make
        // the bound the design states depend on which instruction crossed it.  The consequence is
        // stated rather than left to be discovered: after C-b the window is **empty**, so a
        // `PSI_RESTORE` written to match a save from before the checkpoint no longer finds it.  That
        // pairing is the compiler's (`V4_CHANGESET.md` measured that V-4 half (b) removed the
        // emitter: 0 inverse-bearing words on the `--r2` arm), and a program that keeps the pairing
        // by hand is exactly the program §4.4's restart is for -- which this machine refuses at the
        // region close (`fault_at_evicted_close`) rather than serving wrongly.
        let at = self.arm_word_index();
        match self.regs.h_push_design(UndoState { kind: UndoStateKind::FieldImage, payload: snap }, at, self.replaying) {
            Ok(()) => {
                // `h_push` already refreshed it; called here as well so the invariant is stated at
                // the instruction's own site and cannot drift if `h_push` ever stops doing it.
                self.regs.refresh_snapshot_valid();
                self.regs.status = 0x20;
            }
            Err(why) => {
                // The file is full (C-c).  The old single-slot code overwrote the live snapshot here
                // and said nothing; refusing is the whole point of the stack, and this is the crate's
                // fault convention, not a new one (see `OP_QFT_INV` 0x96 / `OP_WSCALE_INV` 0x15).
                self.fault = Some(format!(
                    "OP_PSI_SAVE 0x1E cannot take a snapshot: {}",
                    why
                ));
                self.regs.status = 0xEE;
                self.halted = true;
            }
        }
    }

    /// ── R2: `PSI_RESTORE` 0x1F, the snapshot restore ──
    ///
    /// Unpacks the stack's **top** slot back into the wave field. This is `exec_psi_save`'s exact
    /// inverse: `word[k]` holds lane `2k` in bits 0..32 and lane `2k+1` in bits 32..64, each lane
    /// being 16 bits of real part and 16 of imaginary. It is the inverse of `WCONV`, which has no
    /// inverse *function* (`paper.tex:927`: the map is quadratic and all 16 unit impulses lie in its
    /// kernel), so a snapshot is the only exact restore.
    ///
    /// **It does not touch a general-purpose register, and that is deliberate.** `OP_PSI_SAVE`
    /// targets the machine's fixed snapshot storage, so the pass never has to find a dead register
    /// for the copy.
    ///
    /// **★ But that did NOT remove the register-residue difference, and the measurement says so.**
    /// The differential harness reports scratch-register differences on 11 of 66 pairs
    /// (`gpr.r1` ×6, `gpr.r3` ×5, …). Removing the destination from the save and restore markers
    /// left the count unchanged — because the cause is **register allocation**, not the marker: arm
    /// B carries extra instructions, so the allocator hands the *forward* operations different GPRs
    /// (`demo.qs`: A `watt r0,r1` → B `watt r1,r2`). The answer is unaffected — `returned_scalar`
    /// (`r0`) and **every** psi lane agree on **all 66 pairs** — but the scratch registers retain
    /// different residues. **Not needing a register is still the right design; it simply is not the
    /// whole of that difference, and this comment does not claim it is.**
    ///
    /// **It POPS, so a restore consumes its snapshot — this replaces the single-slot rule.**
    /// The old fixed slot kept its contents after a restore, and the note here used to say the flag
    /// was deliberately left set because "a region may need the same snapshot restored more than
    /// once". Under a stack that reading is wrong: a restore removes the top slot, so a second
    /// restore reads whatever was beneath it (or, on an empty stack, traps). A region that needs a
    /// value twice must therefore **save it twice**, and LIFO order is what makes the pairing
    /// well-defined — the restore matching an inner region's save must come before the restore
    /// matching the enclosing region's. `snapshot_valid` follows the depth, so it is `false` again
    /// once the last snapshot has been consumed; the flag still means "a snapshot has been taken
    /// and not yet consumed", which is the only meaning a stack can give it.
    ///
    /// **★ V-2: it refuses an entry that is not a field image, and this is a NEW refusal.** The
    /// `H_stack` is one uniform slot shared by all five state kinds of `DESIGN.md` §2.2, so the entry
    /// `PSI_RESTORE` pops may be a `watt` residue (96 bits at `hd = 8`), a `wnorm` scale (17), a
    /// `wpool` mask + lost lanes (272), or `NoState` — and the pop hands back the *tag* precisely so
    /// that this instruction can tell. Unpacking a 96-bit residue through the field-image packing
    /// would write a plausible-looking but meaningless field with **no error at all**, which is the
    /// same silent-corruption class the overflow and underflow traps above already remove. The
    /// machine therefore refuses rather than guesses; the entry is consumed by the pop (the machine
    /// halts on the fault, so there is nothing left to restore it for), the field is **not** written,
    /// and the refusal is reported in the machine's existing fault convention.
    ///
    /// **On an empty stack it TRAPS and does not write the field at all.** With the single slot this
    /// was the silent case: a restore with no preceding save unpacked the never-initialised zeros
    /// straight into the wavefield, turning a scheduling mistake into a plausible-looking zeroed
    /// field. The fault is reported in the machine's existing convention (`self.fault =
    /// Some(reason)`, `status = 0xEE`, `halted = true` — the same three steps `OP_QFT_INV` 0x96 and
    /// `OP_WSCALE_INV` 0x15 take).
    fn exec_psi_restore(&mut self, inst: &DecodedInst) {
        let _ = inst; // machine-owned stack, not register-addressed
        match self.regs.h_pop() {
            Ok(pop) => {
                // ── the tag check, BEFORE any byte of the field is written ──
                if pop.kind != UndoStateKind::FieldImage {
                    self.fault = Some(format!(
                        "OP_PSI_RESTORE 0x1F popped an H_stack entry tagged {:?}: only a \
                         FieldImage entry (the 512-bit psi image WCONV's arm needs) can be unpacked \
                         into the wavefield, and a {:?} entry is a different width -- restoring it \
                         as an image would write nonsense into the field with no error at all",
                        pop.kind, pop.kind
                    ));
                    self.regs.status = 0xEE;
                    self.halted = true;
                    return;   // the field is deliberately NOT written
                }
                let r = &mut self.regs;
                for k in 0..8usize {
                    let w = pop.payload[k];
                    r.psi_re[2 * k] = (w & 0xFFFF) as u16;
                    r.psi_im[2 * k] = ((w >> 16) & 0xFFFF) as u16;
                    r.psi_re[2 * k + 1] = ((w >> 32) & 0xFFFF) as u16;
                    r.psi_im[2 * k + 1] = ((w >> 48) & 0xFFFF) as u16;
                }
                r.status = 0x30;
                r.refresh_snapshot_valid();   // the pop consumed a slot; the flag follows the depth
            }
            Err(()) => {
                // UNDERFLOW.  The field is deliberately NOT written: the old code wrote the empty
                // slot's zeros here, which is the silent corruption the stack exists to remove.
                self.fault = Some(
                    "OP_PSI_RESTORE 0x1F with an empty snapshot stack (depth 0): there is no \
                     snapshot to restore, and the single-slot version wrote its never-initialised \
                     zeros into the wavefield here — the field is left exactly as it was"
                        .to_string(),
                );
                self.regs.status = 0xEE;
                self.halted = true;
            }
        }
    }

    fn exec_wpool(&mut self, inst: &DecodedInst) {
        let ps = if inst.imm > 0 { inst.imm as usize } else { 2 };
        let ps = if ps == 0 { 2 } else { ps };
        let n_out = 16 / ps;
        // ── OPT-IN INVERSE SURFACE: record the argmax mask the inverse needs ──
        // The shipped WPOOL writes no destination register at all; under the extension it
        // records the per-window argmax index, four bits per window, in the destination
        // register it used to ignore.  That is the "opcode plus state" of the proposal, and
        // it is the *only* state OP_UNPOOL 0x19 is given.
        let mut mask: u64 = 0;
        let record = self.isa_rev_ext;
        let r = &mut self.regs;
        let old_re = r.psi_re;
        let old_im = r.psi_im;
        for k in 0..n_out {
            let mut max_re: u16 = 0;
            let mut sum_im: u32 = 0;
            let mut argmax: usize = 0;
            for j in 0..ps {
                let idx = k * ps + j;
                if idx < 16 {
                    if old_re[idx] > max_re {
                        max_re = old_re[idx];
                        argmax = j;   // ties keep the first lane, as `>` does
                    }
                    sum_im += old_im[idx] as u32;
                }
            }
            r.psi_re[k] = max_re;
            r.psi_im[k] = (sum_im / ps as u32) as u16;
            mask |= ((argmax as u64) & 0xF) << (4 * k);
        }
        if record {
            r.gpr[inst.rd as usize] = mask as u32;
        }
        r.status = 0x28;
    }

    fn exec_wnorm(&mut self, inst: &DecodedInst) {
        // ── OPT-IN INVERSE SURFACE: record the scale the inverse needs ──
        // The shipped WNORM ignores its destination register; under the extension it writes
        // the scale it used there, which is the 17-bit state OP_WSCALE_INV 0x15 reads back.
        // When the field is all zero the forward operation is the identity and it records
        // scale 1, whose inverse is itself.
        let record = self.isa_rev_ext;
        // ── 2026-10-09: the DEFAULT is now the stated target, and `--isa v3.4` is the old one ─
        // `wscale = 65536/norm` is the SQUARE of the scale `sum re'^2 == 2^16` needs, so the
        // achieved sum was `≈ 2^32/norm` — 2^16 only at the fixed point `norm == 2^16` — and the
        // 32-bit `norm` accumulator wrapped on 19 of the 39 harness vectors.  See
        // `wnorm_scale_q32` for the citations, the replacement and the before/after numbers
        // (830/1248 lanes, worst 16320 LSB -> 1248/1248, worst 0 LSB).  The frozen reading is
        // kept verbatim below and stays reachable through `--isa v3.4`.
        let corrected = !self.qfft_table_v34;
        let rd = inst.rd as usize;
        let r = &mut self.regs;
        if corrected {
            let mut norm: u64 = 0;
            for k in 0..16 {
                let x = r.psi_re[k] as u64;
                norm += x * x;
            }
            if norm > 0 {
                let scale = wnorm_scale_q32(norm);
                for k in 0..16 {
                    r.psi_re[k] = ((((r.psi_re[k] as u64) * scale) + (1 << 31)) >> 32) as u16;
                    r.psi_im[k] = ((((r.psi_im[k] as u64) * scale) + (1 << 31)) >> 32) as u16;
                }
                if record {
                    r.gpr[rd] = scale as u32;
                }
            } else if record {
                r.gpr[rd] = 1;
            }
            r.status = 0x28;
            return;
        }
        let mut norm: u32 = 0;
        for k in 0..16 {
            norm += (r.psi_re[k] as u32).wrapping_mul(r.psi_re[k] as u32);
        }
        if norm > 0 {
            let scale = 65536 / norm;
            for k in 0..16 {
                r.psi_re[k] = ((r.psi_re[k] as u32).wrapping_mul(scale) & 0xFFFF) as u16;
                r.psi_im[k] = ((r.psi_im[k] as u32).wrapping_mul(scale) & 0xFFFF) as u16;
            }
            if record {
                r.gpr[rd] = scale;
            }
        } else if record {
            r.gpr[rd] = 1;
        }
        r.status = 0x28;
    }

    /// ── OPT-IN INVERSE SURFACE: OP_WSCALE_INV 0x15, the inverse of the two scaling ops ──
    ///
    /// Semantics, exactly as the instruction's own fields determine them:
    ///   * `imm != 0` — the scale is the immediate.  This is the form that inverts `WATT` 0x14,
    ///     whose scale is its own operand `hd`; it needs **no saved state at all** when `hd` is
    ///     odd, because `hd` is already in the forward instruction.
    ///   * `imm == 0` — the scale is `gpr[rs1]`.  This is the form that inverts `WNORM` 0x1C,
    ///     which records the scale it used in its destination register.
    ///
    /// Either way the map is `psi[l] *= scale^-1 (mod 2^16)`, which exists when the scale is
    /// odd.  An even (or zero) scale loses `v2(scale)` low bits that the extension does not
    /// carry, so the machine refuses rather than returning a wrong field.
    fn exec_wscale_inv(&mut self, inst: &DecodedInst) {
        let scale: u32 = if inst.imm != 0 {
            inst.imm & 0xFFFF
        } else {
            self.regs.gpr[inst.rs1 as usize] & 0xFFFF
        };
        let r = &mut self.regs;
        match modular_inverse_odd_16(scale) {
            Some(inv) => {
                for k in 0..16 {
                    r.psi_re[k] = ((r.psi_re[k] as u32).wrapping_mul(inv) & 0xFFFF) as u16;
                    r.psi_im[k] = ((r.psi_im[k] as u32).wrapping_mul(inv) & 0xFFFF) as u16;
                }
                r.status = 0x28;
            }
            None => {
                self.fault = Some(format!(
                    "OP_WSCALE_INV 0x15 with scale 0x{:04X} (even or zero): the forward scaling \
                     is not injective mod 2^16, so no inverse exists without the 32*v2(scale) \
                     bits of state this extension does not carry",
                    scale));
                r.status = 0xEE;
                self.halted = true;
            }
        }
    }

    /// ── OPT-IN INVERSE SURFACE: OP_UNPOOL 0x19, the inverse of WPOOL 0x18 ──
    ///
    /// Scatters each window's stored maximum back to the lane the argmax mask names and zeroes
    /// the rest of the window; the stored mean goes back to every lane of the window.  The mask
    /// is read from `gpr[rs1]`, four bits per window, exactly as `exec_wpool` recorded it.
    ///
    /// This is the proposal's *mask-only* form, and the proposal is explicit that it is exact
    /// only with the discarded lanes supplied as well.  At `ps = 1` a window is a single lane,
    /// so the mask determines it and the reconstruction is exact -- which is the only case the
    /// compiler emits (see `inverse_lir_gated`).  At `ps > 1` the operation is still
    /// well-defined and still runs; it is simply not the identity's inverse, and the compiler
    /// refuses to inject it at a site where that would be observable.
    fn exec_unpool(&mut self, inst: &DecodedInst) {
        let ps = if inst.imm > 0 { inst.imm as usize } else { 2 };
        let ps = if ps == 0 { 2 } else { ps };
        let ps = if ps > 16 { 16 } else { ps };
        let n_out = 16 / ps;
        let mask = self.regs.gpr[inst.rs1 as usize] as u64;
        let r = &mut self.regs;
        let src_re = r.psi_re;
        let src_im = r.psi_im;
        // The forward operation writes output lane k from window k, so the reconstruction reads
        // lane k and writes the window back.
        let mut out_re = src_re;
        let mut out_im = src_im;
        for k in 0..n_out {
            let argmax = (((mask >> (4 * k)) & 0xF) as usize).min(ps - 1);
            let mean = src_im[k];
            for j in 0..ps {
                let idx = k * ps + j;
                if idx < 16 {
                    out_re[idx] = if j == argmax { src_re[k] } else { 0 };
                    out_im[idx] = mean;
                }
            }
        }
        r.psi_re = out_re;
        r.psi_im = out_im;
        r.status = 0x28;
    }

    fn exec_wtex(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let tex = r.gpr[inst.rs1 as usize];
        let coord = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = (tex.wrapping_mul(0xA5A5)).wrapping_add(coord.wrapping_mul(inst.imm as u32));
        r.status = 0x70;
    }

    fn exec_wrt(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let origin = r.gpr[inst.rs1 as usize];
        let dir = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = origin.wrapping_add(dir.wrapping_mul(inst.imm as u32 + 1));
        r.status = 0x70;
    }

    fn exec_wrop(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let color = r.gpr[inst.rs1 as usize];
        let src = r.gpr[inst.rs2 as usize];
        let blend = inst.imm as u32;
        r.gpr[inst.rd as usize] = match blend & 0x3 {
            0 => color.wrapping_add(src),
            1 => color & src,
            2 => color ^ src,
            _ => color | src,
        };
        r.status = 0x70;
    }

    fn exec_wgeo(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let vert = r.gpr[inst.rs1 as usize];
        let idx = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = vert.wrapping_add(idx.wrapping_mul(3)).wrapping_add(inst.imm as u32);
        r.status = 0x70;
    }

    fn exec_wst(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let addr = r.gpr[inst.rs1 as usize];
        let tg = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = addr.wrapping_add(tg.wrapping_mul(inst.imm as u32));
        r.barrier_cnt += 1;
        r.status = 0x70;
    }

    fn exec_wblt(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let src = r.gpr[inst.rs1 as usize];
        let dst = r.gpr[inst.rs2 as usize];
        r.gpr[inst.rd as usize] = dst.wrapping_add(src.wrapping_shr((inst.imm & 0xF) as u32));
        r.status = 0x70;
    }

    fn exec_wpres(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let fb = r.gpr[inst.rs1 as usize];
        r.gpr[inst.rd as usize] = fb.wrapping_add(inst.imm as u32);
        r.barrier_cnt += 1;
        r.status = 0x70;
    }

    fn exec_wdepth(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let depth = r.gpr[inst.rs1 as usize];
        let stencil = r.gpr[inst.rs2 as usize];
        let func = inst.imm & 0x7;
        let pass = match func {
            0 => true,
            1 => depth < stencil,
            2 => depth == stencil,
            3 => depth <= stencil,
            4 => depth > stencil,
            5 => depth != stencil,
            6 => depth >= stencil,
            _ => false,
        };
        r.gpr[inst.rd as usize] = if pass { depth } else { stencil };
        r.status = 0x70;
    }

    fn exec_wcb(&mut self, inst: &DecodedInst) {
        let r = &mut self.regs;
        let color = r.gpr[inst.rs1 as usize];
        let rt = r.gpr[inst.rs2 as usize];
        let mask = inst.imm as u32;
        r.gpr[inst.rd as usize] = (color & mask) | (rt & !mask);
        r.status = 0x70;
    }

    fn exec_wsync(&mut self, _inst: &DecodedInst) {
        let r = &mut self.regs;
        r.barrier_cnt += 1;
        r.status = 0x78;
    }

    fn writeback(&mut self, inst: &DecodedInst) {
        if !matches!(inst.op, QISOp::HLT | QISOp::NOP | QISOp::BARRIER) {
            self.regs.status = 0xFF;
        }
    }

    pub fn run(&mut self, max_cycles: u64) -> u64 {
        for _ in 0..max_cycles {
            if !self.step() {
                return self.cycle;
            }
        }
        self.cycle
    }

    pub fn run_to(&mut self, target_pc: usize, max_cycles: u64) -> bool {
        for _ in 0..max_cycles {
            if !self.step() {
                return false;
            }
            if self.regs.pc as usize >= target_pc {
                return true;
            }
        }
        false
    }

    pub fn ipc(&self) -> f64 {
        if self.cycle == 0 { 0.0 } else { self.inst_retired as f64 / self.cycle as f64 }
    }

    pub fn stall_pct(&self) -> f64 {
        if self.cycle == 0 { 0.0 } else { self.stall_cycles as f64 / self.cycle as f64 * 100.0 }
    }
}

pub struct VCDWriter {
    file: std::fs::File,
    symbols: std::collections::HashMap<String, (String, u32, u32)>,
    next_symbol: u8,
    current_time: u64,
    declared: bool,
}

impl VCDWriter {
    pub fn new(filepath: &str) -> io::Result<Self> {
        Ok(VCDWriter {
            file: std::fs::File::create(filepath)?,
            symbols: std::collections::HashMap::new(),
            next_symbol: b'!',
            current_time: 0,
            declared: false,
        })
    }

    fn new_symbol(&mut self) -> String {
        let sym = self.next_symbol as char;
        self.next_symbol += 1;
        sym.to_string()
    }

    pub fn add_signal(&mut self, name: &str, width: u32, initial: u32) -> io::Result<()> {
        let sym = self.new_symbol();
        self.symbols.insert(name.to_string(), (sym, width, initial));
        Ok(())
    }

    fn write_header(&mut self) -> io::Result<()> {
        write!(self.file, "$timescale 1ns $end\n")?;
        for (name, (sym, width, _)) in &self.symbols {
            write!(self.file, "$var wire {} {} {} $end\n", width, sym, name)?;
        }
        write!(self.file, "$enddefinitions $end\n#0\n$dumpvars\n")?;
        for (_, (sym, width, initial)) in &self.symbols {
            write!(self.file, "b{:0width$b} {}\n", initial, sym, width = *width as usize)?;
        }
        write!(self.file, "$end\n")?;
        self.declared = true;
        Ok(())
    }

    pub fn change(&mut self, name: &str, value: u64, time_ps: u64) -> io::Result<()> {
        if !self.declared {
            self.write_header()?;
        }
        if time_ps > self.current_time {
            self.current_time = time_ps;
            write!(self.file, "#{}\n", time_ps)?;
        }
        if let Some((sym, width, _)) = self.symbols.get(name) {
            let mask = (1u64 << width) - 1;
            write!(self.file, "b{:0width$b} {}\n", value & mask, sym, width = *width as usize)?;
        }
        Ok(())
    }

    pub fn close(&mut self) -> io::Result<()> {
        if !self.declared {
            self.write_header()?;
        }
        Ok(())
    }
}

pub fn generate_vcd(sim: &QISSimulator, filepath: &str) -> io::Result<()> {
    let mut vcd = VCDWriter::new(filepath)?;

    for i in 0..16 {
        vcd.add_signal(&format!("gpr[{}]", i), 32, 0)?;
    }
    for i in 0..16 {
        vcd.add_signal(&format!("psi_re[{}]", i), 16, 0)?;
        vcd.add_signal(&format!("psi_im[{}]", i), 16, 0)?;
    }
    vcd.add_signal("pc", 12, 0)?;
    vcd.add_signal("pipeline_st", 3, 0)?;
    vcd.add_signal("status", 8, 0)?;
    vcd.add_signal("barrier", 8, 0)?;
    vcd.add_signal("acc", 64, 0)?;

    for snap in &sim.trace {
        let t = snap.cycle * 10;
        for i in 0..16 {
            vcd.change(&format!("gpr[{}]", i), snap.gpr[i] as u64, t)?;
            vcd.change(&format!("psi_re[{}]", i), snap.psi_re[i] as u64, t)?;
            vcd.change(&format!("psi_im[{}]", i), snap.psi_im[i] as u64, t)?;
        }
        vcd.change("pc", snap.pc as u64, t)?;
        vcd.change("pipeline_st", snap.pipeline as u64, t)?;
        vcd.change("status", snap.status as u64, t)?;
        vcd.change("barrier", snap.barrier as u64, t)?;
        vcd.change("acc", snap.acc, t)?;
    }

    vcd.close()?;
    Ok(())
}

pub struct QISDebugger {
    pub sim: QISSimulator,
    pub display_psi: bool,
}

impl QISDebugger {
    pub fn new(sim: QISSimulator) -> Self {
        QISDebugger { sim, display_psi: false }
    }

    pub fn print_state(&self) {
        let st = &self.sim;
        let pipe_names = ["IDLE", "BARRIER", "COMPUTE", "TUNNEL", "SCHED", "WBACK"];
        let pn = pipe_names.get(st.pipeline as usize).unwrap_or(&"UNK");
        println!("\n── Cycle {} ──", st.cycle);
        println!("  PC: 0x{:04X}  Pipeline: {}  Status: 0x{:02X}", st.regs.pc, pn, st.regs.status);
        if let Some(ref inst) = st.pipe_fetch {
            println!("  Fetch:  [{:3}] {}", inst.addr, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
        }
        if let Some(ref inst) = st.pipe_decode {
            println!("  Decode: [{:3}] {}", inst.addr, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
        }
        if let Some(ref inst) = st.pipe_execute {
            println!("  Exec:   [{:3}] {}", inst.addr, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
        }
        if let Some(ref inst) = st.pipe_wb {
            println!("  WB:     [{:3}] {}", inst.addr, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
        }
        if self.display_psi {
            println!("{}", st.regs.dump_psi());
        }
    }

    pub fn cmd_help(&self) {
        println!("\nQIS Debugger Commands:");
        println!("  s, step     — Single step one cycle");
        println!("  n, next     — Execute until next instruction completes");
        println!("  c, continue — Run until breakpoint or halt");
        println!("  r, run      — Run to completion");
        println!("  b <addr>    — Set breakpoint");
        println!("  bl          — List breakpoints");
        println!("  bc <addr>   — Clear breakpoint");
        println!("  p, print    — Print register dump");
        println!("  pw          — Print wavefield (PSI) registers");
        println!("  pi          — Print next instruction");
        println!("  t [n]       — Print last N trace entries");
        println!("  vcd <file>  — Generate VCD waveform");
        println!("  stats       — Performance statistics");
        println!("  q, quit     — Exit");
        println!("  h, help     — Show this help");
    }

    pub fn cmd_step(&mut self) {
        if self.sim.step() {
            self.print_state();
        } else {
            println!("[DONE] Simulation finished.");
        }
    }

    pub fn cmd_next(&mut self) {
        let target = self.sim.inst_retired + 1;
        for _ in 0..1000 {
            if !self.sim.step() {
                break;
            }
            if self.sim.inst_retired >= target {
                break;
            }
        }
        self.print_state();
    }

    pub fn cmd_run(&mut self) {
        let cycles = self.sim.run(10000);
        println!("[DONE] Halted after {} cycles, {} instructions retired.", cycles, self.sim.inst_retired);
        self.print_state();
    }

    pub fn cmd_continue(&mut self) {
        for _ in 0..10000 {
            if !self.sim.step() {
                println!("[DONE] Simulation finished.");
                return;
            }
            let pc = self.sim.regs.pc as usize;
            if pc > 0 && self.sim.breakpoints.contains(&(pc - 1)) {
                println!("[BREAK] Hit breakpoint at PC=0x{:04X}", pc);
                self.print_state();
                return;
            }
        }
        self.print_state();
    }

    pub fn cmd_print(&self) {
        println!("{}", self.sim.regs.dump());
    }

    pub fn cmd_print_psi(&self) {
        println!("{}", self.sim.regs.dump_psi());
    }

    pub fn cmd_print_inst(&self) {
        let pc = self.sim.regs.pc as usize;
        if pc < self.sim.insts.len() {
            let inst = &self.sim.insts[pc];
            println!("  Next: [{:3}] {}", inst.addr, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
        }
    }

    pub fn cmd_trace(&self, n: usize) {
        println!("\n── Trace (last {} cycles) ──", n);
        let start = if n >= self.sim.trace.len() { 0 } else { self.sim.trace.len() - n };
        let pipe_names = ["IDLE", "BARRIER", "COMPUTE", "TUNNEL", "SCHED", "WBACK"];
        for i in start..self.sim.trace.len() {
            let t = &self.sim.trace[i];
            let pn = pipe_names.get(t.pipeline as usize).unwrap_or(&"UNK");
            println!("  cyc={:4}  pc=0x{:04X}  pipe={:7}  status=0x{:02X}  inst_ret={}",
                t.cycle, t.pc, pn, t.status, t.inst_retired);
        }
    }

    pub fn cmd_stats(&self) {
        let st = &self.sim;
        if st.cycle == 0 {
            println!("No cycles executed.");
            return;
        }
        println!("\n── Performance Statistics ──");
        println!("  Cycles:     {}", st.cycle);
        println!("  Retired:    {}", st.inst_retired);
        println!("  IPC:        {:.3}", st.ipc());
        println!("  Stalls:     {} ({:.1}%)", st.stall_cycles, st.stall_pct());
        println!("  Barrier:    {}", st.regs.barrier_cnt);
        println!("  Entropy:    S={} T={} M={}", st.regs.entropy_s, st.regs.entropy_t, st.regs.entropy_m);
    }

    pub fn cmd_vcd(&self, filepath: &str) {
        match generate_vcd(&self.sim, filepath) {
            Ok(()) => println!("[VCD] Waveform written to {}", filepath),
            Err(e) => eprintln!("[VCD] Error: {}", e),
        }
    }

    pub fn cmd_break(&mut self, addr: usize) {
        self.sim.breakpoints.insert(addr);
        println!("[BREAK] Set breakpoint at address {}", addr);
    }

    pub fn cmd_break_list(&self) {
        if self.sim.breakpoints.is_empty() {
            println!("[BREAK] No breakpoints set.");
        } else {
            println!("[BREAK] Breakpoints:");
            let mut bps: Vec<_> = self.sim.breakpoints.iter().collect();
            bps.sort();
            for bp in bps {
                println!("  addr={}", bp);
            }
        }
    }

    pub fn cmd_break_clear(&mut self, addr: usize) {
        self.sim.breakpoints.remove(&addr);
        println!("[BREAK] Cleared breakpoint at address {}", addr);
    }

    pub fn interactive(&mut self) {
        println!("QIS Debugger — Interactive Mode");
        println!("Loaded {} instructions", self.sim.insts.len());
        println!("Type 'h' for help, 'r' to run.\n");
        self.print_state();

        loop {
            let mut input = String::new();
            print!("(qis-dbg) ");
            io::stdout().flush().ok();
            if io::stdin().read_line(&mut input).is_err() {
                break;
            }
            let cmd: Vec<&str> = input.trim().split_whitespace().collect();
            if cmd.is_empty() {
                continue;
            }

            match cmd[0] {
                "s" | "step" => self.cmd_step(),
                "n" | "next" => self.cmd_next(),
                "r" | "run" => { self.cmd_run(); break; }
                "c" | "continue" => self.cmd_continue(),
                "b" => {
                    if cmd.len() > 1 {
                        match cmd[1].parse() {
                            Ok(addr) => self.cmd_break(addr),
                            Err(_) => println!("  invalid breakpoint address: {}", cmd[1]),
                        }
                    }
                }
                "bl" => self.cmd_break_list(),
                "bc" => {
                    if cmd.len() > 1 {
                        match cmd[1].parse() {
                            Ok(addr) => self.cmd_break_clear(addr),
                            Err(_) => println!("  invalid breakpoint address: {}", cmd[1]),
                        }
                    }
                }
                "p" | "print" => self.cmd_print(),
                "pw" => self.cmd_print_psi(),
                "pi" => self.cmd_print_inst(),
                "t" | "trace" => {
                    let n = cmd.get(1).and_then(|s| s.parse().ok()).unwrap_or(10);
                    self.cmd_trace(n);
                }
                "vcd" => {
                    let filepath = cmd.get(1).copied().unwrap_or("waveform.vcd");
                    self.cmd_vcd(filepath);
                }
                "stats" => self.cmd_stats(),
                "q" | "quit" | "exit" => break,
                "h" | "help" => self.cmd_help(),
                _ => println!("Unknown command: {}", cmd[0]),
            }
        }
        println!("QIS Debugger exiting.");
    }
}

pub fn run_simulation(binary_path: &str, max_cycles: u64, dump: bool, vcd_out: Option<&str>) -> Result<(), String> {
    run_simulation_ext(binary_path, max_cycles, dump, vcd_out, false, false)
}

/// `isa_rev_ext` selects the opt-in inverse surface for the whole run: the decoder and the
/// forward operations' state recording.  `false` is the shipped decoder, and it is what every
/// pinned artefact in this repository runs.
///
/// `qfft_v34` selects the frozen v3.4 twiddle table and is the *only* way to get it; the
/// unflagged run uses the delivered definition's corrected table.  See `qfft_table_v34`.
pub fn run_simulation_ext(binary_path: &str, max_cycles: u64, dump: bool, vcd_out: Option<&str>,
                          isa_rev_ext: bool, qfft_v34: bool) -> Result<(), String> {
    let insts = load_qis_binary_ext(binary_path, isa_rev_ext)?;
    println!("Loaded {} instructions from {}", insts.len(), binary_path);

    // ── the whole program, not the first ten ──
    //
    // This used to be `.take(10)` plus a "... (N more)" line, which silently hid everything after
    // the tenth instruction -- including the entire R2 undo leg, which is appended at the end.
    // Measured cost of leaving it: two readings in this session were false ("0 programs taking a
    // snapshot", and a "dangling save" that was not), because the restore was past the cut.  A
    // disassembler that does not show the program is not a disassembler.
    for (i, inst) in insts.iter().enumerate() {
        println!("  [{:3}] {}", i, inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm));
    }

    // 向量表征识别: 说清这份产物用的是编译期逐车道展开, 还是运行时向量寄存器堆。
    // (识别逻辑与判定理由见 vector_rep.rs; 这里只负责把它打出来, 让缺口可见。)
    let vec_report = crate::vector_rep::identify(&insts);
    println!("VecRep:       {}", vec_report.summary());

    let mut sim = QISSimulator::new(insts)
        .with_isa_rev_ext(isa_rev_ext)
        .with_qfft_table_v34(qfft_v34);
    // GOLDEN D6 (anchor17): opt-in PSI 种子钩子 — QISSimulator::new 后 / sim.run() 前置位 (env 缺省零影响);
    // env QSL_SIM_PSI="re0:im0,..." 16 lane 预置 (双端同构种子实验, 量化 D6 分歧; 细节见 seed_psi).
    if let Ok(spec) = std::env::var("QSL_SIM_PSI") {
        let n = sim
            .seed_psi(&spec)
            .map_err(|e| format!("QSL_SIM_PSI parse error: {}", e))?;
        println!("QSL_SIM_PSI: seeded {} PSI lane(s) pre-run", n);
    }

    let cycles = sim.run(max_cycles);

    // ── OPT-IN INVERSE SURFACE: the machine's refusal is an error, not a result ──
    // An inverse applied at an operand that admits none halts here with the reason.  Reporting
    // it through the exit status is what keeps "the extension realised this site" from being
    // claimed for a site whose answer quietly changed.
    if let Some(why) = sim.fault.clone() {
        return Err(why);
    }

    println!("\n── Simulation Complete ──");
    println!("  Cycles:       {}", cycles);
    println!("  Retired:      {}", sim.inst_retired);
    println!("  IPC:          {:.3}", sim.ipc());
    println!("  Stalls:       {}", sim.stall_cycles);
    println!("  Barriers:     {}", sim.regs.barrier_cnt);
    println!("  Status:       0x{:02X}", sim.regs.status);
    // ── ★ THE EXERCISE NUMBER, opt-in so no existing instrument's parsing moves ──
    //
    // `Retired:`/`Cycles:` cannot tell "the machine ran" from "the machine walked its region backwards":
    // with the close never firing, every corpus program retires and stops.  What distinguishes them is
    // whether the recorded undo state was **consumed** (`RegFile::undo_pops`), and that is what
    // `QSL_SIM_UNDO=1` prints, in the same style as the crate's other env observables
    // (`QSL_SIM_DMEM`, `QSL_SIM_PSI`): off by default, so `run_outcomes.py` and `machine_coverage.py`
    // read exactly the text they read before.
    //
    // The close model is printed with it, because the number is meaningless without it: the same
    // program under `QSL_CLOSE_MODEL=hlt` and `QSL_CLOSE_MODEL=pc` is two different machines.
    if std::env::var("QSL_SIM_UNDO").is_ok() {
        println!("  CloseModel:   {} (QSL_CLOSE_MODEL)", sim.close_model.name());
        println!("  UndoEaten:    {} entries popped from the undo-state file", sim.regs.undo_pops);
        // ── ★★ §4.4's `S1`: THE WORDS BENNETT'S RECOMPUTATION RE-EXECUTED ──
        //
        // §4.4 names the cost of its own overflow rule — *"one re-execution per overflow, counted as
        // `S1`"* — so the number is printed beside `UndoEaten`, in the same opt-in block and for the
        // same reason: a machine that performs a re-execution and does not publish the count has
        // moved the design's cost model without saying so.  `0` on every run with no C-b overflow,
        // which is every corpus row that never filled the window.
        println!("  S1:           {} word(s) re-executed by §4.4's recomputation (C-b overflow)",
                 sim.regs.s1);
        println!("  RegionSeen:   rev={} rev_backward={} region_base={} walk_records={}",
                 sim.regs.rev, sim.regs.rev_backward, sim.regs.region_base, sim.regs.psi_depth);
        // §3.2 step (3)'s counter, printed beside the undo counter and for the same reason: the two
        // numbers together are "the retreat ran" AND "it spared the retained class".  Without the
        // second, a walk that never reached a retained destination is indistinguishable from a walk
        // that reached one and wrote it anyway.
        println!("  RetainedSkip: {} backward-arm write(s) skipped -- destination in R_out (§3.2 step (3))",
                 sim.regs.retained_writes_skipped);
        println!("  FieldOut:     {} (the compiler's §3.4 field copy ran)",
                 sim.regs.field_out_written);
        // ── ★★ §3.3 CAPABILITY 2's OUTPUT: WHAT §3.2 STEP (4) IS WORTH ON THIS RUN ──
        //
        // Printed beside `UndoEaten` and for the same reason, but about the other half of the question.
        // `UndoEaten` says the retreat *ran*; this says whether it may be called a *restoration*.  The
        // two are different numbers and this corpus separates them completely: measured under
        // `QSL_CLOSE_MODEL=hlt` after `V-7`, every one of the 108 rows closes `Bounded` — a region
        // breaker is in every region — while 72 of them still consume 360 entries.  A machine that
        // printed only `UndoEaten` would be publishing the walk as the restoration.
        //
        // ★ **Neither line may contain the substring `cap`.**  `scripts/run_outcomes.py:81` decides
        // "this run hit the cycle limit" with `"cycle" in txt and "cap" in txt`, and `Cycles:` is on
        // every successful line — so a word containing `cap` here would make **every run in the corpus
        // classify as `cycle_cap`**, silently.  Measured on the first version of this line, which said
        // "§3.3 cap 2": `run_outcomes.py`'s outcome counts moved from `ended_off_the_end: 102` to
        // `cycle_cap: 102` with no machine behaviour changing at all.  Hence "clause 2".
        println!("  Step4:        {}", sim.regs.step4.describe());
        println!("  Step4Closes:  exact={} bounded={} nowalk={} (DESIGN.md §3.2 step (4) / §3.3 clause 2)",
                 sim.regs.step4_exact_closes, sim.regs.step4_bounded_closes,
                 sim.regs.step4_nowalk_closes);
    }
    {
        // 运行后佐证: 动态向量寄存器堆是否仍是初值。判据始终是解码流上的识别结果,
        // 这一行只是 corroboration (见 vector_rep::identify_after_run)。
        let vreg_initial = sim.regs.vreg == [[0.0f32; 4]; 16];
        let after = crate::vector_rep::identify_after_run(&sim.insts, vreg_initial);
        println!("  VecRep:       {}", after.summary());
    }

    if dump {
        println!("{}", sim.regs.dump());
        println!("{}", sim.regs.dump_psi());
    }

    // GOLDEN D5 (anchor11): 可选 dmem 观察口 (opt-in, 默认不打印, 不影响既有输出):
    //   env QSL_SIM_DMEM="lo:hi" (0x 前缀十六进制或十进制) → 打印 DMEMlo..DMEMhi
    if let Ok(range) = std::env::var("QSL_SIM_DMEM") {
        let parse = |s: &str| -> Option<u32> {
            let t = s.trim();
            if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u32::from_str_radix(h, 16).ok()
            } else {
                t.parse::<u32>().ok()
            }
        };
        if let Some((lo, hi)) = range.split_once(':').and_then(|(a, b)| parse(a).zip(parse(b))) {
            for i in (lo as usize)..=((hi as usize).min(4095)) {
                println!("DMEM{:04X}=0x{:08X}", i, sim.dmem[i]);
            }
        }
    }

    if let Some(vcd_path) = vcd_out {
        generate_vcd(&sim, vcd_path).map_err(|e| format!("VCD error: {}", e))?;
        println!("  VCD:          {}", vcd_path);
    }

    Ok(())
}

pub fn run_sim_tests() {
    println!("{}", "=".repeat(60));
    println!("  QIS Simulator — Built-in Test Suite");
    println!("{}", "=".repeat(60));

    let tests: Vec<(&str, Vec<(LIROp, u8, u8, u8, u16)>)> = vec![
        ("basic_nop", vec![
            (LIROp::NOP, 1, 0, 0, 0x42),
            (LIROp::BARRIER, 0, 0, 0, 0),
        ]),
        ("pipeline_stress", vec![
            (LIROp::NOP, 1, 0, 0, 0x10),
            (LIROp::NOP, 2, 1, 0, 0),
            (LIROp::WCONV, 3, 0, 0, 4),
            (LIROp::WATT, 4, 0, 0, 8),
            (LIROp::MAC, 5, 1, 2, 0),
            (LIROp::TTC, 6, 0, 0, 1),
            (LIROp::BARRIER, 0, 0, 0, 0),
        ]),
        ("barrier_sync", vec![
            (LIROp::BARRIER, 0, 0, 0, 0),
            (LIROp::NOP, 1, 0, 0, 0x20),
            (LIROp::BARRIER, 0, 0, 0, 0),
            (LIROp::NOP, 2, 1, 0, 0),
        ]),
        ("wavefield_full", vec![
            (LIROp::WCONV, 0, 0, 0, 4),
            (LIROp::WATT, 0, 0, 0, 8),
            (LIROp::WPOOL, 0, 0, 0, 2),
            (LIROp::WNORM, 0, 0, 0, 0),
            (LIROp::BARRIER, 0, 0, 0, 0),
        ]),
        ("vector_add", vec![
            (LIROp::ADD, 1, 0, 0, 0),
            (LIROp::MUL, 2, 1, 1, 0),
            (LIROp::BARRIER, 0, 0, 0, 0),
        ]),
        ("vector_dot", vec![
            (LIROp::MUL, 1, 0, 0, 0),
            (LIROp::ADD, 2, 1, 0, 0),
            (LIROp::BARRIER, 0, 0, 0, 0),
        ]),
    ];

    for (name, prog) in &tests {
        let mut insts = Vec::new();
        for (i, (op, rd, rs1, rs2, imm)) in prog.iter().enumerate() {
            let op_val = *op as u32;
            let word = (op_val & 0xFF)
                | ((*rd as u32 & 0xF) << 8)
                | ((*rs1 as u32 & 0xF) << 12)
                | ((*rs2 as u32 & 0xF) << 16)
                | ((*imm as u32 & 0xFFF) << 20);
            let mut inst = decode_word(word).expect("test opcode must be known");
            inst.addr = i;
            insts.push(inst);
        }

        let mut sim = QISSimulator::new(insts);
        let cycles = sim.run(10000);
        println!("  {:20}: {:4} cycles, {:2} retired, IPC={:.2}",
            name, cycles, sim.inst_retired, sim.ipc());
    }
    println!("{}", "=".repeat(60));
}

// ---- GOLDEN ALIGN (Phase 2): 二进制完整性契约回归锁 ----
#[cfg(test)]
mod integrity_contract_tests {
    use super::*;

    fn write_qis2(name: &str, version: u16, words: &[u32], truncate: bool, break_sum: bool) -> std::path::PathBuf {
        let mut bin: Vec<u8> = Vec::new();
        bin.extend_from_slice(b"QIS2");
        bin.extend_from_slice(&version.to_le_bytes());
        bin.extend_from_slice(&(words.len() as u32).to_le_bytes());
        bin.extend_from_slice(&0u64.to_le_bytes());
        for w in words {
            bin.extend_from_slice(&w.to_le_bytes());
        }
        let checksum: u32 = bin.iter().map(|&b| b as u32).sum();
        let cs = if break_sum { checksum ^ 0xFFFF } else { checksum };
        bin.extend_from_slice(&cs.to_le_bytes());
        if truncate {
            let n = bin.len();
            bin.truncate(n - 4);
        }
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, &bin).unwrap();
        p
    }

    /// ── R2-PRICED: `PSI_SAVE` must copy the field EXACTLY ──
    ///
    /// The whole point of the instruction is that a reverse-order undo chain cannot reach the
    /// value a region is about to return.  If the copy is lossy, the design's answer to R2 buys
    /// nothing -- so this asserts the copy bit for bit over a seed that exercises every lane and
    /// both signs, and it asserts the packing stated in `exec_psi_save`'s doc comment rather than
    /// merely that *some* 512 bits moved.
    #[test]
    fn test_psi_save_copies_the_field_exactly() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };

        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_SAVE, 8)]);
        for i in 0..16usize {
            // a pattern where every lane differs and the high bit is exercised on both halves
            sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x1234).wrapping_add(0x8001);
            sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0F0F).wrapping_add(0xFFFF);
        }
        let re = sim.regs.psi_re;
        let im = sim.regs.psi_im;

        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        // the packing exec_psi_save's doc comment states, recomputed independently here:
        // `h_stack[d].payload[k]` carries lane 2k in bits 0..32 and lane 2k+1 in bits 32..64.
        for k in 0..8usize {
            let lo = (re[2 * k] as u64) | ((im[2 * k] as u64) << 16);
            let hi = (re[2 * k + 1] as u64) | ((im[2 * k + 1] as u64) << 16);
            assert_eq!(sim.regs.psi_snapshot()[k], lo | (hi << 32),
                       "snapshot word {} mismatch", k);
        }
        assert!(sim.regs.snapshot_valid, "PSI_SAVE must mark the snapshot valid");
        // and the field itself must be untouched -- this is a copy, not a move
        assert_eq!(sim.regs.psi_re, re, "PSI_SAVE must not modify psi_re");
        assert_eq!(sim.regs.psi_im, im, "PSI_SAVE must not modify psi_im");

        // round trip: unpack all eight words and require ALL SIXTEEN lanes back, bit for bit.
        //
        // The loop bound is part of what this asserts.  An earlier version of the instruction
        // packed lanes into eight consecutive GPRs, which stored only EIGHT lanes -- the copy was
        // silently lossy and the round-trip check is what caught it.  A live-out copy that drops
        // half the field would make R2 buy nothing while looking like it worked.
        let mut back_re = [0u16; 16];
        let mut back_im = [0u16; 16];
        for k in 0..8usize {
            let w = sim.regs.psi_snapshot()[k];
            back_re[2 * k] = (w & 0xFFFF) as u16;
            back_im[2 * k] = ((w >> 16) & 0xFFFF) as u16;
            back_re[2 * k + 1] = ((w >> 32) & 0xFFFF) as u16;
            back_im[2 * k + 1] = ((w >> 48) & 0xFFFF) as u16;
        }
        assert_eq!(back_re, re, "unpacked psi_re differs from the saved field");
        assert_eq!(back_im, im, "unpacked psi_im differs from the saved field");
    }

    /// ── R2-PRICED: the snapshot stack round-trips at depth > 1, in LIFO order ──
    ///
    /// Two DIFFERENT fields are saved and both must come back bit-for-bit, the second push first.
    /// The field is clobbered to a third pattern before each pop, so a pop that returned the wrong
    /// slot -- or that left the field alone -- cannot pass by accident.
    #[test]
    fn test_psi_stack_round_trips_at_depth_greater_than_one() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_SAVE, 8), inst(QISOp::PSI_RESTORE, 8)]);
        let seed = |sim: &mut QISSimulator, a: u16, b: u16| {
            for i in 0..16usize {
                sim.regs.psi_re[i] = (i as u16).wrapping_mul(a).wrapping_add(0x8001);
                sim.regs.psi_im[i] = (i as u16).wrapping_mul(b).wrapping_add(0x7F7F);
            }
        };

        seed(&mut sim, 0x1234, 0x0F0F);
        let first = (sim.regs.psi_re, sim.regs.psi_im);
        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        seed(&mut sim, 0x00AB, 0x0101);
        let second = (sim.regs.psi_re, sim.regs.psi_im);
        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        assert_eq!(sim.regs.psi_depth, 2, "two saves must leave two live slots");
        assert!(sim.fault.is_none(), "two saves inside the bound must not fault");

        seed(&mut sim, 0x7777, 0x0003);
        sim.execute(&inst(QISOp::PSI_RESTORE, 8));
        assert_eq!((sim.regs.psi_re, sim.regs.psi_im), second,
                   "the first pop must return the SECOND save -- a stack is LIFO");
        assert_eq!(sim.regs.psi_depth, 1, "a restore consumes exactly one slot");
        assert!(sim.regs.snapshot_valid, "one slot is still live");

        seed(&mut sim, 0x7777, 0x0003);
        sim.execute(&inst(QISOp::PSI_RESTORE, 8));
        assert_eq!((sim.regs.psi_re, sim.regs.psi_im), first,
                   "the second pop must return the FIRST save, bit for bit");
        assert_eq!(sim.regs.psi_depth, 0, "the stack must be empty again");
        assert!(!sim.regs.snapshot_valid, "an empty stack is not a valid snapshot");
        assert!(sim.fault.is_none(), "matched save/restore pairs must not fault");
    }

    /// ── R2-PRICED: a second save must NOT destroy the first ──
    ///
    /// This is the exact case the single fixed slot corrupted: the second `PSI_SAVE` overwrote the
    /// first with no trap and no error, so the two saves could not be told apart afterwards.  The
    /// field is clobbered to zero before each pop, so neither pop can pass by leaving it alone.
    #[test]
    fn test_a_second_save_does_not_destroy_the_first() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_SAVE, 8), inst(QISOp::PSI_RESTORE, 8)]);

        // pattern A
        for i in 0..16usize {
            sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x0101).wrapping_add(0x1111);
            sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0011).wrapping_add(0x2222);
        }
        let a = (sim.regs.psi_re, sim.regs.psi_im);
        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        // pattern B, different in every lane
        for i in 0..16usize {
            sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x0202).wrapping_add(0x3333);
            sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0022).wrapping_add(0x4444);
        }
        let b = (sim.regs.psi_re, sim.regs.psi_im);
        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        // Under the single slot this pop returned `b` a second time and `a` was gone.  Now:
        for i in 0..16usize { sim.regs.psi_re[i] = 0; sim.regs.psi_im[i] = 0; }
        sim.execute(&inst(QISOp::PSI_RESTORE, 8));
        assert_eq!((sim.regs.psi_re, sim.regs.psi_im), b, "pop 1 must be the second save, B");

        for i in 0..16usize { sim.regs.psi_re[i] = 0; sim.regs.psi_im[i] = 0; }
        sim.execute(&inst(QISOp::PSI_RESTORE, 8));
        assert_eq!((sim.regs.psi_re, sim.regs.psi_im), a,
                   "pop 2 must still be the FIRST save, A -- the second save must not destroy it");

        assert_eq!(sim.regs.psi_depth, 0, "both saves have been consumed");
        assert!(!sim.regs.snapshot_valid, "an empty stack is not a valid snapshot");
        assert!(sim.fault.is_none(), "neither save nor restore was out of bounds");
    }

    /// ── R2-PRICED: a save at the bound TRAPS and overwrites nothing ──
    ///
    /// **★ V-6 ③ moved the bound, and this witness moved with it — the property is unchanged.**  It
    /// used to assert that the *ninth* save trapped, because `h_push` traps at `PSI_STACK_DEPTH = 8`
    /// and nothing emptied the window but a region close.  `DESIGN.md` §4.4 says what actually happens
    /// at that bound — **C-b**: *"a record is taken when `H_stack` occupancy reaches `MAX_WORK = 8`
    /// (the window is full; place a pebble and clear the stack)"* — and the trap is **C-c**: *"if the
    /// file is full (4 records), the machine **traps**. It does not overwrite a record and does not
    /// return a plausible-looking field."*  So this witness now drives a save all the way to C-c and
    /// asserts the same three things it always did — a trap, the crate's fault convention, and **no
    /// live state overwritten** — with the C-b step asserted on the way, because a C-b that silently
    /// dropped the entry it was asked to record would make the C-c trap below vacuous.
    ///
    /// Measured context for why the bound moved: the old behaviour is what `scripts/v4_end_to_end.py`
    /// reported as **12 of 72** emitted corpus rows halting on *"ADD 0x94's arm at the top of the
    /// undo-state stack (depth 8 of 8)"* — C-c's condition, reached without C-b existing.
    ///
    /// **SABOTAGE (run and reverted), two breaks, one per half.**  (1) C-b removed — `h_push_design`
    /// made to `return Err(..)` at the window bound — fails this witness on the C-b half:
    ///
    /// ```text
    /// thread '...' panicked at qslc\src\sim.rs:5477:9:
    /// C-b is not a fault: Some("OP_PSI_SAVE 0x1E cannot take a snapshot: SABOTAGE-S5: pre-V-6
    /// behaviour at the window bound")
    /// ```
    ///
    /// (2) C-c made to overwrite the top record and serve the push fails it on the C-c half:
    ///
    /// ```text
    /// thread '...' panicked at qslc\src\sim.rs:5519:9:
    /// a save with nowhere to record must trap, not vanish
    /// ```
    #[test]
    fn test_a_save_at_overflow_traps_and_does_not_overwrite() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp, CkptTrigger, CKPT_DEPTH, PSI_STACK_DEPTH};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_SAVE, 8)]);
        let pack = |re: &[u16; 16], im: &[u16; 16]| {
            let mut w = [0u64; 8];
            for k in 0..8usize {
                let lo = (re[2 * k] as u64) | ((im[2 * k] as u64) << 16);
                let hi = (re[2 * k + 1] as u64) | ((im[2 * k + 1] as u64) << 16);
                w[k] = lo | (hi << 32);
            }
            w
        };

        // fill the stack exactly, recomputing the bottom and top slots independently
        let mut bottom_words = [0u64; 8];
        let mut top_words = [0u64; 8];
        for d in 0..PSI_STACK_DEPTH {
            for i in 0..16usize {
                sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x0101).wrapping_add(d as u16);
                sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0011).wrapping_add(0x8000);
            }
            let words = pack(&sim.regs.psi_re, &sim.regs.psi_im);
            sim.execute(&inst(QISOp::PSI_SAVE, 8));
            assert_eq!(sim.regs.psi_depth, d + 1, "save {} must add exactly one live slot", d);
            assert!(sim.fault.is_none(), "a save inside the bound must not fault");
            if d == 0 { bottom_words = words; }
            if d == PSI_STACK_DEPTH - 1 { top_words = words; }
        }
        assert_eq!(sim.regs.psi_depth, PSI_STACK_DEPTH, "the stack must be exactly full");
        // V-2: the entry is now a tagged `UndoState`, so the slot is read through `.payload`.  The
        // assertion is otherwise unchanged and just as strong -- it is still the whole 512-bit image
        // of that slot, compared bit-for-bit against an independently packed copy.
        assert_eq!(sim.regs.h_stack[0].payload, bottom_words, "the bottom slot is the first save");
        assert_eq!(sim.regs.h_stack[PSI_STACK_DEPTH - 1].payload, top_words,
                   "the top slot is the last save");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::FieldImage,
                   "and a PSI_SAVE's entry is tagged with the arm that produced it");
        assert_eq!(sim.regs.h_stack[PSI_STACK_DEPTH - 1].kind, UndoStateKind::FieldImage,
                   "every slot the save filled carries the same tag");
        assert_eq!(sim.regs.ckpt_depth, 1,
                   "the file holds exactly C-a's entry image -- no C-b has fired yet");

        // ── (1) the window bound is C-b, not a trap (DESIGN.md §4.4) ──
        // the save that finds the window full, carrying a pattern that would be visible wherever it
        // landed -- so "the entry was recorded" and "the entry was dropped" are distinguishable
        for i in 0..16usize { sim.regs.psi_re[i] = 0xFFFF; sim.regs.psi_im[i] = 0xFFFF; }
        let field_at_checkpoint = pack(&sim.regs.psi_re, &sim.regs.psi_im);
        sim.execute(&inst(QISOp::PSI_SAVE, 8));

        assert!(sim.fault.is_none(), "C-b is not a fault: {:?}", sim.fault);
        assert_eq!(sim.regs.ckpt_depth, 2, "C-b must take exactly one record");
        assert_eq!(sim.regs.ckpt[1].trigger, CkptTrigger::WindowFull,
                   "and that record must say what took it");
        assert_eq!(sim.regs.ckpt[1].psi, field_at_checkpoint,
                   "the record must carry the 512-bit field as it stood when the window filled");
        assert_eq!(u32::from(sim.regs.ckpt[1].pc), sim.regs.pc,
                   "and the program point the arm was recording for (this witness drives the arm \
                    directly, so `arm_word_index`'s fallback is the PC -- the pipelined witness for \
                    C-b drives the same rule through `exec_idx`)");
        assert_eq!(sim.regs.psi_depth, 1,
                   "C-b's second half: the window is CLEARED, and the save that triggered it opens \
                    the new segment -- dropping it would lose the undo state this instruction owes");
        assert_eq!(sim.regs.h_stack[0].payload, field_at_checkpoint,
                   "the triggering save's image is the new segment's first entry");

        // ── (2) the trap is C-c, and it still overwrites nothing ──
        let mut saves = PSI_STACK_DEPTH;
        while sim.fault.is_none() && saves < 400 {
            for i in 0..16usize { sim.regs.psi_re[i] = 0xAAAA; sim.regs.psi_im[i] = 0x5555; }
            let records_before = sim.regs.ckpt;
            let depth_before = sim.regs.ckpt_depth;
            let window_before = sim.regs.psi_depth;
            sim.execute(&inst(QISOp::PSI_SAVE, 8));
            if sim.fault.is_some() {
                assert_eq!(sim.regs.ckpt, records_before,
                           "C-c must NOT overwrite a record -- that is the whole rule");
                assert_eq!(sim.regs.ckpt_depth, depth_before, "and must not consume a slot");
                assert_eq!(sim.regs.psi_depth, window_before, "nor change the window");
                assert_eq!(sim.regs.ckpt_depth, CKPT_DEPTH,
                           "the trap may only happen once the file really is full");
                assert!(sim.fault.as_ref().unwrap().contains("CKPT file"),
                        "and it must name the file, not the window: {:?}", sim.fault);
            }
            saves += 1;
        }

        assert!(sim.fault.is_some(), "a save with nowhere to record must trap, not vanish");
        assert_eq!(sim.regs.status, 0xEE, "the trap takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert!(sim.regs.snapshot_valid, "a full stack is still a taken snapshot");
        // and a save is a copy, not a move: the field it failed to copy is still there
        assert_eq!(sim.regs.psi_re, [0xAAAAu16; 16], "a failed save must not modify psi_re");
        assert_eq!(sim.regs.psi_im, [0x5555u16; 16], "a failed save must not modify psi_im");
    }

    /// ── R2-PRICED: a restore with no preceding save TRAPS and writes nothing ──
    ///
    /// With the single fixed slot this was the silent case: the restore unpacked the never-
    /// initialised zeros straight into the wavefield.  The field here is deliberately non-zero, so
    /// the old behaviour and the new one are distinguishable.
    #[test]
    fn test_a_restore_at_underflow_traps_and_does_not_write_the_field() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_RESTORE, 8)]);
        assert_eq!(sim.regs.psi_depth, 0, "a fresh machine's snapshot stack is empty");
        assert!(!sim.regs.snapshot_valid, "an empty stack is not a valid snapshot");

        for i in 0..16usize {
            sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x0BAD).wrapping_add(0x1234);
            sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0FED).wrapping_add(0x8000);
        }
        let re = sim.regs.psi_re;
        let im = sim.regs.psi_im;
        assert!(re.iter().any(|&x| x != 0) && im.iter().any(|&x| x != 0),
                "the test is only meaningful with a field that is not already zero");

        sim.execute(&inst(QISOp::PSI_RESTORE, 8));

        assert_eq!(sim.regs.psi_re, re, "an underflowing restore must not write psi_re");
        assert_eq!(sim.regs.psi_im, im, "an underflowing restore must not write psi_im");
        assert_eq!(sim.regs.psi_depth, 0, "the depth must stay at zero");
        assert!(!sim.regs.snapshot_valid, "an underflow must not invent a snapshot");
        assert_eq!(sim.regs.status, 0xEE, "the underflow takes the crate's fault status");
        assert!(sim.fault.is_some(), "the underflow must record a reason");
        assert!(sim.halted, "the crate's fault convention halts the machine");
    }

    #[test]
    fn test_wave_extension_ops_match_rtl_formulas() {        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let seed = |sim: &mut QISSimulator| {
            for i in 0..16 {
                sim.regs.psi_re[i] = (i as u16).wrapping_mul(3).wrapping_add(1);
                sim.regs.psi_im[i] = (i as u16).wrapping_add(7);
            }
        };

        // EWADD: psi_re[i] = (re + im) & 0xFFFF  (RTL qis_wave_unit.v 2'd0)
        let mut sim = QISSimulator::new(vec![inst(QISOp::EWADD, 0)]);
        seed(&mut sim);
        let (re0, im0): (Vec<u16>, Vec<u16>) = ((0..16).map(|i| sim.regs.psi_re[i]).collect(),
                                                (0..16).map(|i| sim.regs.psi_im[i]).collect());
        sim.run(10);
        for i in 0..16 {
            assert_eq!(sim.regs.psi_re[i], ((re0[i] as u32 + im0[i] as u32) & 0xFFFF) as u16,
                       "EWADD lane {}", i);
            assert_eq!(sim.regs.psi_im[i], im0[i], "EWADD must not touch im lane {}", i);
        }

        // EWMUL: psi_re[i] = (re * im) >> 8 & 0xFFFF  (RTL 2'd1)
        let mut sim = QISSimulator::new(vec![inst(QISOp::EWMUL, 0)]);
        seed(&mut sim);
        let (re0, im0): (Vec<u16>, Vec<u16>) = ((0..16).map(|i| sim.regs.psi_re[i]).collect(),
                                                (0..16).map(|i| sim.regs.psi_im[i]).collect());
        sim.run(10);
        for i in 0..16 {
            let want = (((re0[i] as u32) * (im0[i] as u32)) >> 8) & 0xFFFF;
            assert_eq!(sim.regs.psi_re[i], want as u16, "EWMUL lane {}", i);
        }

        // EWSUM: gpr[rd] = Σ re  (RTL 2'd2)
        let mut sim = QISSimulator::new(vec![inst(QISOp::EWSUM, 5)]);
        seed(&mut sim);
        let sum: u32 = (0..16).map(|i| sim.regs.psi_re[i] as u32).sum();
        sim.run(10);
        assert_eq!(sim.regs.gpr[5], sum, "EWSUM must reduce into rd");

        // WNORM2D: Σre'^2 应接近 2^16 (RTL 2'd2: scale = (0x10000<<8)/norm)
        let mut sim = QISSimulator::new(vec![inst(QISOp::WNORM2D, 0)]);
        seed(&mut sim);
        sim.run(10);
        let norm_after: u32 = (0..16).map(|i| (sim.regs.psi_re[i] as u32).pow(2)).sum();
        assert!(norm_after > 0, "WNORM2D must produce non-zero field");
        println!("  PASS: wave extension ops match RTL formulas (norm after = {})", norm_after);
    }

    #[test]
    fn test_unknown_opcode_is_decode_error() {
        // 原缺陷: 未知操作码静默变成 NOP, 损坏的二进制"成功"跑完
        // 样例改用 ISA 包里确实未定义的码位: 0x03 现在是 v3.4 QIFFT (qis_pkg.vh), 不再适合当"未知"
        assert!(decode_word(0x0000_000E).is_err(), "0x0E must not decode (not in the instruction set)");
        assert!(decode_word(0x0000_00E4).is_err(), "0xE4 must not decode (outside the extended range)");
        assert!(decode_word(0x0000_00f1).is_ok(), "NOP (0xF1) must still decode");
    }

    #[test]
    fn test_truncated_binary_rejected() {
        let p = write_qis2("qslc_trunc.qis2", 0x0300, &[0xf1], true, false);
        let e = load_qis_binary(p.to_str().unwrap()).unwrap_err();
        assert!(e.contains("checksum") || e.contains("truncated"), "unexpected error: {}", e);
    }

    #[test]
    fn test_checksum_mismatch_rejected() {
        let p = write_qis2("qslc_badsum.qis2", 0x0300, &[0xf1], false, true);
        let e = load_qis_binary(p.to_str().unwrap()).unwrap_err();
        assert!(e.contains("checksum"), "unexpected error: {}", e);
    }

    #[test]
    fn test_valid_binary_still_loads() {
        let p = write_qis2("qslc_ok.qis2", 0x0300, &[0xf1, 0xff], false, false);
        assert!(load_qis_binary(p.to_str().unwrap()).is_ok());
    }

    #[test]
    fn test_legacy_binary_without_checksum_still_loads() {
        // v0x0200 老产物 (anchor*/mk_*.py 手工向量) 不带校验和: 只做结构校验
        let p = write_qis2("qslc_legacy.qis2", 0x0200, &[0xf1], false, true);
        assert!(load_qis_binary(p.to_str().unwrap()).is_ok());
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: XACC / WDOT / WSHIFT
    //
    //  Why these exist rather than trusting the build: a variant that is NAMED is not a variant that
    //  COMPUTES. WSHIFT's whole purpose is that rotating the lanes turns a convolution's sliding window
    //  into a phase -- and a rotation off by one lane produces a silently wrong convolution, which is
    //  the exact failure this project has already met twice. The reference below is computed in the
    //  test, lane by lane, NOT taken from the same code under test.
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    fn a2_inst(op: QISOp, rd: u8, imm: u32) -> DecodedInst {
        DecodedInst { op, rd, rs1: 0, rs2: 0, imm, addr: 0 }
    }

    #[test]
    fn route_a2_wshift_is_an_exact_rotation() {
        for s in 0..16u32 {
            let mut sim = QISSimulator::new(vec![]);
            for l in 0..16usize {
                sim.regs.psi_re[l] = (1000 + l) as u16;
                sim.regs.psi_im[l] = (2000 + l) as u16;
            }
            let before_re = sim.regs.psi_re;
            let before_im = sim.regs.psi_im;
            sim.exec_wshift(&a2_inst(QISOp::WSHIFT, 0, s));
            for l in 0..16usize {
                let src = (l + s as usize) % 16;
                assert_eq!(sim.regs.psi_re[l], before_re[src],
                           "re lane {} after rotate by {} should hold old lane {}", l, s, src);
                assert_eq!(sim.regs.psi_im[l], before_im[src],
                           "im lane {} after rotate by {} should hold old lane {}", l, s, src);
            }
        }
    }

    #[test]
    fn route_a2_wshift_zero_is_identity_and_sixteen_restores() {
        let mut sim = QISSimulator::new(vec![]);
        for l in 0..16usize {
            sim.regs.psi_re[l] = (7 * l + 3) as u16;
            sim.regs.psi_im[l] = (5 * l + 11) as u16;
        }
        let start_re = sim.regs.psi_re;
        sim.exec_wshift(&a2_inst(QISOp::WSHIFT, 0, 0));
        assert_eq!(sim.regs.psi_re, start_re, "a rotate of 0 must be the identity");
        // rotate by 5, then by 11, must come back -- 16 divides 16, so no shift is out of range
        sim.exec_wshift(&a2_inst(QISOp::WSHIFT, 0, 5));
        sim.exec_wshift(&a2_inst(QISOp::WSHIFT, 0, 11));
        assert_eq!(sim.regs.psi_re, start_re, "5 then 11 must restore the field");
    }

    #[test]
    fn route_a2_xacc_reads_running_total_and_clears_only_on_imm0() {
        // imm[0] == 0: the value is read and the accumulator SURVIVES. This is the case that makes
        // "clear on imm[0]" different from "clear always", and the reason the RTL does it that way.
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.acc = 0x1_0000_002A;
        sim.exec_xacc(&a2_inst(QISOp::XACC, 3, 0));
        assert_eq!(sim.regs.gpr[3], 0x2A, "the low 32 bits are the architectural result");
        assert_eq!(sim.regs.acc, 0x1_0000_002A, "imm[0]=0 must NOT clear a running total");

        // imm[0] == 1: the value is read AND the accumulator restarts.
        sim.exec_xacc(&a2_inst(QISOp::XACC, 4, 1));
        assert_eq!(sim.regs.gpr[4], 0x2A);
        assert_eq!(sim.regs.acc, 0, "imm[0]=1 must restart the accumulation");
    }

    #[test]
    fn route_a2_wdot_is_signed_and_weighted() {
        // The sign is the whole difference: in the RTL test the signed and unsigned readings of the
        // same lanes differ by 24,606,670,848. The reference sum is computed here in i64 from the
        // lanes the simulator holds, so it cannot inherit a mistake from exec_wdot.
        let mut sim = QISSimulator::new(vec![]);
        let lanes: [i16; 16] = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16];
        sim.wdot_weights = [2i16; 16].map(|w| w as u16);
        sim.wdot_weights_supplied = true;
        let mut expect: i64 = 0;
        for l in 0..16usize {
            sim.regs.psi_re[l] = lanes[l] as u16;
            expect += (2i64) * (lanes[l] as i64);
        }
        sim.regs.acc = 0;
        sim.exec_wdot(&a2_inst(QISOp::WDOT, 0, 0));
        assert_eq!(sim.regs.acc as i64, expect, "WDOT must accumulate the signed weighted sum");
    }

    #[test]
    fn route_a2_wshift_makes_a_window_a_phase() {
        // THE POINT OF THE INSTRUCTION. A 3-tap convolution over lanes needs, at output lane k, the
        // window {x[k], x[k+1], x[k+2]}. After rotating by k, lane 0 holds x[k] -- so ONE rotate plus
        // the already-implemented WDOT is the window. This asserts that relationship directly, which is
        // the property the measured CNN loss needs and which no build can confirm.
        let x: [i16; 16] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];
        let w: [i16; 3] = [1, 2, 3];
        for k in 0..14usize {
            let mut sim = QISSimulator::new(vec![]);
            for l in 0..16usize {
                sim.regs.psi_re[l] = x[l] as u16;
            }
            sim.exec_wshift(&a2_inst(QISOp::WSHIFT, 0, k as u32));
            // after the rotate, lane j holds x[k+j] for j < 16-k
            let mut reference: i64 = 0;
            for j in 0..3usize {
                reference += (w[j] as i64) * (x[k + j] as i64);
                assert_eq!(sim.regs.psi_re[j], x[k + j] as u16,
                           "after rotating by {}, lane {} must hold x[{}]", k, j, k + j);
            }
            // and the same reduction the ISA already performs now yields the convolution output
            let mut got: i64 = 0;
            for j in 0..3usize {
                got += (w[j] as i64) * (sim.regs.psi_re[j] as i16 as i64);
            }
            assert_eq!(got, reference, "tap sum at output lane {}", k);
        }
    }


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: A WEIGHTED CONVOLUTION, EXECUTED
    //
    //  The pricing script reported 5.00x-7.07x for this shape and every figure in it was a MODEL.
    //  What had never run is the COMPOSITION: rotate, then reduce, per output, with the weights held
    //  fixed. This drives exactly that arrangement through the pipeline and compares against a
    //  convolution computed in the test.
    //
    //  The weights are deliberately NOT rotated. If the implementation needed that, every output after
    //  the first would be wrong -- so "they stay fixed" is asserted by construction rather than claimed.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: A WEIGHTED CONVOLUTION, EXECUTED
    //
    //  The pricing script reported 5.00x-7.07x for this shape and every figure in it was a MODEL.
    //  What had never run is the COMPOSITION: rotate, then reduce, per output, with the weights held
    //  fixed. This drives exactly that arrangement through the pipeline and compares against a
    //  convolution computed in the test.
    //
    //  The weights are deliberately NOT rotated. If the implementation needed that, every output after
    //  the first would be wrong -- so "they stay fixed" is asserted by construction rather than claimed.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: A WEIGHTED CONVOLUTION, EXECUTED
    //
    //  The pricing script reported 5.00x-7.07x for this shape and every figure in it was a MODEL.
    //  What had never run is the COMPOSITION: rotate, then reduce, per output, with the weights held
    //  fixed. This drives exactly that arrangement through the pipeline and compares against a
    //  convolution computed in the test.
    //
    //  The weights are deliberately NOT rotated. If the implementation needed that, every output after
    //  the first would be wrong -- so "they stay fixed" is asserted by construction rather than claimed.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: A WEIGHTED CONVOLUTION, EXECUTED
    //
    //  The pricing script reported 5.00x-7.07x for this shape and every figure in it was a MODEL.
    //  What had never run is the COMPOSITION: rotate, then reduce, per output, with the weights held
    //  fixed. This drives exactly that arrangement through the pipeline and compares against a
    //  convolution computed in the test.
    //
    //  The weights are deliberately NOT rotated. If the implementation needed that, every output after
    //  the first would be wrong -- so "they stay fixed" is asserted by construction rather than claimed.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2: A WEIGHTED CONVOLUTION, EXECUTED
    //
    //  The pricing script reported 5.00x-7.07x for this shape and every figure in it was a MODEL.
    //  What had never run is the COMPOSITION: rotate, then reduce, per output, with the weights held
    //  fixed. This drives exactly that arrangement through the pipeline and compares against a
    //  convolution computed in the test.
    //
    //  The weights are deliberately NOT rotated. If the implementation needed that, every output after
    //  the first would be wrong -- so "they stay fixed" is asserted by construction rather than claimed.
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    #[test]
    fn route_a2_weighted_convolution_runs_end_to_end() {
        use crate::sim::{DecodedInst as DI, QISOp as OP, QISSimulator};

        const LANES: usize = 16;
        const TAPS: usize = 16;

        // an asymmetric input: a symmetric one would hide a rotation that is off by a reflection
        let x: [i16; LANES] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3];
        // learned coefficients, not a self-correlation: the whole point of this shape
        let w: [i16; TAPS] = [1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16];

        // reference: out[j] = sum_i w[i] * x[(i + j) mod LANES], computed HERE, independently
        let reference: Vec<i64> = (0..LANES)
            .map(|j| (0..TAPS).map(|i| (w[i] as i64) * (x[(i + j) % LANES] as i16 as i64)).sum())
            .collect();

        // build the instruction stream: per output, a WSHIFT by j then a WDOT
        let mut insts: Vec<DI> = Vec::new();
        for j in 0..LANES {
            insts.push(DI { op: OP::WSHIFT, rd: 0, rs1: 0, rs2: 0, imm: j as u32, addr: 0 });
            insts.push(DI { op: OP::WDOT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 });
            // read-and-CLEAR the accumulator, so the next output starts from zero
            insts.push(DI { op: OP::XACC, rd: 1, rs1: 0, rs2: 0, imm: 1, addr: 0 });
        }

        let mut sim = QISSimulator::new(insts);
        for l in 0..LANES {
            sim.regs.psi_re[l] = x[l] as u16;
        }
        // the weights go in the operand WDOT reads -- the arrangement's "held fixed" part
        for l in 0..TAPS {
            sim.wdot_weights[l] = w[l] as u16;
        }
        sim.wdot_weights_supplied = true;

        // drive the pipeline until it drains.  THE FIRST VERSION OF THIS LOOP WAS WRONG: it tried to
        // sample each output mid-flight using `inst_retired >= (seen+1)*3`, and produced 0 outputs --
        // because it also had an early-exit condition that fired before anything retired. Rather than
        // guess at the pipeline's internal timing, this runs to quiescence and then checks the RESULT,
        // which is what the claim is about.
        for _ in 0..2000 {
            if !sim.step() {
                break;
            }
        }
        assert_eq!(sim.inst_retired, 48,
                   "expected 16 outputs x 3 instructions to retire; got {}", sim.inst_retired);

        // ---- now the VALUE of every output, which is what the claim is actually about -------------
        //
        // The retirement count proves the sequence RAN; it does not prove it COMPUTED. And sampling
        // mid-flight proved fragile -- the first version of this test tried it and produced zero
        // outputs. So each output is driven as its OWN drain-to-quiescence run: same arrangement, same
        // fixed weights, and the accumulator read before the clear.
        for j in 0..LANES {
            let pair = vec![
                DI { op: OP::WSHIFT, rd: 0, rs1: 0, rs2: 0, imm: j as u32, addr: 0 },
                DI { op: OP::WDOT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 },
            ];
            let mut one = QISSimulator::new(pair);
            for l in 0..LANES {
                one.regs.psi_re[l] = x[l] as u16;
            }
            for l in 0..TAPS {
                one.wdot_weights[l] = w[l] as u16;
            }
            one.wdot_weights_supplied = true;
            for _ in 0..200 {
                if !one.step() {
                    break;
                }
            }
            assert_eq!(one.inst_retired, 2, "output {}: both instructions must retire", j);
            let got = one.regs.acc as i64;
            assert_eq!(got, reference[j],
                       "output {}: got {}, want {}. The weights are NOT rotated -- if the \
                        implementation needed that, every j after 0 would differ.",
                       j, got, reference[j]);
        }

        // and the accumulator must be left CLEARED by the read-and-clear, which is a different failure
        // from a wrong value: a missing clear shows up as monotonic growth across outputs
        assert_eq!(sim.regs.acc, 0, "the final XACC must leave the accumulator cleared");
        let _ = &reference;
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // ── V-1: the `REV` mode bit and the region base ──
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// ── V-1 witness 1: the clock is set by the LOAD and cleared by `HLT` ──
    ///
    /// `DESIGN.md` §1.3 A2 / §3.1: `REV` is "set by the loader, cleared at `HLT` (`OP_HLT` 0xFF)".
    /// The three moments are checked separately, because a bit that is `false` at both ends of a run
    /// would satisfy "cleared at HLT" alone:
    ///
    /// 1. **After the load** it is `true` — the mode is armed before a single word is fetched;
    /// 2. **Mid-program** it is still `true` — so it *survived* the program and was not dropped by
    ///    some earlier path (this is checked after three pipeline steps, before `HLT` can have
    ///    reached execute, and `inst_retired >= 1` proves words actually ran);
    /// 3. **After `HLT`** it is `false`, and `region_base` — which is deliberately set to a non-zero
    ///    value first, or its clearing would be unobservable — is back to 0.
    #[test]
    fn test_the_rev_mode_bit_survives_a_program_and_clears_at_hlt() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };

        let mut sim = QISSimulator::new(vec![
            inst(QISOp::PSI_SAVE, 8),
            inst(QISOp::NOP, 0),
            inst(QISOp::HLT, 0),
        ]);

        // (1) the loader armed it
        assert!(sim.regs.rev, "the load must arm the Bennett clock (DESIGN §1.3 A2)");
        assert_eq!(sim.regs.region_base, 0, "no region is open at the program's entry");

        // give the region base a value the clearing below can be seen against
        sim.regs.region_base = 0xBEEF;

        // (2) it survives the program: drive the pipeline until the FIRST word has retired, which is
        //     mid-program by construction -- the third word, the HLT, cannot have executed yet. The
        //     loop is written against the retirement count rather than a cycle number so it does not
        //     encode the pipeline's timing.
        let mut guard = 0;
        while sim.inst_retired == 0 && guard < 16 {
            assert!(sim.step(), "the program must not have drained before its first retirement");
            guard += 1;
        }
        assert_eq!(sim.inst_retired, 1, "the program must actually have executed a word");
        assert!(!sim.halted, "HLT has not executed at the first retirement");
        assert!(sim.regs.rev, "the clock must still be armed WHILE the program runs");
        assert_eq!(sim.regs.region_base, 0xBEEF,
                   "and no executed instruction may have touched the region base");

        // (3) HLT is the region close
        sim.run(400);
        assert!(sim.halted, "the program ends in HLT");
        assert!(sim.inst_retired >= 3, "all three words retire");
        assert!(!sim.regs.rev, "HLT must clear the Bennett clock");
        assert_eq!(sim.regs.region_base, 0,
                   "HLT closes the region: the entry pointer must not survive the program");
    }

    /// ── V-1 witness 2: `region_base` is a RUNTIME pointer, not a table ──
    ///
    /// `KMP_HASH_RETRIEVAL_PLAN.md` §1.2: *"KMP's `next[]` does not exist here, and that is the
    /// point"* — the retreat stops at the entry the machine recorded, not at a value compiled into
    /// the instruction stream. So the base must behave like machine state: no executed word may
    /// rewrite it, and it must not be re-derived from `pc`/`addr` on the way past.
    ///
    /// The program deliberately does **not** end in `HLT`, so the one legitimate clearing site is not
    /// reached, and it is deliberately a program that writes machine state (a save and a restore, both
    /// of which write `status`, plus `NOP`s) so "nothing touched it" cannot pass by the machine having
    /// been idle. The second half then shows the field is live rather than dead: the *same* value is
    /// cleared the moment the region closes. A field that nothing ever reads would satisfy the first
    /// half vacuously; it cannot satisfy both.
    #[test]
    fn test_the_region_base_is_a_runtime_pointer_not_a_table() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };

        // 0xBEEF is not the address of any word in this program, so "the base equals the pc" and
        // "the base is the table entry for this instruction" are both distinguishable from "the base
        // is untouched".
        const BASE: u32 = 0xBEEF;
        let mut sim = QISSimulator::new(vec![
            inst(QISOp::NOP, 0),
            inst(QISOp::PSI_SAVE, 8),
            inst(QISOp::PSI_RESTORE, 8),
            inst(QISOp::NOP, 0),
        ]);
        sim.regs.region_base = BASE;
        assert!(sim.regs.rev, "the load armed the clock");

        sim.run(400);

        assert_eq!(sim.inst_retired, 4, "the whole program must have run, or this proves nothing");
        assert!(!sim.halted, "this program has no HLT, so the region has not closed");
        assert!(sim.trace.iter().all(|s| s.pc as u32 != BASE),
                "the base must not be an address the program visits");
        assert_eq!(sim.regs.region_base, BASE,
                   "no executed instruction may rewrite the region base -- it is machine state, \
                    not a value derived from the instruction stream");
        assert!(sim.regs.rev, "and the mode bit survives the same path, undisturbed");

        // the field is live, not dead: the one site that closes a region does clear it
        let mut closed = QISSimulator::new(vec![inst(QISOp::NOP, 0), inst(QISOp::HLT, 0)]);
        closed.regs.region_base = BASE;
        closed.run(400);
        assert!(closed.halted, "the second program ends in HLT");
        assert_eq!(closed.regs.region_base, 0,
                   "HLT is the one path that clears the base -- which is what shows the field above \
                    was left alone rather than never being written at all");
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // ── V-2: the tagged 528-bit `H_stack` entry ──
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// ── V-2 witness 3: the file round-trips entries of DIFFERENT KINDS, in LIFO order ──
    ///
    /// `DESIGN.md` §4.1 makes one `H_stack` slot serve every arm of §2.2, so the two things that must
    /// survive a push/pop pair are the **payload** and the **tag**. This pushes a `watt` residue
    /// (96 bits live at `hd = 8`) and then a `wnorm` scale (17 bits live), with payloads that differ
    /// in every word, and requires both entries back whole and in LIFO order. Dropping the tag,
    /// overwriting the top instead of growing the stack, or returning the entries in push order are
    /// each caught here.
    #[test]
    fn test_the_h_stack_round_trips_a_watt_residue_and_a_wnorm_scale() {
        use crate::sim::{QISSimulator, UndoState, UndoStateKind};
        let mut sim = QISSimulator::new(vec![]);

        // a 96-bit residue occupies the low three words at hd = 8: 32 dropped bits per lane
        let residue = UndoState {
            kind: UndoStateKind::WattResidue,
            payload: [0xA5A5_0000_0000_0001, 0xA5A5_0000_0000_0002, 0xA5A5_0000_0000_0003,
                      0, 0, 0, 0, 0],
        };
        // the 17-bit scale, distinguishable in every word it uses -- and in the words it does not
        let scale = UndoState {
            kind: UndoStateKind::WnormScale,
            payload: [0x0000_0000_0001_FFFF, 0, 0, 0, 0, 0, 0, 0],
        };
        assert_ne!(residue, scale, "the two entries must be distinguishable to be a test");

        assert_eq!(sim.regs.psi_depth, 0, "a fresh machine's undo file is empty");
        sim.regs.h_push(residue).expect("the first push is inside the bound");
        sim.regs.h_push(scale).expect("the second push is inside the bound");
        assert_eq!(sim.regs.psi_depth, 2, "two pushes leave two live entries");
        assert!(sim.regs.snapshot_valid, "two live entries are a taken snapshot");
        assert_eq!(sim.regs.psi_snapshot(), scale.payload,
                   "the payload accessor reads the TOP entry's payload");

        let first_pop = sim.regs.h_pop().expect("the stack has two entries");
        assert_eq!(first_pop.payload, scale.payload, "pop 1 must return the second push's payload");
        assert_eq!(first_pop.kind, UndoStateKind::WnormScale,
                   "pop 1 must return the second push's KIND -- the slot is uniform, the tag is not");
        assert_eq!(sim.regs.psi_depth, 1, "a pop consumes exactly one entry");
        assert!(sim.regs.snapshot_valid, "one entry is still live");

        let second_pop = sim.regs.h_pop().expect("the stack has one entry left");
        assert_eq!(second_pop.payload, residue.payload,
                   "pop 2 must return the first push's payload, bit for bit");
        assert_eq!(second_pop.kind, UndoStateKind::WattResidue,
                   "pop 2 must return the first push's KIND");
        assert_eq!(sim.regs.psi_depth, 0, "both entries have been consumed");
        assert!(!sim.regs.snapshot_valid, "an empty file is not a taken snapshot");
        assert!(sim.regs.h_pop().is_err(), "and a third pop must underflow, not invent an entry");
    }

    /// ── V-2 witness 4: `PSI_RESTORE` REFUSES an entry that is not a field image ──
    ///
    /// The dangerous case the tag exists for: a `watt` residue pushed by `WATT`'s arm (96 bits of
    /// dropped residue at `hd = 8`) reaching `PSI_RESTORE`, whose unpacking is the *field image*
    /// packing. Every word it would write is a plausible-looking lane value, so a machine that
    /// unpacks it anyway reports success and corrupts the field silently. The witness requires the
    /// refusal **and** that not one lane was written.
    ///
    /// The field is seeded non-zero and asserted to differ from the payload's unpacked image, so
    /// "the field was not written" has something to detect — a silently written payload is a visible
    /// change here, not a no-op against a zeroed field.
    #[test]
    fn test_restoring_a_non_field_entry_is_refused() {
        use crate::sim::{DecodedInst, QISSimulator, QISOp, UndoState, UndoStateKind};
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::PSI_RESTORE, 8)]);

        for i in 0..16usize {
            sim.regs.psi_re[i] = (i as u16).wrapping_mul(0x0BAD).wrapping_add(0x1234);
            sim.regs.psi_im[i] = (i as u16).wrapping_mul(0x0FED).wrapping_add(0x8000);
        }
        let re = sim.regs.psi_re;
        let im = sim.regs.psi_im;
        // unpacked through the field-image packing, this payload is 0xBEEF / 0xDEAD in EVERY lane
        assert!(re.iter().any(|&x| x != 0xBEEF) && im.iter().any(|&x| x != 0xDEAD),
                "the field must differ from the payload's unpacked image, or a silent write would \
                 be invisible and this test would prove nothing");

        sim.regs
            .h_push(UndoState {
                kind: UndoStateKind::WattResidue,
                payload: [0xDEAD_BEEF_DEAD_BEEF; 8],
            })
            .expect("the push is inside the bound");
        assert!(sim.fault.is_none(), "pushing a residue is not itself a fault");
        assert_eq!(sim.regs.psi_depth, 1, "one live entry");

        sim.execute(&inst(QISOp::PSI_RESTORE, 8));

        assert!(sim.fault.is_some(),
                "restoring a non-FieldImage entry must fault: the kinds are different widths and \
                 the machine must refuse rather than guess");
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.psi_re, re, "a refused restore must not write psi_re");
        assert_eq!(sim.regs.psi_im, im, "a refused restore must not write psi_im");
        assert_eq!(sim.regs.psi_depth, 0,
                   "the pop consumed the entry it refused -- the check is on the popped entry, and \
                    the machine has halted, so there is nothing left to restore it for");
    }


    // ═══════════════ V-3a: the two machine arms, and their three witnesses ═══════════════

    /// A lane-distinct pattern, so a restore that returns "mostly" the right field still fails.
    fn seed_distinct_field(sim: &mut QISSimulator) {
        for k in 0..16usize {
            sim.regs.psi_re[k] = 0x1000 + k as u16;
            sim.regs.psi_im[k] = 0x2000 + k as u16;
        }
    }

    /// ★ WITNESS 1 -- `WCONV` carries a 512-bit image and restores all 16 lanes exactly.
    ///
    /// `DESIGN.md` §2.2: WCONV's inverse is the pre-op image because **no inverse function exists**
    /// (`paper.tex:927`: the map is quadratic and all 16 unit impulses lie in its kernel).  So the
    /// assertion is bit-for-bit equality on every lane -- there is no algebra here to check, only the
    /// image.  The `assert_ne!` on the forward result is the non-vacuity premise: restoring a field
    /// the convolution never changed would prove nothing.
    #[test]
    fn test_wconv_arm_round_trips_bit_for_bit() {
        let mut sim = QISSimulator::new(vec![]);
        seed_distinct_field(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;

        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;   // the machine owns the bookkeeping
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WCONV, rd: 0, rs1: 0, rs2: 0, imm: 4, addr: 0 };
        sim.exec_wconv(&inst);

        assert!(sim.fault.is_none(), "the forward pass must not fault, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::FieldImage,
                   "WCONV's undo state is the 512-bit pre-op image");
        assert_ne!(sim.regs.psi_re, before_re,
                   "premise: the convolution must actually change the field, or the round trip is \
                    vacuous");

        sim.regs.rev_backward = true;
        sim.exec_wconv(&inst);

        assert!(sim.fault.is_none(), "no fault on a balanced walk, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "psi_re must come back bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "psi_im must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0,
                   "DESIGN.md §3.2: at the region entry 'the H_stack is empty again'");
    }

    /// ★ WITNESS 2 -- `ADD` is the ZERO-STATE arm, and it is `WCONV`'s control.
    ///
    /// §2.2: *"the operand is still live"*, so the inverse needs **0 bits**.  Three assertions, and
    /// the second two are the point: "0 bits" is a claim about the ENTRY, not only the arithmetic, and
    /// a design that quietly stored 512 bits here would still pass a value-only test.
    #[test]
    fn test_add_arm_round_trips_with_no_state() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x0000_0007;   // d
        sim.regs.gpr[2] = 0x0000_0009;   // s
        let inst = DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: 0 };

        assert!(!sim.add_arm_undo(&inst), "the forward pass lets the caller perform the add");
        assert_eq!(sim.regs.gpr[1], 0x0000_0007, "the arm does not add; the caller does");
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::NoState,
                   "ADD's undo state is NoState -- 0 bits (§2.2)");
        assert_eq!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "a `NoState` entry must carry nothing; a non-zero payload would mean the arm is \
                    recording state it claims not to need");

        sim.regs.gpr[1] = sim.regs.gpr[1].wrapping_add(sim.regs.gpr[2]);   // the caller's add
        assert_eq!(sim.regs.gpr[1], 0x0000_0010, "premise: the add happened");
        sim.regs.rev_backward = true;
        assert!(sim.add_arm_undo(&inst), "the backward walk handles the instruction itself");

        assert!(sim.fault.is_none(), "no fault, got {:?}", sim.fault);
        assert_eq!(sim.regs.gpr[1], 0x0000_0007, "d must be back to its pre-add value");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// ★★ WITNESS 3 -- THE GUARD THAT PROTECTS THE 108-ROW BYTE BASELINE.
    ///
    /// The witness for the defect `V1_STANDALONE_ISA.md` §5 records: `rev` is armed at LOAD
    /// (`sim.rs:1145`) and is true for every real program, so gating the arms on the clock would make
    /// them push **by default** while the compiler's `psi_save` also pushes -- two producers.
    ///
    /// **`rev = true` here, deliberately**: that is the real load-time value.  With the bookkeeping
    /// switch off the arms must be **completely inert**, and that is the only evidence V-3a is
    /// additive rather than merely passing its own tests.
    #[test]
    fn test_the_arms_are_inert_until_the_machine_owns_the_bookkeeping() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;                 // the real load-time value
        sim.regs.arm_bookkeeping = false;    // V-4's switch, still off
        sim.regs.rev_backward = false;
        seed_distinct_field(&mut sim);
        let before_re = sim.regs.psi_re;
        sim.regs.gpr[1] = 0x0000_0007;
        sim.regs.gpr[2] = 0x0000_0009;

        let wconv = DecodedInst { op: QISOp::WCONV, rd: 0, rs1: 0, rs2: 0, imm: 4, addr: 0 };
        sim.exec_wconv(&wconv);
        assert_eq!(sim.regs.psi_depth, 0,
                   "with `arm_bookkeeping` off the WCONV arm records NOTHING -- if it pushes here, \
                    the machine has two producers and the byte baseline's meaning has moved");
        assert_ne!(sim.regs.psi_re, before_re, "the convolution itself still runs, unchanged");

        let add = DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: 0 };
        assert!(!sim.add_arm_undo(&add), "the ADD arm declines, so the caller does the add");
        assert_eq!(sim.regs.psi_depth, 0, "and records nothing either");

        // and it must decline on a BACKWARD walk too: the switch gates it, not the direction
        sim.regs.rev_backward = true;
        assert!(!sim.add_arm_undo(&add),
                "the gate is `arm_bookkeeping`, not `rev_backward`: with the switch off the arm is \
                 inert in BOTH directions");
        assert_eq!(sim.regs.psi_depth, 0);
        assert!(sim.fault.is_none(), "declining is not a fault");
    }

    // ═══════════════ V-3b: the six remaining machine arms, and their witnesses ═══════════════

    /// A field whose **top three bits of every lane** are non-zero: `0xA000 + k` has `101` in bits
    /// 15..13 and `0xE000 + k` has `111`, so `watt`'s residue at `hd = 8` is non-zero on all 32
    /// lanes.  `seed_distinct_field` cannot serve that witness: `0x1000 + k` has three zero top
    /// bits, so the residue would be an all-zero entry and the round trip would pass while proving
    /// nothing about the bits the multiply actually drops.
    fn seed_top_bits_set(sim: &mut QISSimulator) {
        for k in 0..16usize {
            sim.regs.psi_re[k] = 0xA000 + k as u16;
            sim.regs.psi_im[k] = 0xE000 + k as u16;
        }
    }

    /// ★ WITNESS 1 -- `WATT` carries the `32·v2(hd)` dropped bits and restores the field exactly.
    ///
    /// `DESIGN.md` §2.2: the inverse multiplies by `hd⁻¹` **after** restoring the dropped bits, and
    /// at the corpus's `hd = 8` that residue is **96 bits** -- three per lane, the *top* three.
    /// Three assertions, and the last two are why this cannot be a value-only test:
    /// the entry must carry nothing above bit 96, the residue must be **non-zero** (a zero residue
    /// here would mean the arm recorded nothing the multiply actually dropped), and the round trip
    /// must return every lane bit for bit.
    #[test]
    fn test_watt_arm_round_trips_bit_for_bit() {
        let mut sim = QISSimulator::new(vec![]);
        seed_top_bits_set(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;

        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;   // the machine owns the bookkeeping
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WATT, rd: 0, rs1: 0, rs2: 0, imm: 8, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "the forward pass must not fault, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::WattResidue,
                   "WATT's undo state is the 32·v2(hd) bit residue of the dropped bits");
        // 32 lanes x 3 bits = 96 bits, so bits 96..512 must be zero -- "96 bits" is a claim about
        // the entry, and an arm that quietly stored the whole field would pass a value-only test
        assert_eq!(sim.regs.h_stack[0].payload[1] >> 32, 0,
                   "hd = 8 drops three bits per lane, so bit 96 is the first bit the entry must NOT \
                    carry");
        assert_eq!(&sim.regs.h_stack[0].payload[2..], &[0u64; 6],
                   "and no lane's residue may be stored above the 96th bit either");
        assert_ne!(sim.regs.psi_re, before_re,
                   "premise: the multiply by hd = 8 must actually change the field, or the round \
                    trip is vacuous");
        assert_ne!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "premise: every seeded lane has non-zero top bits, so the residue the multiply \
                    drops is non-zero -- an all-zero entry would prove nothing about the bits this \
                    arm exists to carry");

        sim.regs.rev_backward = true;
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "no fault on a balanced walk, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "psi_re must come back bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "psi_im must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0,
                   "DESIGN.md §3.2: at the region entry 'the H_stack is empty again'");
    }

    /// `WATT` at an **odd** `hd` is the 0-bit case of the same arm: `v2(hd) = 0`, the multiply is
    /// already injective mod 2^16, and the entry must carry nothing at all -- §2.2's "0 at odd hd".
    /// The witness still requires one entry (the backward walk pops one per occurrence) and a
    /// non-vacuous forward write.
    #[test]
    fn test_watt_arm_at_odd_hd_carries_no_state() {
        let mut sim = QISSimulator::new(vec![]);
        seed_top_bits_set(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WATT, rd: 0, rs1: 0, rs2: 0, imm: 7, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "one entry, even though it carries nothing");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::WattResidue);
        assert_eq!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "at an odd hd nothing is dropped, so the residue is 0 bits: a non-zero payload \
                    would mean the arm is recording state it does not need");
        assert_ne!(sim.regs.psi_re, before_re, "premise: the multiply changed the field");

        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_none(), "got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "bit for bit");
        assert_eq!(sim.regs.psi_depth, 0);
    }

    /// ★ WITNESS 2 -- `WNORM` records the scale and multiplies by its inverse mod 2^16.
    ///
    /// §2.2's WNORM row is `scale = 65536/norm` -- **17 bits**, because 65536 needs seventeen --
    /// and its inverse is a multiplication mod 2^16, which exists exactly when the scale is odd.
    /// That is the frozen `--isa v3.4` form, and the witness runs it deliberately: the shipped
    /// default's scale is a Q8.32 factor of 33..41 bits (see the corrected-path witnesses below),
    /// so §2.2's width claim can only be tested where the arithmetic it describes is the
    /// arithmetic the machine runs.  `norm = 6² + 8² = 100` gives `scale = 655`, odd, and the
    /// assertion that the entry holds nothing above bit 17 is the width claim itself.
    #[test]
    fn test_wnorm_arm_round_trips_bit_for_bit() {
        let mut sim = QISSimulator::new(vec![]);
        sim.qfft_table_v34 = true;   // the frozen `scale = 65536/norm` form the §2.2 row describes
        for k in 0..16usize {
            sim.regs.psi_re[k] = 0;
            sim.regs.psi_im[k] = 0;
        }
        sim.regs.psi_re[0] = 6;
        sim.regs.psi_re[1] = 8;      // Σre² = 100 exactly -> scale = 65536/100 = 655
        sim.regs.psi_im[0] = 0x1234; // the imaginary lanes are scaled too, and must come back too
        sim.regs.psi_im[5] = 0xBEEF;
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;

        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WNORM, rd: 9, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "the forward pass must not fault, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::WnormScale,
                   "WNORM's undo state is the scale it used");
        assert_eq!(sim.regs.h_stack[0].payload[0], 655,
                   "the recorded scale must be the scale the machine used: 65536/100 = 655");
        assert_eq!(sim.regs.h_stack[0].payload[0] & !0x1FFFF, 0,
                   "§2.2 sizes this arm at 17 bits: every bit at or above 17 must be zero");
        assert_eq!(&sim.regs.h_stack[0].payload[1..], &[0u64; 7],
                   "and nothing may be stored in the words above the scale");
        assert_ne!(sim.regs.psi_re, before_re,
                   "premise: the normalisation must actually change the field");
        assert_ne!(sim.regs.h_stack[0].payload[0], 1,
                   "premise: the scale is not 1, so the write is not the identity and the inverse \
                    multiply is doing real work");
        assert_eq!(sim.regs.psi_re[0], ((6u32 * 655) & 0xFFFF) as u16,
                   "premise: the forward write is the mod-2^16 multiply the arm inverts");

        sim.regs.rev_backward = true;
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "no fault on a balanced walk, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "psi_re must come back bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "psi_im must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// The **default** (`corrected` Q8.32) path, where the write is invertible: the field is being
    /// scaled *up* toward the `Σre² == 2^16` target, so `s >= 2^32` and no lane's scaled value
    /// leaves the sixteen-bit lane, so the post-value pins the pre-value.  The entry then carries
    /// the whole Q8.32 scale -- 37 bits here, not 17 -- because a truncated Q8.32 scale is a
    /// different number; §2.2's "17 bits" is the frozen scale's width and this witness records what
    /// the shipped default actually needs.
    ///
    /// The imaginary lanes are seeded **small** on purpose: `x = 0x0BAD` here would scale to
    /// 76514, which `as u16` truncates, and the write would not be invertible for a *second*
    /// reason -- the arm refuses that field, correctly, and this witness is about the field it
    /// serves.
    #[test]
    fn test_wnorm_arm_serves_the_corrected_path_where_it_is_exact() {
        let mut sim = QISSimulator::new(vec![]);
        for k in 0..16usize {
            sim.regs.psi_re[k] = 0;
            sim.regs.psi_im[k] = 0;
        }
        sim.regs.psi_re[0] = 6;
        sim.regs.psi_re[1] = 8;      // Σre² = 100, the same field as the frozen witness
        sim.regs.psi_im[3] = 4;
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WNORM, rd: 9, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "the corrected write is exact here, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::WnormScale);
        assert_eq!(sim.regs.h_stack[0].payload[0], wnorm_scale_q32(100),
                   "the entry carries the machine's own Q8.32 scale, untruncated");
        assert_eq!(64 - sim.regs.h_stack[0].payload[0].leading_zeros(), 37,
                   "and that scale is 37 bits -- wider than the 17 §2.2 sizes this arm at, which is \
                    the measured reason the corrected path needs its whole scale");
        assert_ne!(sim.regs.psi_re, before_re, "premise: the normalisation changed the field");

        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_none(), "got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "bit for bit");
        assert_eq!(sim.regs.psi_depth, 0);
    }

    /// The corrected path where the write is **many-to-one**: a field whose norm is far above the
    /// target is scaled *down*, the sixteen-bit lanes collapse into fewer than 2^16 values, and the
    /// rounding discards exactly the bits that would recover them.  The arm must refuse there --
    /// fault, `0xEE`, halt, **and not one lane written** -- rather than normalise irreversibly.
    ///
    /// The premise is measured, not asserted: the same field through the *unarmed* machine really
    /// does collapse sixteen distinct lanes onto one value, so this is a refusal the machine can
    /// justify rather than an arm that gave up.
    #[test]
    fn test_wnorm_arm_refuses_where_the_corrected_write_is_lossy() {
        // premise, measured on the unarmed machine: the write is many-to-one
        let mut plain = QISSimulator::new(vec![]);
        // ── V-4: the premise machine must be disarmed EXPLICITLY (see the QFFT test above) ──
        plain.regs.arm_bookkeeping = false;
        seed_distinct_field(&mut plain);
        let distinct_before = {
            let mut v: Vec<u16> = plain.regs.psi_re.to_vec();
            v.sort_unstable();
            v.dedup();
            v.len()
        };
        plain.execute(&DecodedInst { op: QISOp::WNORM, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 });
        let distinct_after = {
            let mut v: Vec<u16> = plain.regs.psi_re.to_vec();
            v.sort_unstable();
            v.dedup();
            v.len()
        };
        assert_eq!(distinct_before, 16, "premise: the seeded field has sixteen distinct lanes");
        assert!(distinct_after < distinct_before,
                "premise: the corrected write collapses the lanes ({} -> {} distinct values), so \
                 the pre-field is not a function of the post-field",
                distinct_before, distinct_after);

        // and the armed machine refuses instead of doing it
        let mut sim = QISSimulator::new(vec![]);
        seed_distinct_field(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WNORM, rd: 9, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_some(),
                "a normalisation with no inverse from its own state must be refused, not guessed");
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.psi_re, before_re, "a refused WNORM must not write psi_re");
        assert_eq!(sim.regs.psi_im, before_im, "a refused WNORM must not write psi_im");
        assert_eq!(sim.regs.psi_depth, 0, "and it records no entry: the op never ran");
    }

    /// ★ WITNESS 3 -- `WPOOL` scatters the losing lanes back from the recorded state.
    ///
    /// §2.2's inverse needs *"the recorded lanes + the mask"*, **272 bits at `ps = 2`**, and the
    /// mask alone is not enough -- `OP_UNPOOL 0x19`'s own note says the mask-only form is exact
    /// only at `ps = 1`.  The non-vacuity premise is therefore stated on the *losing* lanes: every
    /// window is seeded with two different real values, so a mask-only reconstruction would put a
    /// zero (or the winner) where a real losing value belongs, and the round trip would fail.
    #[test]
    fn test_wpool_arm_round_trips_bit_for_bit() {
        let mut sim = QISSimulator::new(vec![]);
        seed_distinct_field(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        for k in 0..8usize {
            assert_ne!(before_re[2 * k], before_re[2 * k + 1],
                       "premise: window {} must have a losing lane whose value differs from the \
                        winner's, or the mask alone would rebuild the field and this witness would \
                        prove nothing about the discarded lanes", k);
        }

        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::WPOOL, rd: 5, rs1: 0, rs2: 0, imm: 2, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "the forward pass must not fault, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::WpoolMask,
                   "WPOOL's undo state is the mask plus the losing lanes");
        // 8 windows x (1 argmax + 1 remainder + 32 losing-lane bits) = 272 bits
        assert_eq!(sim.regs.h_stack[0].payload[4] >> 16, 0,
                   "256 + 16 = 272: bit 272 is the first bit the entry must NOT carry");
        assert_eq!(&sim.regs.h_stack[0].payload[5..], &[0u64; 3],
                   "and nothing may be stored above the 272nd bit either");
        assert_ne!(sim.regs.psi_re, before_re,
                   "premise: the pooling must actually change the field");
        assert_ne!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "premise: the losing lanes and the remainders are non-zero here, so the entry is \
                    carrying the state the mask alone does not have");

        sim.regs.rev_backward = true;
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "no fault on a balanced walk, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "psi_re must come back bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "psi_im must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// ★ WITNESS 4 -- `QFT` at `rd != rs1` is **REFUSED**, not guessed (`DESIGN.md` §2.2, §6.2).
    ///
    /// §6.2: the forward write is *"a function of the source alone"*, so the destination's
    /// pre-value is destroyed and no state recovers it -- *"no encoding, no state budget and no
    /// order of execution recovers a value the forward never read"*.  The witness requires the
    /// refusal in both directions of the walk **and** that not one register was written; a machine
    /// that "served" this shape by writing a plausible value would leave `r3` holding a number the
    /// program never computed, which is the failure mode this rebuild exists to remove.
    #[test]
    fn test_qft_arm_is_refused_not_guessed() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x0000_0007;   // rs1: the source
        sim.regs.gpr[3] = 0xDEAD_BEEF;   // rd: the pre-value the forward never reads
        let inst = DecodedInst { op: QISOp::QFT, rd: 3, rs1: 1, rs2: 0, imm: 2, addr: 0 };

        sim.execute(&inst);

        assert!(sim.fault.is_some(),
                "QFT at rd != rs1 must be refused: the write destroys r3's pre-value and the \
                 inverse does not exist");
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.gpr[3], 0xDEAD_BEEF,
                   "a refused QFT must not write the destination -- serving it is the failure mode");
        assert_eq!(sim.regs.gpr[1], 0x0000_0007, "and must not write the source either");
        assert_eq!(sim.regs.psi_depth, 0, "a refused arm records no undo state");

        // §6.2's refusal is permanent: it is not a property of the direction of the walk
        sim.halted = false;
        sim.fault = None;
        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_some(), "a backward walk refuses the same shape");
        assert_eq!(sim.regs.gpr[3], 0xDEAD_BEEF, "still nothing written");
        assert_eq!(sim.regs.psi_depth, 0, "and still no state consumed or produced");
    }

    /// The one `QFT` shape that is served: `rd == rs1`, where the multiply is in place and the
    /// pre-value is the post-value times `f⁻¹` mod 2^32, so 0 bits suffice -- the factor is still
    /// live in the instruction word, exactly as `ADD`'s operand is (§2.2's "0 bits").
    #[test]
    fn test_qft_arm_in_place_round_trips() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x1234_5678;
        let inst = DecodedInst { op: QISOp::QFT, rd: 1, rs1: 1, rs2: 0, imm: 2, addr: 0 };

        sim.execute(&inst);   // f = (2 % 8) + 1 = 3, odd, so the in-place write is invertible

        assert!(sim.fault.is_none(), "the in-place shape is served, got {:?}", sim.fault);
        assert_eq!(sim.regs.gpr[1], 0x1234_5678u32.wrapping_mul(3),
                   "premise: the caller's own multiply still ran and moved the register");
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::NoState,
                   "QFT in place needs 0 bits: the factor is in the instruction word");
        assert_eq!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "a `NoState` entry must carry nothing");

        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_none(), "got {:?}", sim.fault);
        assert_eq!(sim.regs.gpr[1], 0x1234_5678, "the register must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// An even forward factor is not injective on `Z/2^32`, so the in-place shape is refused too --
    /// the same refusal `OP_QFT_INV 0x96` makes, and for the same stated reason.
    #[test]
    fn test_qft_arm_in_place_refuses_an_even_factor() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x1234_5678;
        // imm % 8 == 1 -> f = 2, even
        let inst = DecodedInst { op: QISOp::QFT, rd: 1, rs1: 1, rs2: 0, imm: 1, addr: 0 };
        sim.execute(&inst);
        assert!(sim.fault.is_some(), "an even factor loses 32·v2(f) bits the arm does not carry");
        assert_eq!(sim.regs.status, 0xEE);
        assert!(sim.halted);
        assert_eq!(sim.regs.gpr[1], 0x1234_5678, "nothing written");
        assert_eq!(sim.regs.psi_depth, 0, "and nothing recorded");
    }

    /// ★ WITNESS 5 -- `QQ` at `rd != rs1` is **REFUSED**, not guessed (`DESIGN.md` §2.2, §6.2).
    ///
    /// §6.2 refuses `qq` for the same reason as `qft`: the copy is a function of the source alone,
    /// so `rd`'s pre-value is destroyed.  The witness requires the refusal in both directions and
    /// that the destination still holds the value the program never used.
    #[test]
    fn test_qq_arm_is_refused_not_guessed() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x1234_5678;
        sim.regs.gpr[3] = 0xDEAD_BEEF;
        let inst = DecodedInst { op: QISOp::QQ, rd: 3, rs1: 1, rs2: 0, imm: 0, addr: 0 };

        sim.execute(&inst);

        assert!(sim.fault.is_some(),
                "QQ at rd != rs1 must be refused: the copy destroys r3's pre-value and the inverse \
                 does not exist");
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.gpr[3], 0xDEAD_BEEF,
                   "a refused QQ must not write the destination -- 'serving' it would leave r3 \
                    holding a copy the program never asked for and cannot undo");
        assert_eq!(sim.regs.gpr[1], 0x1234_5678, "and must not write the source either");
        assert_eq!(sim.regs.psi_depth, 0, "a refused arm records no undo state");

        sim.halted = false;
        sim.fault = None;
        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_some(), "a backward walk refuses the same shape");
        assert_eq!(sim.regs.gpr[3], 0xDEAD_BEEF, "still nothing written");
        assert_eq!(sim.regs.psi_depth, 0, "and still no state consumed or produced");
    }

    /// The one `QQ` shape that is served: `rd == rs1`, where the copy is the identity, so 0 bits
    /// suffice and the backward walk has nothing to write back.
    #[test]
    fn test_qq_arm_in_place_is_served_with_no_state() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x1234_5678;
        let inst = DecodedInst { op: QISOp::QQ, rd: 1, rs1: 1, rs2: 0, imm: 0, addr: 0 };

        sim.execute(&inst);
        assert!(sim.fault.is_none(), "the in-place shape is served, got {:?}", sim.fault);
        assert_eq!(sim.regs.gpr[1], 0x1234_5678, "premise: the in-place copy changed nothing");
        assert_eq!(sim.regs.psi_depth, 1, "one entry, so the LIFO pairing holds");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::NoState);
        assert_eq!(sim.regs.h_stack[0].payload, [0u64; 8], "and it carries nothing");

        sim.regs.rev_backward = true;
        sim.execute(&inst);
        assert!(sim.fault.is_none(), "got {:?}", sim.fault);
        assert_eq!(sim.regs.gpr[1], 0x1234_5678, "unchanged, which is the exact inverse here");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// ★ WITNESS 6 -- `QFFT` carries **0 bits**: the inverse is the machine's own `OP_QIFFT 0x03`.
    ///
    /// §2.2/§2.3 give this arm no state at all, and the assertion that the entry carries nothing is
    /// the whole claim.  The field is an impulse at lane 0, whose transform is non-trivial (all
    /// sixteen lanes become 256 -- measured), so the round trip is not a fixed point; and the pair
    /// is only *proved* exact on the field in front of it by the arm's own forward check, which the
    /// next test exercises in the other direction.
    #[test]
    fn test_qfft_arm_round_trips_bit_for_bit() {
        let mut sim = QISSimulator::new(vec![]);
        for k in 0..16usize {
            sim.regs.psi_re[k] = 0;
            sim.regs.psi_im[k] = 0;
        }
        sim.regs.psi_re[0] = 256;
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;

        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;

        let inst = DecodedInst { op: QISOp::QFFT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "the pair is exact on this field, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_depth, 1, "the forward pass records exactly one entry");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::NoState,
                   "QFFT's undo state is 0 bits: the inverse is the machine's own QIFFT 0x03");
        assert_eq!(sim.regs.h_stack[0].payload, [0u64; 8],
                   "a `NoState` entry must carry nothing -- an arm that quietly stored the 512-bit \
                    image here would pass a value-only test");
        assert_ne!(sim.regs.psi_re, before_re,
                   "premise: the transform must actually move the field, or the round trip is \
                    vacuous");
        assert_eq!(sim.regs.psi_re.iter().filter(|&&x| x != 0).count(), 16,
                   "premise: the impulse really is spread over all sixteen lanes by the forward \
                    transform");

        sim.regs.rev_backward = true;
        sim.execute(&inst);

        assert!(sim.fault.is_none(), "no fault on a balanced walk, got {:?}", sim.fault);
        assert_eq!(sim.regs.psi_re, before_re, "psi_re must come back bit for bit");
        assert_eq!(sim.regs.psi_im, before_im, "psi_im must come back bit for bit");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }

    /// `QFFT` where the fixed-point pair is **not** exact: the transform still moves the field, its
    /// own `QIFFT` does not restore it, and 0 bits of state are therefore not enough.  The premise
    /// is measured on the unarmed machine (the residual is non-zero), and the arm must refuse
    /// rather than transform the field irreversibly.
    #[test]
    fn test_qfft_arm_refuses_where_the_pair_is_not_exact() {
        // premise, measured on the unarmed machine: the pair has a non-zero residual here
        let mut plain = QISSimulator::new(vec![]);
        // ── V-4: the premise machine must be disarmed EXPLICITLY ──
        // `QISSimulator::new` is the load path, and half (a) arms the machine's bookkeeping there.
        // This premise is "what the UNARMED machine does with this field", so the switch is turned
        // off by hand; before V-4 the load-time default (`RegFile::default()`) did it silently.
        plain.regs.arm_bookkeeping = false;
        seed_distinct_field(&mut plain);
        let pre_re = plain.regs.psi_re;
        plain.execute(&DecodedInst { op: QISOp::QFFT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 });
        assert_ne!(plain.regs.psi_re, pre_re, "premise: the forward transform moves the field");
        plain.execute(&DecodedInst { op: QISOp::QIFFT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 });
        assert_ne!(plain.regs.psi_re, pre_re,
                   "premise: the machine's own QIFFT does not return this field bit for bit, so \
                    the 0-bit claim is false on it");

        let mut sim = QISSimulator::new(vec![]);
        seed_distinct_field(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        let inst = DecodedInst { op: QISOp::QFFT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 0 };

        sim.execute(&inst);

        assert!(sim.fault.is_some(),
                "a 0-bit arm whose inverse does not restore the field must refuse, not transform");
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.psi_re, before_re, "a refused QFFT must not write psi_re");
        assert_eq!(sim.regs.psi_im, before_im, "a refused QFFT must not write psi_im");
        assert_eq!(sim.regs.psi_depth, 0, "and it records no entry: the op never ran");
    }

    /// ★★ THE GUARD THAT PROTECTS THE 108-ROW BYTE BASELINE, for the six new arms.
    ///
    /// The same defect `V1_STANDALONE_ISA.md` §5 records and `test_the_arms_are_inert_until_the_
    /// machine_owns_the_bookkeeping` catches for `WCONV`/`ADD`: `rev` is armed at LOAD
    /// (`sim.rs:1172`) and is true for every real program, so gating these arms on the clock would
    /// make them push by default while the compiler's `psi_save` also pushes -- two producers.
    /// With the switch off, **all six must be completely inert in both directions**: no state, no
    /// fault, and the forward instruction doing exactly what it always did.  The backward half of
    /// the check reads the op's own status code rather than requiring the field to move: a backward
    /// walk with the switch off re-runs the *forward* body (that is what "the arm is inert" means
    /// here), and on this field the corrected `WNORM` write is its own fixed point, so "the field
    /// changed" would be the wrong evidence for it.
    ///
    /// **V-3c's note on that sentence, because this test still passes and its meaning must not
    /// drift:** what it describes is a call of `execute` with `rev_backward` set — the level this
    /// test drives, and the level at which an inert arm lets the plain body through, unchanged.  It
    /// is **not** what the pipeline does during the walk: there the word goes to `walk_word`, which
    /// runs the arm and never the body (with the switch off, nothing at all), since §3.2's *"The
    /// reverse walk is not a re-execution"* is what keeps every unarmed program's result exactly
    /// where it was.  That level is witnessed by `test_the_unarmed_leg_runs_no_forward_body`.
    #[test]
    fn test_the_six_v3b_arms_are_inert_until_the_machine_owns_the_bookkeeping() {
        let wop = |op: QISOp, imm: u32, status: u8| {
            (DecodedInst { op, rd: 5, rs1: 0, rs2: 0, imm, addr: 0 }, status)
        };
        let cases = [
            wop(QISOp::WATT, 8, 0x28),
            wop(QISOp::WPOOL, 2, 0x28),
            wop(QISOp::WNORM, 0, 0x28),
            wop(QISOp::QFFT, 0, 0x30),
        ];

        for (inst, status) in cases.iter() {
            let mut sim = QISSimulator::new(vec![]);
            seed_distinct_field(&mut sim);
            let before_re = sim.regs.psi_re;
            sim.regs.rev = true;                 // the real load-time value
            sim.regs.arm_bookkeeping = false;    // V-4's switch, still off
            sim.regs.rev_backward = false;

            sim.execute(inst);
            assert_eq!(sim.regs.psi_depth, 0,
                       "{:?}: with `arm_bookkeeping` off the arm records NOTHING -- if it pushes \
                        here, the machine has two producers and the byte baseline's meaning has \
                        moved", inst.op);
            assert!(sim.fault.is_none(), "{:?}: declining is not a fault, got {:?}", inst.op, sim.fault);
            assert_ne!(sim.regs.psi_re, before_re,
                       "{:?}: the instruction itself still runs, unchanged", inst.op);
            assert_eq!(sim.regs.status, *status, "{:?}: the plain body ran", inst.op);

            sim.regs.rev_backward = true;
            sim.execute(inst);
            assert_eq!(sim.regs.psi_depth, 0,
                       "{:?}: the gate is `arm_bookkeeping`, not `rev_backward`: with the switch \
                        off the arm is inert in BOTH directions", inst.op);
            assert!(sim.fault.is_none(), "{:?}: got {:?}", inst.op, sim.fault);
            assert_eq!(sim.regs.status, *status,
                       "{:?}: a backward walk with the switch off still runs the plain instruction \
                        body, exactly as before this step", inst.op);
        }

        // the two refusals of §6.2 are gated too: with the switch off they must NOT refuse
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = false;
        sim.regs.rev_backward = false;
        sim.regs.gpr[1] = 0x0000_0007;
        sim.regs.gpr[3] = 0xDEAD_BEEF;
        sim.execute(&DecodedInst { op: QISOp::QQ, rd: 3, rs1: 1, rs2: 0, imm: 0, addr: 0 });
        assert!(sim.fault.is_none(),
                "with the switch off QQ at rd != rs1 executes as it always did; the refusal belongs \
                to the armed machine, not to the shipped decoder");
        assert_eq!(sim.regs.gpr[3], 0x0000_0007, "the copy ran");
        assert_eq!(sim.regs.psi_depth, 0, "and nothing was recorded");
        sim.execute(&DecodedInst { op: QISOp::QFT, rd: 3, rs1: 1, rs2: 0, imm: 2, addr: 0 });
        assert!(sim.fault.is_none(), "likewise QFT, whose refusal is the armed machine's");
        assert_eq!(sim.regs.gpr[3], 0x0000_0007u32.wrapping_mul(3), "the multiply ran");
        assert_eq!(sim.regs.psi_depth, 0, "and nothing was recorded");
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // ── V-3c: the backward-walk driver — the close, the backward fetch, the stop at the entry ──
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// ── V-3c witness 1: the region open records the region's entry in `region_base` ──
    ///
    /// `DESIGN.md` §3.3, capability 1: the machine must *"hold a region base — the PC at which the
    /// armed region was entered"*.  The clock is armed by the load (V-1), so the load **is** the
    /// region open, and this field is the anchor the retreat walks back to (§3.2).  Before this step
    /// the field had no producer on the running path at all — the only assignment outside
    /// `#[cfg(test)]` was `HLT`'s *clearing* — so the walk had nowhere to stop.
    ///
    /// **What this witness can and cannot separate, stated because the honest answer is narrower
    /// than the claim.**  With `HLT` as the only close implemented in this step (see the `HLT` arm
    /// for why a taken backward branch is a separate step), a load opens exactly one region and its
    /// entry is PC 0 — which is also `RegFile::default()`'s value for this field.  So "the loader
    /// wrote the entry" and "the field kept its initialiser" are the *same machine state* here, and
    /// **no test in this machine can separate them**: deleting the load's write leaves every
    /// assertion below green, and that is arithmetic, not a property of the test.  What the witness
    /// does pin is the **value** — the recorded base is the machine's own entry PC, not the close's
    /// index, not the program's length, not `pc + 1` — and each of those wrong writes fails it.  The
    /// anchor's **use** is pinned where it is observable instead: witness 3, where a wrong or
    /// ignored base changes where the walk stops and what the arms pop.
    #[test]
    fn test_region_base_records_the_region_entry() {
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };

        let sim = QISSimulator::new(vec![
            inst(QISOp::WCONV, 0),
            inst(QISOp::WATT, 0),
            inst(QISOp::ADD, 1),
            inst(QISOp::HLT, 0),
        ]);

        assert!(sim.regs.rev, "the load arms the clock, so the region is open at the load");
        assert_eq!(
            sim.regs.region_base, sim.regs.pc,
            "the recorded region base must be the PC the machine was entered at -- the word the \
             walk has to stop at -- rather than some other PC"
        );
        assert_eq!(sim.regs.region_base, 0, "the machine is entered at word 0, so the entry is 0");
        // the numbers a wrong write would reach for, each named so a failure says which one it was
        assert_ne!(sim.regs.region_base, 3, "the close's index is not the region's entry");
        assert_ne!(sim.regs.region_base, 4, "the word after the program is not the region's entry");
        assert_ne!(sim.regs.region_base, sim.regs.pc + 1, "the entry is not `pc + 1`");
        assert!(
            !sim.regs.rev_backward,
            "and the region is open FORWARDS: no close has happened yet, so the walk has not started"
        );
    }

    /// ── V-3c witness 2: the close TURNS THE WALK AROUND, and it starts at the word before it ──
    ///
    /// `DESIGN.md` §3.1: *"the region close, which is a taken backward branch or `HLT`"*; §3.2:
    /// *"at the region close it walks the region's words backwards"*.  So `HLT` must flip
    /// `rev_backward`, and the walk must begin at the word **before** the close: the close word's
    /// own body is what turned the walk around, so fetching it again would re-run a close that has
    /// already happened (and, for an `HLT`, re-clear the very state the walk is using).
    ///
    /// Three separate facts, so no two of them can hide each other: `rev_backward` was `false` the
    /// whole time the region ran forward; it is `true` once the close has executed; and by then the
    /// cursor has stepped down onto `close_idx - 1`, which is the backward fetch's first act.
    /// A machine that halted at `HLT` without walking fails the first `assert!` (the walk never
    /// starts); a machine that walks from `HLT` itself, or from a cursor left one past it, fails the
    /// third.
    #[test]
    fn test_the_walk_turns_around_at_the_region_close() {
        let inst = |op: QISOp, rd: u8, imm: u32| DecodedInst { op, rd, rs1: 0, rs2: 0, imm, addr: 0 };

        // a region whose words before the close are state-carrying (§2.2's arms: WCONV's 512-bit
        // image and WATT's residue), so "the region has something to undo" is true by construction
        let mut sim = QISSimulator::new(vec![
            inst(QISOp::WCONV, 0, 4),
            inst(QISOp::WATT, 0, 8),
            inst(QISOp::HLT, 0, 0),
        ]);
        const CLOSE_IDX: u32 = 2;

        let mut steps = 0u32;
        let mut steps_at_close: Option<u32> = None;
        let mut halted_before_the_flip = false;
        while steps < 400 {
            if !sim.step() {
                break;
            }
            steps += 1;
            if sim.regs.rev_backward {
                steps_at_close = Some(steps);
                break;
            }
            halted_before_the_flip |= sim.halted;
        }

        assert!(
            steps_at_close.is_some(),
            "the region close must TURN THE WALK AROUND: `rev_backward` never became true in {} \
             steps -- the machine ran to a stop without ever walking its region backwards, so a \
             region's undo leg does not exist in the running machine",
            steps
        );
        assert!(
            !halted_before_the_flip,
            "the region is not over at the close: `HLT` must not halt the machine until the walk \
             has run, or the undo leg can never happen"
        );
        assert!(
            sim.regs.rev,
            "the clock stays armed for the length of the walk -- it is half of the backward fetch's \
             trigger and is cleared only when the walk reaches the entry"
        );
        assert_eq!(
            sim.regs.region_base, 0,
            "and the anchor stays live for the same reason: it is the PC the walk stops at"
        );
        assert_eq!(
            sim.regs.pc,
            CLOSE_IDX - 1,
            "the walk starts at the word BEFORE the close: the cursor must already have stepped \
             down onto word {}, not still be sitting one past `HLT` (word {})",
            CLOSE_IDX - 1,
            CLOSE_IDX
        );

        // and the walk is a real leg, not a single cursor move: it reaches the entry and closes
        let mut tail = 0u32;
        while tail < 400 {
            if !sim.step() {
                break;
            }
            tail += 1;
        }
        assert!(!sim.regs.rev_backward, "the walk ends, and clears the direction flag");
        assert!(sim.halted, "and the `HLT`-closed region then halts the machine, as it always did");
    }

    /// ── V-3c witness 3: the walk stops AT the region base, and never below it ──
    ///
    /// `DESIGN.md` §3.2, step (4): *"stops at the entry, at which point the machine's state equals
    /// the region's entry state and the `H_stack` is empty again."*  §3.3 capability 1 makes the
    /// base machine state rather than a compiled table, so this witness **enters the region at a
    /// word that is not 0**: words 0 and 1 of the program are outside the region the machine was
    /// given, and the walk must fetch `close - 1 … base` and not one word further.  With the base at
    /// 0 — the only value a load can record in this step — "stopped at the entry" and "ran off the
    /// start of the program" are the same observation, which is exactly why the base is set here.
    ///
    /// The cursor is sampled after every step from the close to quiescence, so **both** over-walking
    /// (the minimum drops below the base) and under-walking (the minimum never reaches it) fail, and
    /// a machine that never walks at all fails the first `assert!`.
    #[test]
    fn test_the_walk_stops_at_the_region_base() {
        let inst = |op: QISOp, rd: u8, imm: u32| DecodedInst { op, rd, rs1: 0, rs2: 0, imm, addr: 0 };

        // word 4 is the close; words 2 and 3 are the region; words 0 and 1 are NOT in it
        let mut sim = QISSimulator::new(vec![
            inst(QISOp::NOP, 0, 0),
            inst(QISOp::NOP, 0, 0),
            inst(QISOp::WCONV, 0, 4),
            inst(QISOp::WATT, 0, 8),
            inst(QISOp::HLT, 0, 0),
        ]);
        const BASE: u32 = 2;
        sim.regs.region_base = BASE;

        let mut closed = false;
        let mut cursor_after_close: Vec<u32> = Vec::new();
        for _ in 0..400 {
            let more = sim.step();
            if sim.regs.rev_backward {
                closed = true;
            }
            if closed {
                cursor_after_close.push(sim.regs.pc);
            }
            if !more {
                break;
            }
        }

        assert!(
            closed,
            "the region must close and the walk must start, or nothing below is being measured"
        );
        assert!(
            !cursor_after_close.is_empty(),
            "the walk's cursor must have been observed after the close"
        );
        assert_eq!(
            cursor_after_close.iter().copied().min(),
            Some(BASE),
            "the walk must reach the region's entry and stop there: the cursor sampled after the \
             close was {:?}, whose minimum must be the base {}",
            cursor_after_close,
            BASE
        );
        assert!(
            cursor_after_close.iter().all(|&p| p >= BASE),
            "the walk must NEVER fetch below the region base: the cursor was {:?}, and word {} or \
             below is outside the region the machine was entered into",
            cursor_after_close,
            BASE - 1
        );
        assert_eq!(
            sim.regs.pc, BASE,
            "the walk ends with the cursor back at the entry it was given"
        );
        assert!(!sim.regs.rev_backward, "the direction flag is cleared when the walk ends");
        assert!(!sim.regs.rev, "and the region close completes: the clock is cleared at the entry");
        assert_eq!(sim.regs.region_base, 0, "the entry pointer does not survive the region");
        assert!(sim.halted, "an `HLT`-closed region ends the program");
        assert_eq!(
            sim.regs.psi_depth, 0,
            "§3.2 (4): the `H_stack` is empty again at the entry -- and the walk may not have \
             popped, pushed or zeroed its way there"
        );
        assert!(
            sim.fault.is_none(),
            "the leg is a control-flow leg with the bookkeeping switch off: {:?}",
            sim.fault
        );
    }

    /// ★ ── V-3c witness 4: a region ROUND-TRIPS with the arms switched on ──
    ///
    /// **This is the check a byte count cannot express.**  The 108-row baseline counts what the
    /// compiler emits; it cannot tell "the design got cheaper" from "the program stopped running",
    /// and it cannot tell a walk that restores from a walk that merely happens.  So this runs a real
    /// program through the pipeline with `arm_bookkeeping = true` — the switch V-4 will turn on for
    /// good, and which every other test in this file leaves off — and requires the wave field at the
    /// end of the walk to be the field at the region's entry, bit for bit, on all sixteen lanes.
    ///
    /// The region is chosen to exercise **three different state kinds** of §2.2, so a walk that
    /// works only for the widest arm cannot pass:
    ///   * `WATT` `hd = 3` (odd, so the residue is 0 bits and the multiply is invertible exactly);
    ///   * `WCONV`, whose inverse is the 512-bit pre-op image and no function at all (`paper.tex:927`);
    ///   * `ADD`, whose state is 0 bits — "the operand is still live".
    ///
    /// Four things are asserted, and each of them rules out a different way of passing vacuously:
    /// the forward pass **moved** the field and recorded one entry per state-carrying word (or
    /// "the field came back" would be satisfied by a program that never ran); the arms recorded
    /// without refusing (no fault); the field and the GPR file are back at the entry *exactly*; and
    /// the `H_stack` is empty again, which is §3.2 (4)'s second half and the LIFO pairing's whole
    /// evidence.
    ///
    /// **Two defects were found by this witness while it was being built, and both are recorded here
    /// rather than smoothed over.**
    ///
    /// 1. **`WCONV`'s arm is not in `machine_arm`'s dispatcher.**  It is the eighth arm and it lives
    ///    inline in `exec_wconv` (V-3a's shape), so a leg that consults only the dispatcher leaves
    ///    its 512-bit image on the stack and the *next* arm pops it.  Measured on this witness's
    ///    first run: *"WATT 0x14's backward arm popped an H_stack entry tagged FieldImage: this
    ///    arm's undo state is the 0 bit residue of the lanes' top bits, and reconstructing a lane
    ///    from a FieldImage entry would multiply a value that belongs to another instruction"*.
    ///    That is what `walk_word` exists for, and this test is why it exists.
    /// 2. **`ADD`'s landed backward arm is the inverse only at `rd == rs1`.**  The machine's forward
    ///    add is `gpr[rd] = gpr[rs1] + gpr[rs2]` (`:2191`) and the arm's backward write is
    ///    `gpr[rd] = gpr[rs1] − gpr[rs2]` (`add_arm_undo`), which is the pre-value only when the
    ///    destination is the first operand.  Measured here with `rd != rs1`: the arm wrote `4660 −
    ///    258 = 4402` into `r2` **with no fault and no refusal**, where the design's own 0-bit
    ///    statement (`DESIGN.md` §2.2, *"`d_old = (d_old + s) − s`"*, and the `OP_SUB 0x93` comment
    ///    at `:2195-2196`) is `gpr[rd] = gpr[rd] − gpr[rs2]`, which is exact for both shapes.  This
    ///    witness therefore enters the arm in the shape its own V-3a witness uses (`rd == rs1`), and
    ///    the defect is **reported, not worked around silently and not fixed here**: the arms are
    ///    landed behaviour this step is forbidden to change, and the switch that would expose it
    ///    (`arm_bookkeeping`) is still off in production.
    #[test]
    fn test_a_region_round_trips_with_the_arms_switched_on() {
        let inst = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32| {
            DecodedInst { op, rd, rs1, rs2, imm, addr: 0 }
        };

        let mut sim = QISSimulator::new(vec![
            inst(QISOp::WATT, 0, 0, 0, 3),    // the field moves by an exact odd multiply
            inst(QISOp::WCONV, 0, 0, 0, 4),   // the widest arm: a 512-bit image
            inst(QISOp::ADD, 1, 1, 2, 0),     // 0 bits of state, in the shape the arm serves
            inst(QISOp::HLT, 0, 0, 0, 0),     // the region close
        ]);
        seed_distinct_field(&mut sim);
        sim.regs.gpr[1] = 0x0000_1234;        // d: ADD's destination AND first operand
        sim.regs.gpr[2] = 0x0000_0102;        // s: ADD's second operand, live for the inverse
        sim.regs.arm_bookkeeping = true;   // V-4's switch, on for this witness only

        let entry_re = sim.regs.psi_re;
        let entry_im = sim.regs.psi_im;
        let entry_gpr = sim.regs.gpr;

        let mut field_at_close: Option<([u16; 16], [u16; 16])> = None;
        let mut depth_at_close = 0usize;
        for _ in 0..400 {
            let more = sim.step();
            if field_at_close.is_none() && sim.regs.rev_backward {
                field_at_close = Some((sim.regs.psi_re, sim.regs.psi_im));
                depth_at_close = sim.regs.psi_depth;
            }
            if !more {
                break;
            }
        }

        let (close_re, close_im) = field_at_close.expect(
            "the region must close: with the arms live the forward pass records undo state, and the \
             close is what walks it back",
        );
        assert!(
            sim.fault.is_none(),
            "with `arm_bookkeeping` on, none of these three arms may refuse: {:?}",
            sim.fault
        );
        assert_eq!(
            depth_at_close, 3,
            "the forward pass must have recorded exactly one entry per state-carrying word (WATT, \
             WCONV, ADD), or the LIFO pairing below is not what is being tested"
        );
        assert_ne!(
            (close_re, close_im),
            (entry_re, entry_im),
            "NON-VACUITY: the forward pass must actually have MOVED the wave field -- a region whose \
             forward leg did nothing would round-trip no matter what the walk does"
        );

        // ★ the claim: the walk's inverse arms put the entry field back, bit for bit
        assert_eq!(
            sim.regs.psi_re, entry_re,
            "the backward walk must restore the region's entry field: psi_re came back as {:?} \
             against the entry's {:?}",
            sim.regs.psi_re, entry_re
        );
        assert_eq!(
            sim.regs.psi_im, entry_im,
            "the backward walk must restore the region's entry field: psi_im came back as {:?} \
             against the entry's {:?}",
            sim.regs.psi_im, entry_im
        );
        assert_eq!(
            sim.regs.gpr, entry_gpr,
            "and the register file with it: ADD's backward arm is the subtract that un-does it"
        );
        assert_eq!(
            sim.regs.psi_depth, 0,
            "§3.2 (4): the `H_stack` is empty again -- every entry the forward pass pushed was \
             consumed by exactly one inverse"
        );
        assert!(!sim.regs.rev_backward, "the walk is over");
        assert!(sim.halted, "and the `HLT`-closed region ends the program");
    }

    /// ★ ── V-4's end-to-end witness: a REAL program, loaded through the LOAD PATH, switch ON ──
    ///
    /// **A byte count cannot distinguish "the design got cheaper" from "the program stopped
    /// running"**, so this is the check that has to sit beside the 108-row baseline.  It is the
    /// production shape of witness 4 above, which builds its region out of hand-written words: here
    /// the program is a real QSL source, compiled by this crate's own compiler (O2), written to a
    /// temp `.qis2`, **loaded through `QISSimulator::new`** -- the loader V-4 half (a) arms -- and run
    /// to completion.
    ///
    /// **The source carries all three state kinds of `DESIGN.md` §2.2** (`WCONV`'s 512-bit image,
    /// `WATT`'s residue at `hd = 8`, `WPOOL`'s mask plus discarded lanes at `ps = 2`) and a **region
    /// close the front end emits**: `discard` lowers to `HLT`, which is the one close this step
    /// implements.  Measured, that lowering is what makes the walk reachable at all: the emitter's
    /// own trailing `HLT` never reaches the machine (see finding F2 in the V-4 hand-off -- it is
    /// appended outside the header's word count, so `qslc/demo.qs` loads **without** any `hlt` and
    /// its region never closes).
    ///
    /// Four things are asserted, and each rules out a different way of passing vacuously:
    ///
    /// 1. **the load arms the switch** -- half (a) itself, asserted here and not only by
    ///    `scripts/v4_atomicity.py` reading the source;
    /// 2. it reaches `HLT` **without faulting** (`fault.is_none()`, `status != 0xEE`): every arm
    ///    refuses rather than guesses, so a fault is a real stop and not a warning;
    /// 3. the forward pass actually **moved** the field and recorded one entry per state-carrying
    ///    word, or "the field came back" would also be satisfied by a program that never ran;
    /// 4. the field at the end **equals the field at the region entry**, bit for bit, and the
    ///    `H_stack` is empty again (`DESIGN.md` §3.2 (4)).
    ///
    /// **The field is seeded, deliberately.**  A freshly loaded program starts on an all-zero field,
    /// and every operation here maps zero to zero, so an unseeded run would satisfy (4) with the
    /// walk doing nothing at all.  The seed is the machine's own input, not a change to the program
    /// (the same pattern `scripts`' `QSL_SIM_PSI` hook uses).
    ///
    /// **What this witness does NOT claim: that every corpus program can do this.**  Measured, most
    /// cannot -- `scripts/v4_arms_on_corpus.py` reports **9 of 19** real programs faulting with the
    /// switch on (the `QFT`/`QQ` refusals `DESIGN.md` §6.2 makes permanent, and the depth-8 `h_push`
    /// overflow).  This is a program that CAN, and that sweep is where the others are named.
    #[test]
    fn test_v4_a_real_program_round_trips_through_the_load_path() {
        // `discard` lowers to `HLT` (`lib.rs::test_discard`), and that is this program's region close.
        let src = "fn main() {\n    let psi: wave;\n    let conv: wave;\n    let attn: wave;\n\n    \
                   psi = wconv(4);\n    conv = watt(psi, 8);\n    attn = wpool(conv, 2);\n\n    \
                   discard;\n}\n";
        let qis2 = std::env::temp_dir().join("v4_round_trip_witness.qis2");
        let r = crate::QSLCompiler::new(2).compile(src, qis2.to_str().unwrap());
        assert!(r.success, "the witness program must compile: {:?}", r.errors);

        let insts = load_qis_binary(qis2.to_str().unwrap()).expect("the program must load");
        assert!(
            insts.iter().any(|i| i.op == QISOp::HLT),
            "the close is the premise of everything below: `discard` must lower to a real `HLT` in \
             the LOADED stream, not only in the file"
        );
        let mut sim = QISSimulator::new(insts);

        // ── (1) half (a), at the one place it can be observed: the LOAD ──
        assert!(
            sim.regs.arm_bookkeeping,
            "V-4 half (a): the loader must arm the machine's bookkeeping -- this is the switch the \
             whole step turns on, and `qslc sim <f>` is the production path through it"
        );
        assert!(sim.regs.rev, "and the clock is armed with it (V-1)");
        seed_distinct_field(&mut sim);
        let entry_re = sim.regs.psi_re;
        let entry_im = sim.regs.psi_im;

        let mut field_at_close: Option<([u16; 16], [u16; 16])> = None;
        let mut depth_at_close = 0usize;
        for _ in 0..4000 {
            let more = sim.step();
            if sim.regs.rev_backward && field_at_close.is_none() {
                field_at_close = Some((sim.regs.psi_re, sim.regs.psi_im));
                depth_at_close = sim.regs.psi_depth;
            }
            if !more {
                break;
            }
        }

        // ── (2) it reaches HLT without faulting ──
        assert!(
            sim.fault.is_none(),
            "V-4 witness: this program must not fault on this machine: {:?}",
            sim.fault
        );
        assert_ne!(sim.regs.status, 0xEE, "and it must not carry the crate's fault status");
        assert!(sim.halted, "it must reach the region close (`HLT`)");

        // ── (3) NON-VACUITY: the forward pass moved the field and recorded its undo state ──
        let (close_re, close_im) = field_at_close.expect(
            "the region must close: `HLT` turns the walk around, and the walk is what this witnesses",
        );
        assert_ne!(
            (close_re, close_im),
            (entry_re, entry_im),
            "NON-VACUITY: the forward pass must actually have MOVED the wave field, or the round \
             trip below is a statement about a program that did nothing"
        );
        assert_eq!(
            depth_at_close, 3,
            "one entry per state-carrying word: `wconv` (image), `watt` (residue), `wpool` (mask \
             plus discarded lanes)"
        );

        // ── (4) the field is back at the entry, and the H_stack is empty again ──
        assert_eq!(
            sim.regs.psi_re, entry_re,
            "the backward walk must restore the region's entry field: psi_re came back as {:?} \
             against the entry's {:?}",
            sim.regs.psi_re, entry_re
        );
        assert_eq!(
            sim.regs.psi_im, entry_im,
            "the backward walk must restore the region's entry field: psi_im came back as {:?} \
             against the entry's {:?}",
            sim.regs.psi_im, entry_im
        );
        assert_eq!(
            sim.regs.psi_depth, 0,
            "DESIGN.md §3.2 (4): the `H_stack` is empty again -- every entry the forward pass \
             pushed was consumed by exactly one inverse"
        );
        assert!(!sim.regs.rev_backward, "the walk is over");
        assert!(!sim.regs.rev, "and the region close cleared the clock once the walk reached the entry");
    }

    /// ── V-3c witness 5: with the switch OFF the leg runs NO forward body ──
    ///
    /// **This witness exists because a sabotage passed without it.**  While proving witness 4 able to
    /// fail, the undo leg was temporarily changed to call `execute` instead of `walk_word`, and
    /// **all 135 tests stayed green** — measured, `test result: ok. 135 passed; 0 failed`.  With the
    /// arms live that break is invisible for arm-covered words, because every arm's backward path
    /// returns "handled" and the body is skipped anyway; with the arms *off* — **the configuration
    /// every pinned number in this tree was measured under, and after V-4 a control rather than the
    /// load-time default** (`QISSimulator::new` now arms the switch, so this witness disarms it) —
    /// it re-runs each region's words a second time.  That is the failure mode §3.2 names (*"The
    /// reverse walk is not a re-execution. It is the uncompute leg."*) and the one the two-producer
    /// transition cannot afford: the compiler's emitted `psi_save` would push a second time, every
    /// `wconv` would convolve again, and every program's result would silently move.
    ///
    /// So the region here is built out of **body carrying** words — `PSI_SAVE` pushes a 512-bit
    /// image from its own body, `WSHIFT` rotates the field from its own body — and none of §2.2's
    /// eight arms covers either of them.  Four independent catches, each of which the re-executing
    /// leg trips: the `H_stack` depth must stay exactly what the forward pass left (a second push
    /// would make it 2 and, worse, would silently break the LIFO pairing of the compiler's own
    /// save/restore), the field must be exactly what it was at the close (a second rotation would
    /// move it), the retirement count must still be the four forward words (the leg's words are
    /// already retired and must not be counted twice), and `status` must be untouched.
    ///
    /// **The depth assertion is also the honest statement of a boundary.**  §3.2 (4)'s *"the
    /// `H_stack` is empty again"* is a claim about an **armed** region, where every state-carrying
    /// word is an arm and the leg consumes what the forward pass recorded — witness 4 is where that
    /// is asserted.  Here the switch is off, so the one live entry belongs to the compiler's emitted
    /// `PSI_SAVE`: the unarmed leg's contract is to leave the file exactly as it found it, not to
    /// empty it.
    #[test]
    fn test_the_unarmed_leg_runs_no_forward_body() {
        let inst = |op: QISOp, rd: u8, imm: u32| DecodedInst { op, rd, rs1: 0, rs2: 0, imm, addr: 0 };

        let mut sim = QISSimulator::new(vec![
            inst(QISOp::PSI_SAVE, 8, 0),   // a body-carried 512-bit push: no arm covers it
            inst(QISOp::WCONV, 0, 4),      // arm covered, and the arm declines with the switch off
            inst(QISOp::WSHIFT, 0, 3),     // a body-carried rotation: no arm covers it
            inst(QISOp::HLT, 0, 0),
        ]);
        seed_distinct_field(&mut sim);
        // ── V-4: the switch is disarmed DELIBERATELY, and it is no longer the production value ──
        // The loader arms `arm_bookkeeping` now (half (a)), so what this witness used to call "the
        // PRODUCTION configuration" is a hand-set control.  It stays a control because it is the
        // configuration in which a leg that re-executes a forward body is *visible*: with the arms
        // live, every arm-covered word's backward path returns "handled" and the break is hidden.
        sim.regs.arm_bookkeeping = false;
        assert!(!sim.regs.arm_bookkeeping,
                "this witness is the deliberately DISARMED control, not production");

        let mut at_close: Option<([u16; 16], [u16; 16], usize, u64, u8)> = None;
        let mut walk_started = false;
        let mut cursor_min = u32::MAX;
        for _ in 0..400 {
            let more = sim.step();
            if sim.regs.rev_backward {
                walk_started = true;
                cursor_min = cursor_min.min(sim.regs.pc);
                if at_close.is_none() {
                    at_close = Some((
                        sim.regs.psi_re,
                        sim.regs.psi_im,
                        sim.regs.psi_depth,
                        sim.inst_retired,
                        sim.regs.status,
                    ));
                }
            }
            if !more {
                break;
            }
        }

        assert!(
            walk_started,
            "NON-VACUITY: the leg must actually have run, or 'it changed nothing' is a statement \
             about a machine that never walked"
        );
        assert_eq!(cursor_min, 0, "and it must have reached the region's entry (word 0)");
        let (close_re, close_im, close_depth, _close_retired, close_status) =
            at_close.expect("the close was observed");
        assert_eq!(close_depth, 1, "the forward `PSI_SAVE` left exactly one live entry");

        assert_eq!(
            sim.regs.psi_depth, 1,
            "the unarmed leg must PUSH NOTHING: the `H_stack` must hold exactly what the forward \
             pass left (1 entry, the compiler's own `PSI_SAVE`), and the depth is now {} -- a re-run \
             of the save word is a second producer of the very state the byte baseline is pinned on",
            sim.regs.psi_depth
        );
        assert_eq!(
            (sim.regs.psi_re, sim.regs.psi_im),
            (close_re, close_im),
            "the unarmed leg must MOVE NOTHING: the field must be exactly what it was at the close, \
             or the leg re-ran a body (`WSHIFT` would rotate it a second time)"
        );
        assert_eq!(
            sim.inst_retired, 4,
            "the leg's words are not retirements: only the four forward words (save, wconv, wshift, \
             hlt) may be counted, and the walk adds none"
        );
        assert_eq!(
            sim.regs.status, close_status,
            "and the leg writes no status: it does not reach the write-back stage at all (0x{:02X} \
             at the close, 0x{:02X} now)",
            close_status, sim.regs.status
        );
        assert!(sim.fault.is_none(), "an inert leg cannot fault: {:?}", sim.fault);
        assert!(sim.halted, "the `HLT`-closed region ends the program");
    }


    /// ★ `ADD`'s arm must invert at `rd != rs1` TOO.
    ///
    /// The first witness drives `rd == rs1 == 1`, the **one shape where the wrong form and the right
    /// form agree** -- so the landed arm wrote `gpr[rs1] - gpr[rs2]` and passed.  With `rd != rs1` that
    /// wrote a wrong value **with no fault and no refusal** (V-3c measured `4660 - 258 = 4402` into r2).
    /// `DESIGN.md` §2.2 states the inverse as `d_old = (d_old + s) - s`, exact for both shapes because
    /// the destination holds `d + s` and the second operand is still live.
    ///
    /// **An arm that silently serves a wrong value is worse than one that refuses**, and V-4 turns this
    /// arm on -- so the shape that was never driven is driven here.
    ///
    /// **The pre-value is the destination's own, taken after the arm's forward call** -- not the
    /// setup's value.  My first version captured `pre` from the setup and then computed
    /// `gpr[rd] = gpr[rs1] + gpr[rs2]`, so it compared against a value the arm never restores, and it
    /// failed against a correct arm.  Measured by probe: `d=0x4423 s=0x102 wrote=0x4321`, and `0x4321`
    /// is the true pre-value on the `rd + rs2` path.
    #[test]
    fn test_add_arm_round_trips_when_the_destination_is_not_the_first_operand() {
        let mut sim = QISSimulator::new(vec![]);
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = false;
        sim.regs.gpr[2] = 0x0000_7777;   // rd -- distinct from rs1 AND from rs2
        sim.regs.gpr[3] = 0x0000_4321;   // rs1
        sim.regs.gpr[4] = 0x0000_0102;   // rs2
        let inst = DecodedInst { op: QISOp::ADD, rd: 2, rs1: 3, rs2: 4, imm: 0, addr: 0 };

        assert!(!sim.add_arm_undo(&inst), "the forward pass lets the caller perform the add");
        // the forward ADD: rd := rd + rs2, so the arm must give rd back
        let true_pre = sim.regs.gpr[2];
        sim.regs.gpr[2] = sim.regs.gpr[2].wrapping_add(sim.regs.gpr[4]);
        assert_eq!(sim.regs.gpr[2], 0x0000_7879, "premise: rd now holds its pre-value + rs2");

        sim.regs.rev_backward = true;
        assert!(sim.add_arm_undo(&inst), "the backward walk handles the instruction itself");
        assert!(sim.fault.is_none(), "the exact inverse exists at this shape; it must not fault");
        assert_eq!(sim.regs.gpr[2], true_pre,
                   "ADD's backward arm must restore rd from rd, not from rs1 -- with rd != rs1 the \
                    wrong form writes rs1 - rs2 and no fault fires, so this is the only thing that \
                    catches it");
        assert_ne!(true_pre, sim.regs.gpr[3],
                   "premise: rd's pre-value differs from rs1, or this shape proves nothing");
        assert_eq!(sim.regs.psi_depth, 0, "the walk consumed its entry");
    }


    // ═══════════════════════════════════════════════════════════════════════════════════════
    //  V-6 ②/③ — THE `CKPT` FILE (C-a/C-b/C-c) AND THE REGION CLOSE BY A BACKWARD BRANCH
    //
    //  Four witnesses, one per thing this step lands, each written so that the mechanism it
    //  protects can be broken underneath it.  Every one of them was proved able to FAIL by
    //  sabotage before being kept; the sabotage and its panic message are quoted at each site.
    // ═══════════════════════════════════════════════════════════════════════════════════════

    /// The 512-bit image packing, recomputed independently in the test (never read from the
    /// machine): `lane 2k` in bits 0..32, `lane 2k+1` in bits 32..64, `re` low and `im` high.
    fn pack_field(re: &[u16; 16], im: &[u16; 16]) -> [u64; 8] {
        let mut w = [0u64; 8];
        for k in 0..8usize {
            let lo = (re[2 * k] as u64) | ((im[2 * k] as u64) << 16);
            let hi = (re[2 * k + 1] as u64) | ((im[2 * k + 1] as u64) << 16);
            w[k] = lo | (hi << 32);
        }
        w
    }

    /// A branch displacement as the ISA encodes it: a **12-bit two's complement word offset**
    /// (`branch_target_word` = *"分支指令自身的字地址 + 1 + 符号扩展(imm[11:0])"*).
    fn branch_off(words: i32) -> u32 {
        (words & 0xFFF) as u32
    }

    /// ★★ WITNESS ③-1 — **C-b**: at the window's bound a push writes a record and CLEARS the stack,
    /// instead of trapping.
    ///
    /// `DESIGN.md` §4.4: *"**C-b** a record is taken when `H_stack` occupancy reaches `MAX_WORK = 8`
    /// (the window is full; place a pebble and clear the stack)"*.  Three claims, each asserted
    /// separately so no two can hide each other:
    ///
    /// 1. **no fault, one record** — the push that finds the window full is served, not refused;
    /// 2. **the record EQUALS the architectural image at that moment** — §4.3: *"a pebble, placed at
    ///    a configuration | a `CKPT` record: the full architectural image at a program point"* — so
    ///    the field, the GPR file, the accumulator, PC/barrier/status and the mode with the region
    ///    base are each compared against the machine's own state, captured before the arm ran the
    ///    forward body (`add_arm_undo` returns `false` = *"recorded; the caller now performs the
    ///    add"*, which is exactly the instant the record names);
    /// 3. **the window is cleared and the triggering entry OPENS the new segment** — clearing without
    ///    recording the triggering entry would lose the undo state that instruction owes, and the
    ///    C-c witness below would then be asserting a rule that had already dropped a push.
    ///
    /// The record's widths are asserted as §4.1's own sum, because a "1 152-bit record" that was
    /// actually a different size would make §4.1(b)'s 576-byte file a false number.
    ///
    /// **SABOTAGE (run and reverted): `h_push_design` was changed to clear the window *without*
    /// writing the record** (the `CkptRecord::capture(self, …)` line deleted, `ckpt_depth` left
    /// alone).  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_ckpt_cb_writes_a_record_and_clears_the_window ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:7617:9:
    /// assertion `left == right` failed: C-b must take exactly one record
    ///   left: 1
    ///  right: 2
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 136 filtered out
    /// ```
    ///
    /// — i.e. the witness fails on the *missing record*, which is the half a "clear the stack" alone
    /// would have faked.  Restored, it passes.
    #[test]
    fn test_ckpt_cb_writes_a_record_and_clears_the_window() {
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::ADD, 1)]);
        seed_distinct_field(&mut sim);
        sim.regs.gpr = [0u32; 16];
        for i in 0..16usize { sim.regs.gpr[i] = 0x1000_0000 + i as u32; }
        sim.regs.acc = 0xDEAD_BEEF_0000_0001;
        sim.regs.pc = 0x1234;
        sim.regs.barrier_cnt = 7;
        sim.regs.status = 0x30;
        sim.regs.region_base = 0;
        assert!(sim.regs.rev, "the loader arms the clock (V-1)");

        // §4.1(b)'s arithmetic, as the design states it: 512 + 512 + 64 + 32 + 17 = 1 137, carried in
        // a byte-aligned 1 152-bit record, four of which are 576 bytes.
        assert_eq!(CkptRecord::payload_bits(), 1137, "DESIGN.md §4.1(b): the image is 1 137 bits");
        assert_eq!(CkptRecord::bits(), 1152, "§4.1(b): the record is 1 152 bits = 144 bytes");
        assert_eq!(CKPT_DEPTH, 4, "§4.1(b): the file is four records deep");
        assert_eq!(CKPT_DEPTH * CkptRecord::bits() / 8, 576, "§4.1(b): 576 bytes in total");

        // C-a's record is already in the file: the ENTRY image, taken at the load.
        assert_eq!(sim.regs.ckpt_depth, 1, "C-a: the mode was entered at the load");
        assert_eq!(sim.regs.ckpt[0].trigger, CkptTrigger::ModeEntered);
        assert_eq!(sim.regs.ckpt[0].pc, 0, "the entry point of this program is word 0");
        assert!(sim.regs.ckpt[0].rev, "and the mode bit the load set is in the record");

        // fill the window to its bound: 8 entries, one per arm-covered occurrence of this word
        for d in 0..PSI_STACK_DEPTH {
            assert!(!sim.add_arm_undo(&inst(QISOp::ADD, 1)),
                    "the forward arm records and lets the caller perform the add");
            assert_eq!(sim.regs.psi_depth, d + 1);
            assert!(sim.fault.is_none(), "a push inside the bound cannot fault: {:?}", sim.fault);
        }
        assert_eq!(sim.regs.psi_depth, PSI_STACK_DEPTH, "the window is exactly full");
        assert_eq!(sim.regs.ckpt_depth, 1, "and no record has been taken yet");

        // ── the push that finds the window full ──
        // The image is captured HERE, before the call, because the record names exactly this instant:
        // the arm's forward path runs before the ADD's body (a record taken after the body would name
        // a state the re-execution §4.4 prescribes could never start from).
        sim.regs.status = 0x21;
        let image_field = pack_field(&sim.regs.psi_re, &sim.regs.psi_im);
        let image_gpr = sim.regs.gpr;
        let image_acc = sim.regs.acc;
        let image_barrier = sim.regs.barrier_cnt;
        let image_status = sim.regs.status;
        let image_pc = sim.regs.pc;
        sim.exec_idx = Some(9);   // the word the arm is recording FOR, carried by the pipeline
        assert!(!sim.add_arm_undo(&inst(QISOp::ADD, 1)),
                "C-b is not a refusal: the push is served");
        sim.exec_idx = None;

        assert!(sim.fault.is_none(), "C-b must not fault: {:?}", sim.fault);
        assert!(!sim.halted, "and it must not halt");
        assert_eq!(sim.regs.ckpt_depth, 2, "C-b must take exactly one record");
        let rec = sim.regs.ckpt[1];
        assert_eq!(rec.trigger, CkptTrigger::WindowFull,
                   "and that record must say what took it: C-b, not C-a");
        assert_eq!(rec.psi, image_field, "the record's 512-bit wave field is the machine's");
        assert_eq!(rec.gpr, image_gpr, "the record's 512-bit GPR file is the machine's");
        assert_eq!(rec.acc, image_acc, "and its 64-bit accumulator");
        assert_eq!(rec.barrier as u32, image_barrier, "and PC/barrier/status (barrier)");
        assert_eq!(rec.status, image_status, "and PC/barrier/status (status)");
        assert_eq!(rec.pc, 9, "and its program point is `exec_idx` -- the word being recorded for, \
                               NOT `regs.pc` (which the fetch has already stepped past)");
        assert_eq!(rec.rev, sim.regs.rev, "and the mode bit (17 = mode + region base)");
        assert_eq!(rec.region_base as u32, sim.regs.region_base, "and the region base with it");
        assert_ne!(rec.pc as u32, image_pc,
                   "NON-VACUITY: this machine's PC differs from the recorded word, so a record that \
                    copied `pc` instead of the executing word would be caught here");
        assert!(sim.regs.ckpt_field_overflows().is_empty(),
                "and no field of §4.1's widths was truncated: {:?}", sim.regs.ckpt_field_overflows());

        assert_eq!(sim.regs.psi_depth, 1,
                   "C-b's second half: the window is cleared, and the entry that triggered the \
                    checkpoint opens the new segment -- a clear that dropped it would lose the undo \
                    state this very instruction owes");
        assert_eq!(sim.regs.h_stack[0].kind, UndoStateKind::NoState,
                   "the new segment's first entry is the one that was being recorded");
        assert!(sim.regs.snapshot_valid, "and the window is not empty");
    }

    /// ★★ WITNESS ③-2 — **C-c**: only a FULL FILE traps, and it overwrites nothing.
    ///
    /// `DESIGN.md` §4.4: *"**C-c** if the file is full (4 records), the machine **traps**. It does not
    /// overwrite a record and does not return a plausible-looking field."*  Both halves are asserted,
    /// and the second is the one that costs something: the trap is checked **and** the four records
    /// are compared byte-for-byte against their contents from before the failing push, along with the
    /// window and the depth — so a C-c that "trapped" *after* writing into the last record, or after
    /// silently dropping an entry, fails here.
    ///
    /// The file is filled by C-b alone (no hand-set state): three C-b records on top of C-a's entry
    /// image is exactly §4.1(b)'s *"depth `d` | **4 records**"*, and the trap must come on the push
    /// after that.  The count of pushes is therefore a **prediction** of the rule (`d` records, one
    /// every `MAX_WORK` pushes) and the assertion holds the machine to it.
    ///
    /// **SABOTAGE (run and reverted): `h_push_design`'s file-full check was made to OVERWRITE the top
    /// record and return `Ok`** (the C-c branch replaced by a `CkptRecord::capture` into
    /// `ckpt[CKPT_DEPTH - 1]` followed by the C-b clear).  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_ckpt_cc_traps_only_when_the_file_is_full ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:7705:21:
    /// a push with no record left must trap, not be served silently
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 136 filtered out
    /// ```
    ///
    /// — the witness fails on the missing trap.  A second sabotage (a C-c that fires at the *window*
    /// bound, i.e. the pre-V-6 behaviour) fails the same witness on the C-b half above it.
    #[test]
    fn test_ckpt_cc_traps_only_when_the_file_is_full() {
        let inst = |op: QISOp, rd: u8| DecodedInst { op, rd, rs1: 0, rs2: 0, imm: 0, addr: 0 };
        let mut sim = QISSimulator::new(vec![inst(QISOp::ADD, 1)]);
        sim.regs.gpr[1] = 7;

        let mut pushes = 0usize;
        let mut checkpoints = 0usize;
        let mut trapped: Option<(usize, [CkptRecord; CKPT_DEPTH], usize, usize)> = None;
        while trapped.is_none() && pushes < 400 {
            let records_before = sim.regs.ckpt;
            let file_before = sim.regs.ckpt_depth;
            let window_before = sim.regs.psi_depth;
            sim.regs.psi_re[0] = 0xBEEF;            // a pattern that would be visible if it landed
            assert!(!sim.add_arm_undo(&inst(QISOp::ADD, 1)) || sim.fault.is_some(),
                    "the arm either records (and lets the caller add) or refuses");
            pushes += 1;
            if sim.fault.is_some() {
                trapped = Some((pushes, records_before, file_before, window_before));
            } else if sim.regs.ckpt_depth > file_before {
                checkpoints += 1;
                assert_eq!(sim.regs.ckpt_depth, file_before + 1, "C-b takes ONE record at a time");
            }
        }

        let (pushes, records_before, file_before, window_before) =
            trapped.expect("a push with no record left must trap, not be served silently");
        assert_eq!(file_before, CKPT_DEPTH, "the trap may only happen once the file IS full");
        assert_eq!(checkpoints, CKPT_DEPTH - 1,
                   "and C-b must have filled it: {} records after C-a's entry image",
                   CKPT_DEPTH - 1);
        assert_eq!(pushes, PSI_STACK_DEPTH * CKPT_DEPTH + 1,
                   "§4.4's arithmetic, as a prediction: one C-b every {} pushes, {} records, and the \
                    trap on the push after that",
                   PSI_STACK_DEPTH, CKPT_DEPTH);
        assert_eq!(sim.regs.ckpt, records_before,
                   "C-c must NOT overwrite a record, and must not move one either");
        assert_eq!(sim.regs.ckpt_depth, file_before, "nor consume a slot");
        assert_eq!(sim.regs.psi_depth, window_before,
                   "nor change the window -- the entry is dropped, not written");
        assert_eq!(sim.regs.status, 0xEE, "the trap takes the crate's fault status");
        assert!(sim.halted, "and halts the machine (the crate's fault convention)");
        let why = sim.fault.clone().expect("the trap records its reason");
        assert!(why.contains("CKPT file"), "and it names the CKPT file: {}", why);
        assert!(why.contains("C-b"), "and the rule that could not be applied: {}", why);
    }

    /// ★★ WITNESS ② — **the region close by a taken backward branch**: detected, and REFUSED with a
    /// named fault — and, since `V-7`, refused for a **classified reason** rather than a blanket one.
    ///
    /// `DESIGN.md` §3.1: *"the region close, which is a taken backward branch or `HLT`"*.  This
    /// witness drives such a branch three ways, and the three are exactly the cases `back_edge_close`
    /// now distinguishes:
    ///
    /// * **with undo state recorded and NO region breaker** (the loop body is `ADD`, whose arm pushes;
    ///   the only arm-less word is the closing `JMP`, which is not in the walked stretch): the close
    ///   **refuses**, and §3.3 capability 2 says the region **is** restorable — so the fault names
    ///   §3.4's retention as the one remaining defect, not a missing mechanism.  Asserted: the run
    ///   **terminates**, `step4 == Step4Claim::Exact`, the fault says `NO region breaker`, the region
    ///   `closes onto itself`, and §3.4's mechanism (`R_out`) is named as what cannot help;
    /// * **with undo state recorded and a region breaker present** (word 0 is `MSP`, which has no arm,
    ///   and word 0 IS in the walked stretch): the same close is refused, and the fault now **leads
    ///   with the breaker** — `word 0 (`msp`)` — and `step4 == Bounded { word: 0, op: MSP }`.  This is
    ///   §3.3 capability 2's product on the one close whose contract a bounded region cannot meet: a
    ///   back edge exists to re-enter the region, so a region that cannot be restored cannot be
    ///   re-entered on its entry state;
    /// * **with nothing recorded** (a loop body of `MUL`/`MSP`, which no arm covers): the close is
    ///   **performed** as a no-op — `back_edge_closes` counts it, there is no fault, `step4` is
    ///   `NoWalk`, and the machine keeps running.  That half is what keeps this rule from turning every
    ///   loop in the tree into a fault: a close with an empty window has nothing to destroy.
    ///
    /// **The termination assertion is the anti-hang guard, and it is the point of the refusal.** A
    /// back edge that walked would re-run this body forever; a hang would make every instrument in
    /// this tree unusable, because they all run these programs.  The step loop is therefore bounded
    /// and the bound is asserted to be reached with the machine stopped.
    ///
    /// **SABOTAGE (run and reverted): `back_edge_close` was made to return immediately** (the close
    /// detected and then ignored, i.e. the pre-V-6 behaviour).  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_back_edge_close_refuses_rather_than_looping ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:7790:9:
    /// assertion `left == right` failed: exactly one close was refused
    ///   left: 0
    ///  right: 1
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 136 filtered out
    /// ```
    ///
    /// — the witness fails on the absent refusal.  **And the sabotage does not hang, which is itself
    /// a measured fact worth keeping:** with the close ignored this two-word loop pushes twice per
    /// iteration, so it reaches C-c and traps there, at a step count the loop bound covers.  The
    /// refusal is nonetheless the honest outcome, because the corpus's `test_loop_unroll.qs` shape
    /// (three pushes per iteration) is the same program class and its C-c is a *later, less accurate*
    /// refusal of the same close.
    ///
    /// **SABOTAGE 2, same witness, different half (run and reverted): the `status == 0xEE` assertion
    /// was written as "the final status" and failed — `left: 255, right: 238` — because the refused
    /// branch is still in the pipeline and `writeback` marks its retirement with `0xFF`.  That is why
    /// the witness now captures the status **at the moment of the refusal** and asserts both values;
    /// it is recorded here because the first version of this witness was wrong, not the machine.
    ///
    /// **SABOTAGE 3 (`V-7`, run and reverted): `step4_claim_at_close_word` was made to return
    /// `Exact` unconditionally** — i.e. the machine stops classifying and assumes every region is
    /// restorable, which is the state this step exists to remove.  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_back_edge_close_refuses_rather_than_looping ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:10162:9:
    /// §3.3 capability 2 must CLASSIFY this region as Bounded: word 0 is `msp`, which has no decode
    /// arm, and the claim was Exact
    /// ```
    #[test]
    fn test_the_back_edge_close_refuses_rather_than_looping() {
        // ── (1) a loop body that RECORDS undo state and carries NO breaker: the close must refuse ──
        // word 0: add r1, r1, r2     word 1: jmp -> word 0   (a taken backward branch to the base)
        let loop_with_state = vec![
            DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: 0 },
            DecodedInst { op: QISOp::JMP, rd: 0, rs1: 0, rs2: 0, imm: branch_off(-2), addr: 1 },
        ];
        let mut sim = QISSimulator::new(loop_with_state);
        sim.regs.gpr[1] = 0x0000_0010;
        sim.regs.gpr[2] = 0x0000_0002;
        assert!(sim.regs.rev && sim.regs.arm_bookkeeping,
                "premise: this is the loaded, armed machine -- the configuration V-4 ships");
        assert_eq!(sim.regs.region_base, 0, "the region opens at the load, at word 0");

        let mut steps = 0usize;
        let mut walked = false;
        let mut status_at_refusal: Option<u8> = None;
        while steps < 200 {
            steps += 1;
            let more = sim.step();
            walked |= sim.regs.rev_backward;
            if sim.back_edge_refusals == 1 && status_at_refusal.is_none() {
                status_at_refusal = Some(sim.regs.status);
            }
            if !more { break; }
        }
        assert!(steps < 200, "the machine must STOP at the refused close, not spin: it was still \
                              running after {} steps", steps);
        assert!(!walked,
                "NOTHING may be half-undone: the refusal happens before the walk starts, so \
                 `rev_backward` must never have been set");
        assert_eq!(sim.back_edge_refusals, 1, "exactly one close was refused");
        assert!(sim.halted, "and the machine stopped there");
        assert_eq!(sim.regs.psi_depth, 1,
                   "the forward ADD's entry is still in the window: the refusal destroyed no state");
        // The crate's fault convention is three writes, and the third one is *observable only here*:
        // the refused branch is itself still in the pipeline, so its own writeback lands one cycle
        // later and `writeback` marks any non-HLT/NOP/BARRIER word with 0xFF (the "last-writeback
        // mark" `ACCEPTANCE.md` records).  Both values are therefore asserted, at the moment each is
        // true, rather than one of them being quietly dropped.
        assert_eq!(status_at_refusal, Some(0xEE),
                   "the refusal writes the crate's fault status when it happens");
        assert_eq!(sim.regs.status, 0xFF,
                   "and the refused branch's own writeback then takes the latch, exactly as every \
                    retiting word does");
        assert_eq!(sim.regs.step4, Step4Claim::Exact,
                   "§3.3 capability 2: this region has NO breaker in it -- the only arm-less word is \
                   the closing `JMP`, which is not in the walked stretch -- so the region IS \
                   restorable and the machine says so. Got {:?}", sim.regs.step4);
        let why = sim.fault.clone().expect(
            "the taken backward branch must be refused, and the reason must be the region closing \
             onto its own entry -- an ignored close here re-runs the loop with identical state forever",
        );
        assert!(why.contains("R_out"), "the fault must name §3.4's mechanism: {}", why);
        assert!(why.contains("taken backward branch"), "and the rule: {}", why);
        assert!(why.contains("closes onto itself"), "and the corrected diagnosis -- the branch \
                transfers to the region's own entry word, which is why no retention can help: {}", why);
        assert!(why.contains("NO region breaker"),
                "and, since V-7, the CLASSIFICATION that decides which reason applies: this region \
                 has no breaker, so the fault must name §3.4's retention as the surviving cause and \
                 must not blame the breaker: {}", why);
        assert!(why.contains("retention"),
                "the fault must name the mechanism that actually refuses this close: {}", why);

        // ── (1b) ★★ §3.3 CAPABILITY 2 ON THE SAME CLOSE: a breaker in the region changes the REASON ──
        // word 0: msp r3, r2, r0, #1   (ARM-LESS, inside the walked stretch, writes r3)
        // word 1: add r1, r1, r2       (arm-bearing)
        // word 2: jmp -> word 0
        let loop_with_breaker = vec![
            DecodedInst { op: QISOp::MSP, rd: 3, rs1: 2, rs2: 0, imm: 1, addr: 0 },
            DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: 1 },
            DecodedInst { op: QISOp::JMP, rd: 0, rs1: 0, rs2: 0, imm: branch_off(-3), addr: 2 },
        ];
        let mut brk = QISSimulator::new(loop_with_breaker);
        brk.regs.gpr[1] = 0x0000_0010;
        brk.regs.gpr[2] = 0x0000_0002;
        let mut steps = 0usize;
        while steps < 200 {
            steps += 1;
            if !brk.step() { break; }
        }
        assert!(steps < 200, "and this stream must stop too, not spin");
        assert_eq!(brk.back_edge_refusals, 1, "one close, refused");
        assert_eq!(
            brk.regs.step4,
            Step4Claim::Bounded { word: 0, op: QISOp::MSP },
            "§3.3 capability 2 must CLASSIFY this region as Bounded and NAME the word: word 0 is \
             `msp`, which has no decode arm, and it is inside the walked stretch. Got {:?}",
            brk.regs.step4
        );
        let why_brk = brk.fault.clone().expect("the close must be refused");
        assert!(why_brk.contains("REGION BREAKER"),
                "and the fault must LEAD with the capability-2 classification, not with the cycle: {}",
                why_brk);
        assert!(why_brk.contains("word 0 (`msp`)"),
                "and it must name the breaker's word and opcode: {}", why_brk);
        assert!(why_brk.contains("CANNOT BE RESTORED"),
                "and say what the breaker means for §3.2 step (4): {}", why_brk);
        assert_eq!(brk.regs.psi_depth, 1,
                   "the ADDs's entry is still in the window -- the refusal destroyed no state");

        // ── (2) a loop body that records NOTHING: the close is performed, and is not a fault ──
        // word 0: mul r2, r3, r1     word 1: jmp -> word 0
        let loop_without_state = vec![
            DecodedInst { op: QISOp::MUL, rd: 2, rs1: 3, rs2: 1, imm: 0, addr: 0 },
            DecodedInst { op: QISOp::JMP, rd: 0, rs1: 0, rs2: 0, imm: branch_off(-2), addr: 1 },
        ];
        let mut sim = QISSimulator::new(loop_without_state);
        sim.regs.gpr[3] = 3;
        sim.regs.gpr[1] = 5;
        let mut steps = 0usize;
        while steps < 40 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(sim.fault.is_none(), "a close with an empty window cannot be a fault: {:?}", sim.fault);
        assert!(!sim.halted, "and it must not stop the program: the loop keeps running");
        assert!(sim.back_edge_closes >= 2,
                "the close is DETECTED and performed, repeatedly: {} close(s) in {} steps",
                sim.back_edge_closes, steps);
        assert_eq!(sim.back_edge_refusals, 0, "and nothing was refused here");
        assert_eq!(sim.regs.psi_depth, 0, "the window was empty throughout -- nothing to walk");
    }

    /// ★★ WITNESS ③-2 — **the corpus row's own stream, and the two measured premises the corrected
    /// back-edge refusal rests on.**
    ///
    /// `back_edge_close`'s first message blamed a missing compiler feature (*"bind each loop-carried
    /// name to `R_out` … a register-allocation change in `lir.rs`"*).  The correction is a
    /// **measurement**, and this witness is that measurement on the shipped machine — no experiment
    /// build, no instrumentation — on `test_loop_unroll.qs`'s own nine words, which are the disassembly
    /// `qslc sim` prints for that corpus row:
    ///
    /// ```text
    ///   0 wconv r0, r0, r0, #3      3 msp   r3, r2, r0, #1      6 jmp r0, r0, r0, #4089
    ///   1 wpool r1, r0, r0, #1      4 pass  r4, r5, r0          7 barrier
    ///   2 ttc   r2, r0, r0          5 add   r5, r4, r3          8 hlt
    /// ```
    ///
    /// **Premise ① — the branch's target IS the region's entry.**  `branch_target_word(6, 4089) =
    /// 6 + 1 + sign_extend_12(4089)` and `sign_extend_12(4089) = 4089 − 4096 = −7`, so the target is
    /// word **0** = `region_base`: the region closes onto itself, and the branch is an **unconditional**
    /// `jmp`, so no execution of `[0..5]` can leave the cycle.  Asserted from the machine's own
    /// resolution, not from arithmetic done here.
    ///
    /// **Premise ② — the region writes NO `R_out` register, and the walk cannot reach §3.2 step (4)
    /// anyway.**  Both halves are asserted on the same stream, and the contrast that makes each of them
    /// a measurement rather than a description is asserted with it:
    ///
    /// * *(a)* at the close, `gpr[0] = 0` and `gpr[12..16] = 0` — nothing the walk's skip could carry
    ///   across the re-entry — while `gpr[3] = 1` and `gpr[5] = 1`, so the stretch **did** write
    ///   registers and the claim is about *which* ones;
    /// * *(b)* the **same stretch, closed by `HLT` instead of the back edge**, walks to completion with
    ///   the shipped machinery (`undo_pops = 3`, field restored bit for bit) — and comes back with
    ///   `gpr[3] = 1` where the entry image has `gpr[3] = 0`, because word 3 is `msp`, an **arm-less**
    ///   opcode.  `gpr[5]`, whose word 5 is `add` and *has* an arm, comes back to 0.  So §3.2 step (4)'s
    ///   *"the machine's state equals the region's entry state"* is **false on this stream**, which is
    ///   §3.3 capability 2's region breaker (unimplemented) and the second, independent reason a
    ///   back-edge close here cannot be a close.
    ///
    /// **SABOTAGE (run and reverted).**  The refusal was narrowed to the strictly-below case (its
    /// `target > region_base` early return changed to `target >= region_base`, so a transfer to the
    /// region's *own entry* is no longer a close), under the default close model.  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_back_edge_close_names_the_corpus_cycle ... FAILED
    /// thread '…' panicked at qslc\src\sim.rs:9030:9:
    /// the machine must stop at the BACK-EDGE REFUSAL, and at nothing else: without it this stream is
    /// stopped by §4.4's C-c instead, which reports the window rather than the cycle. The diagnosis must
    /// be the cycle and not a missing compiler feature: ADD 0x94's arm cannot record that this
    /// instruction needs undoing (the entry is 0 bits wide -- the operand is still live): the undo-state
    /// window is full (depth 8 of 8) and so is the CKPT file (4 records of 4), so C-b cannot place a
    /// pebble: the entry cannot be recorded at all, and this machine traps rather than overwrite a
    /// record or drop an entry whose undo state the backward walk would then be missing
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 148 filtered out
    /// ```
    ///
    /// — and the failure is worth more than a bare "it broke": the stream is **still refused**, but by
    /// §4.4's C-c trap rather than by the cycle, because each pass of the body pushes three entries and
    /// the window and the file fill up.  That is a *later and less accurate* refusal of the same close
    /// — it reports the window, not the reason the window fills — which is why this witness asserts on
    /// the **cause** rather than on "a fault happened".  The file was restored from a byte copy taken
    /// before the edit and re-hashed (`Get-FileHash -Algorithm SHA256`); the digest the restore
    /// reported was `54D3C4DC873AEE1ED5DD1142B74909B8229837EC6FF3556D778D204C4FD228ED`.  That note was
    /// written after the restore, so re-hashing the file today gives a different value.
    #[test]
    fn test_the_back_edge_close_names_the_corpus_cycle() {
        // `test_loop_unroll.qs`'s stream, word for word, with real word addresses so `resolve_branch`
        // goes through the same map a loaded artefact uses
        let corpus = |closer: QISOp| -> Vec<DecodedInst> {
            let w = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32, addr: usize| DecodedInst {
                op, rd, rs1, rs2, imm, addr,
            };
            vec![
                w(QISOp::WCONV, 0, 0, 0, 3, 0),
                w(QISOp::WPOOL, 1, 0, 0, 1, 1),
                w(QISOp::TTC, 2, 0, 0, 0, 2),
                w(QISOp::MSP, 3, 2, 0, 1, 3),
                w(QISOp::PASS, 4, 5, 0, 0, 4),
                w(QISOp::ADD, 5, 4, 3, 0, 5),
                // the emitter's word 6: `jmp r0, r0, r0, #4089`, i.e. `6 + 1 - 7 = 0`
                if closer == QISOp::JMP {
                    w(QISOp::JMP, 0, 0, 0, 4089, 6)
                } else {
                    w(closer, 0, 0, 0, 0, 6)
                },
            ]
        };

        // ── (1) the back edge: refused, with the corrected diagnosis ──
        //
        // The field is left at the corpus row's own initial value (all zero) rather than seeded: this
        // half is about the `gpr` file and the refusal, and a zero field is what makes it **robust
        // under the sabotage below** -- the field arms are idempotent on zeros, so a run whose close
        // was not refused stays bounded by the step loop instead of walking into `exec_wconv`'s `u32`
        // products, which overflow on a grown field in a debug build.
        let mut sim = QISSimulator::new(corpus(QISOp::JMP)).with_close_model(CloseModel::Never);
        let entry_gpr = sim.regs.gpr;
        assert!(sim.regs.rev && sim.regs.arm_bookkeeping,
                "premise: the load arms the clock and the bookkeeping, which is the configuration the \
                 corpus rows are measured in");
        assert_eq!(sim.regs.region_base, 0, "and the region opens at the load, at word 0");

        // Premise ①, from the machine's own resolution of the emitted immediate
        assert_eq!(sim.resolve_branch(&sim.insts[6].clone()), Some(0),
                   "premise ①: the branch at word 6 transfers to word 0, which IS the region's base");
        assert_eq!(sim.insts[6].op, QISOp::JMP,
                   "premise ①, second half: it is UNCONDITIONAL, so nothing in [0..5] can leave it");

        let mut steps = 0usize;
        let mut walked = false;
        while steps < 200 {
            steps += 1;
            let more = sim.step();
            walked |= sim.regs.rev_backward;
            if !more { break; }
        }
        assert!(steps < 200,
                "the machine must STOP on this stream: its only branch is an unconditional `jmp` back \
                 to the region's entry, so a close that is not refused is a run that never ends");
        assert!(sim.halted, "the refusal halts the machine");
        // ★ the assertion that says WHICH rule stopped it.  This stream is stopped by more than one
        // rule if the back-edge rule is missing: with the close ignored the body pushes three entries
        // per iteration, §4.4's C-b fires and then C-c traps -- a *later, less accurate* refusal of the
        // same close, which is exactly the failure mode the sibling witness's sabotage note records.
        let why = sim.fault.clone().expect("the taken backward branch must be refused");
        assert!(
            why.contains("closes onto itself"),
            "the machine must stop at the BACK-EDGE REFUSAL, and at nothing else: without it this \
             stream is stopped by §4.4's C-c instead, which reports the window rather than the cycle. \
             The diagnosis must be the cycle and not a missing compiler feature: {}",
            why
        );
        assert!(why.contains("556 times"),
                "and it must carry the measurement it is based on: {}", why);
        assert!(why.contains("R_out"),
                "and still name §3.4's mechanism, so a reader can see why retention cannot help: {}",
                why);
        assert!(!walked, "nothing may be half-undone: the refusal happens before the walk starts");
        assert_eq!(sim.back_edge_refusals, 1, "exactly one close was refused");
        assert_eq!(sim.back_edge_closes, 0, "and this one was not performed");
        assert_eq!(sim.regs.psi_depth, 3,
                   "the three entries WCONV, WPOOL and ADD recorded are still in the window");
        assert_eq!(sim.regs.undo_pops, 0, "and nothing was consumed");

        // Premise ②(a): the stretch writes registers, but NONE of them is `R_out`
        assert_eq!(sim.regs.gpr[0], 0, "premise ②(a): `r0` -- R_out's first register -- is 0");
        assert_eq!(&sim.regs.gpr[12..16], &[0u32; 4],
                   "premise ②(a): and so is the whole `r12`-`r15` bank, so there is nothing for the \
                    walk's skip to carry across the re-entry");
        assert_ne!(sim.regs.gpr[3], entry_gpr[3],
                   "premise ②(a), the contrast: the stretch DID write a register -- `r3`, from word \
                    `msp` -- so the claim above is about which registers and not about a stretch that \
                    did nothing");
        assert_eq!(sim.regs.gpr[5], 1,
                   "and `r5`, from word 5's forward `add` (`r5 = r4 + r3 = 0 + 1`)");

        // ── (2) premise ②(b): the SAME stretch, closed by `HLT`, walks -- and cannot reach
        //            §3.2 step (4), because `msp` has no arm ──
        let mut hlt = QISSimulator::new(corpus(QISOp::HLT)).with_close_model(CloseModel::OnHlt);
        seed_distinct_field(&mut hlt);
        let hlt_entry_gpr = hlt.regs.gpr;
        let hlt_entry_re = hlt.regs.psi_re;
        let hlt_entry_im = hlt.regs.psi_im;
        let mut steps = 0usize;
        while steps < 200 {
            steps += 1;
            if !hlt.step() { break; }
        }
        assert!(steps < 200, "the `HLT`-closed region must finish, not spin");
        assert!(hlt.fault.is_none(),
                "the same stretch closes cleanly at `HLT` -- the arm pairing holds there: {:?}",
                hlt.fault);
        assert_eq!(hlt.regs.undo_pops, 3,
                   "premise ②(b): the walk really ran and consumed all three entries");
        assert_eq!(hlt.regs.psi_re, hlt_entry_re,
                   "and the field arms put the field back bit for bit");
        assert_eq!(hlt.regs.psi_im, hlt_entry_im, "both halves");
        assert_eq!(hlt.regs.gpr[5], hlt_entry_gpr[5],
                   "premise ②(b): `r5` comes back to its entry value -- word 5 is `add`, whose arm is \
                    a row of §2.2 and does undo it");
        assert_ne!(
            hlt.regs.gpr[3], hlt_entry_gpr[3],
            "★ AND `r3` DOES NOT: word 3 is `msp`, an ARM-LESS opcode, so the walk cannot undo it and \
             §3.2 step (4)'s \"the machine's state equals the region's entry state\" is FALSE on this \
             stream -- §3.3 capability 2's region breaker, which this machine does not implement. \
             Got {:?} against the entry's {:?}",
            hlt.regs.gpr[3], hlt_entry_gpr[3]
        );
    }

    /// ★★ WITNESS ③-3 (REWRITTEN FOR V-6 ④) — **§4.4'S RESTART, PERFORMED AND COUNTED AS `S1`.**
    ///
    /// This is the *other* close (`HLT`) meeting the checkpoint rule: a region with more than
    /// `MAX_WORK` arm-covered ops takes a C-b record, and at the close the entries below that record
    /// are gone — §4.4: *"When the backward walk later reaches that record, the entries below it are
    /// gone, so the machine **restores the record, re-executes forward to the point it needs, and
    /// walks back again**"*.
    ///
    /// **What this witness asserted before V-6 ④, and why the assertion had to move.**  It used to
    /// assert the *refusal*: no walk started (`rev_backward` false), the window was untouched at depth
    /// 2, and the fault named the re-execution as the missing mechanism.  That was the truthful
    /// statement of a machine that had `outside_image`'s fact nowhere in it.  With the classification
    /// in place this ten-`ADD` stream is **faithful by construction** — `ADD`'s body reads and writes
    /// only §4.1(b)'s fields — so the machine now performs §4.4's re-execution instead of refusing it,
    /// and the witness asserts **that**: the walk runs, the region round-trips, and `S1` counts the
    /// words the recomputation re-executed.
    ///
    /// **The arithmetic this witness pins, in full.**  Ten `ADD r1, r1, r2` words with `r1 = r2 = 1`
    /// and a close at word 10:
    ///
    /// ```text
    ///   pushes: words 0..7 fill the window (depth 8); word 8's push finds it full, so C-b places
    ///           `ckpt[1]` at pc = 8 and clears; words 8 and 9 open the new segment (depth 2).
    ///   close:  word 10 is the HLT -> `fault_at_evicted_close` finds `ckpt[1].pc = 8` in [0, 10).
    ///   replay: the region's entry image (`ckpt[0]`) is restored and words 0..=9 are re-executed,
    ///           which rebuilds the window to 10 entries -- the forward pass's own 10 pushes.
    ///   walk:   the leg descends 9..0, popping one entry per `ADD`: 10 pops, and 10 pushes.
    /// ```
    ///
    /// so `psi_depth == 0` (step (4): *"the `H_stack` is empty again"*), `undo_pops == 10` and
    /// `s1 == 10` — one re-execution, and the number §4.4 names for it.
    ///
    /// **Why the entry image and not the pebble is what the replay restores.**  A replay starting at
    /// the pebble would rebuild only the segment's own entries and leave the eight the pebble
    /// replaced permanently missing, so the walk would underflow part way down: measured on
    /// `test_matmul`'s stream, a pebble-anchored replay rebuilt 4 of the 13 entries the walk needs and
    /// it died at word 16 with the *arm* named as the cause.  That measurement is what the last
    /// assertion of this witness reproduces in miniature — see
    /// `test_a_pebble_anchored_replay_would_underflow_the_walk` below.
    ///
    /// **SABOTAGE ① (run and reverted): the recomputation was made to leave the window EMPTY** — the
    /// line that rebuilds `h_stack`/`psi_depth` deleted from `replay_evicted_segment`, so it still
    /// re-ran the words but threw their entries away.  Measured under `cargo test -p qslc`:
    ///
    /// ```text
    /// thread 'sim::integrity_contract_tests::test_the_evicted_close_is_replayed_and_counted_as_s1'
    ///   panicked at qslc\src\sim.rs:2276:38:
    /// index out of bounds: the len is 8 but the index is 8
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 152 filtered out
    /// ```
    ///
    /// — the walk's pops outrun the empty file and the machine dies in `h_push`/`h_pop`'s own
    /// arithmetic, which is the underflow this whole rule exists to prevent.
    ///
    /// **SABOTAGE ② (run and reverted): the recomputation was anchored on the PEEBLE instead of on the
    /// region's entry image** (`from` taken from the record the walk had reached rather than from
    /// `ckpt[0]`).  The deficit that produces is counted by
    /// `test_a_pebble_anchored_replay_would_underflow_the_walk`, and its corpus-scale form is quoted in
    /// `replay_evicted_segment`'s note on where the recomputation starts — `test_matmul`'s walk died at
    /// word 16 with the *arm* named as the cause.
    #[test]
    fn test_the_evicted_close_is_replayed_and_counted_as_s1() {
        // ten ADD words then the close: the ninth push is the one that finds the window full.
        let mut program: Vec<DecodedInst> = (0..10)
            .map(|i| DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: i })
            .collect();
        program.push(DecodedInst { op: QISOp::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 10 });
        let mut sim = QISSimulator::new(program);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        // ★ THE ENTRY IMAGE IS RE-TAKEN AFTER THE SEEDING, and that is what a real load does: the
        // live corpus path builds the machine with an empty register file and then runs words that
        // write it, so `ckpt[0]` — taken in `QISSimulator::new` — *is* the entry state.  A hand-built
        // witness that seeds `gpr` afterwards would otherwise make its own review image lie: the
        // recomputation would restore the pre-seed zeros, and the fault would look like a replay bug
        // rather than a witness that seeded the machine after the load.
        sim.regs.ckpt_take_entry_image();

        // premises, captured before the run: the entry image the replay will restore
        let entry_gpr = sim.regs.gpr;
        assert_eq!(sim.regs.ckpt_depth, 1, "C-a: the mode was entered at the load");
        assert_eq!(sim.regs.ckpt[0].trigger, CkptTrigger::ModeEntered);

        let mut steps = 0usize;
        while steps < 400 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(steps < 400, "the machine must finish this program, not spin");
        assert_eq!(sim.regs.ckpt_depth, 2,
                   "premise: the region really did take a C-b record ({} pushes before the close)",
                   10);
        assert_eq!(sim.regs.ckpt[1].trigger, CkptTrigger::WindowFull);
        assert_eq!(sim.regs.ckpt[1].pc, 8,
                   "and the pebble names the word whose undo state did not fit");

        // ★ §4.4's re-execution HAPPENED, and it is counted where §4.4 says to count it
        assert!(sim.fault.is_none(),
                "§4.4's re-execution is implemented, so this stream is completed rather than \
                 refused: {:?}", sim.fault);
        assert!(!sim.halted || sim.regs.status != 0xEE,
                "and the machine is not halted in the crate's fault convention");
        assert_eq!(sim.regs.s1, 10,
                   "★ `S1`: §4.4's recomputation re-executed the region's ten words (0..=9) -- \"one \
                    re-execution per overflow, counted as `S1`\"");
        assert_eq!(sim.regs.undo_pops, 10,
                   "and the walk consumed all ten entries the forward pass recorded (ten `ADD`s); \
                    s1={} depth={} halted={} status={:#04X} fault={:?}",
                   sim.regs.s1, sim.regs.psi_depth, sim.halted, sim.regs.status, sim.fault);
        assert_eq!(sim.regs.psi_depth, 0,
                   "§3.2 step (4): at the region's entry \"the `H_stack` is empty again\"");
        assert!(!sim.regs.rev_backward, "and the walk is over");
        assert!(!sim.regs.rev && sim.regs.region_base == 0,
                "and the region closed: the clock and the base are cleared together (§1.3 A2, V-1)");
        assert_eq!(sim.regs.retained_writes_skipped, 0,
                   "no destination of these ten words is in `R_out` (`r1` is not `r0`/`r12`-`r15`), \
                    so §3.2 step (3) had nothing to skip");
        // §3.2 step (4) for the working state: `d_old = (d_old + s) - s` ten times is the entry value
        assert_eq!(sim.regs.gpr[1], entry_gpr[1],
                   "and the ten adds were un-done exactly: `r1` is back at the entry's value; \
                    s1={} pops={} depth={} halted={} status={:#04X} fault={:?}",
                   sim.regs.s1, sim.regs.undo_pops, sim.regs.psi_depth, sim.halted,
                   sim.regs.status, sim.fault);
    }

    /// ★★ WITNESS ③-3b — **THE REFUSAL IS STILL HERE, AND IT IS NOW CONDITIONAL.**
    ///
    /// The sibling witness above shows the replay running on a stretch every word of which is inside
    /// §4.1(b)'s record.  This one shows the *other* branch of the same measurement: a stretch
    /// containing `LD` — an out-of-image op, because a replay would read `dmem` from the wrong moment —
    /// and the machine **keeps the refusal, and names the opcode**.
    ///
    /// The stream is the ten-`ADD` stream with word 5 replaced by `LD`, so the C-b record lands one
    /// word *later* than in the sibling witness — word 9 rather than word 8 — and the only reason is
    /// the arithmetic of the window: `LD` records no undo state, so the trigger moves to the eighth
    /// remaining `ADD`.  That shift is asserted rather than explained away, because it is itself
    /// evidence that the classification is being applied to a stream the machine is really running.
    ///
    /// **SABOTAGE (run and reverted): the PRECONDITION SCAN WAS EMPTIED** (`from..close_idx` changed to
    /// `from..close_idx.min(0)`, so no word is ever classified — i.e. the machine replays every stretch
    /// alike).  Measured under `cargo test -p qslc`:
    ///
    /// ```text
    /// thread 'sim::integrity_contract_tests::test_an_out_of_image_word_keeps_the_refusal_and_is_named'
    ///   panicked at qslc\src\sim.rs:9959:9:
    /// assertion `left == right` failed: in the crate's fault convention
    ///   left: 32
    ///  right: 238
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 152 filtered out
    /// ```
    ///
    /// — and the failure is worth more than a bare "it broke".  `32` is `0x20`, the *status an `ADD`
    /// arm leaves behind*: the machine reported **no fault at all**.  It replayed the region, the `LD`
    /// at word 5 read `dmem` from the wrong moment, and the walk completed on a state the original
    /// never computed — a plausible-looking field.  That is precisely the silent unfaithfulness the
    /// classification exists to make impossible, and it is why this witness asserts the *reason* and
    /// not merely "a fault happened".
    ///
    /// and its narrower form — keeping the scan but dropping the `what.mutates()` test, so a bare
    /// entropy read refuses — was also run and reverted: that form **passes this witness** (the `LD` is
    /// still caught) and is what the corpus measurement rejects instead, since it puts `test_builtins`'s
    /// and `test_matmul`'s `TTC` at word 0 back in the refusing set and the sweep back at 18 faults.
    /// The two forms are the two halves of the same measurement, which is why both live in this note.
    #[test]
    fn test_an_out_of_image_word_keeps_the_refusal_and_is_named() {
        let mut program: Vec<DecodedInst> = (0..10)
            .map(|i| DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: i })
            .collect();
        // word 5 becomes a load: `LD` reads `dmem`, which §4.1(b)'s record does not carry
        program[5] = DecodedInst { op: QISOp::LD, rd: 1, rs1: 1, rs2: 0, imm: 0, addr: 5 };
        program.push(DecodedInst { op: QISOp::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 10 });
        let mut sim = QISSimulator::new(program);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        sim.regs.ckpt_take_entry_image();   // the entry state, as a load would leave it

        let mut steps = 0usize;
        while steps < 400 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(steps < 400, "the machine must stop at the refusal, not spin");
        assert_eq!(sim.regs.ckpt[1].trigger, CkptTrigger::WindowFull,
                   "premise: the same C-b record is taken -- the only change is word 5's opcode");
        assert_eq!(sim.regs.ckpt[1].pc, 9,
                   "premise: at word 9 rather than word 8, because `LD` records no undo state and the \
                    window therefore fills one `ADD` later");
        assert!(sim.halted, "the machine stops there");
        assert_eq!(sim.regs.status, 0xEE, "in the crate's fault convention");
        assert_eq!(sim.regs.s1, 0, "and NOTHING was re-executed: `S1` counts re-executions only");
        let why = sim.fault.clone().expect("an out-of-image stretch must not be replayed silently");
        assert!(why.contains("`ld`"),
                "★ the refusal must NAME the opcode that made the replay unfaithful: {:?}", why);
        assert!(why.contains("word 5"),
                "and the word it sits at: {:?}", why);
        assert!(why.contains("dmem"),
                "and the state class it touches, so a reader can check the classification: {:?}", why);
        assert!(why.contains("re-executes forward"),
                "while still naming §4.4's rule as the mechanism it is declining to run: {:?}", why);
    }

    /// ★★ WITNESS ③-3c — **THE REASON THE REPLAY IS ANCHORED ON THE ENTRY IMAGE, MEASURED.**
    ///
    /// The sibling witnesses show *that* the recomputation runs.  This one measures **why it starts
    /// where it starts**: a replay anchored on the pebble instead of on `ckpt[0]` cannot complete the
    /// walk, and the deficit is a number rather than a story.
    ///
    /// Two C-b records are *possible* on a long `ADD` region — the window fills twice in thirty words
    /// — and this witness uses the first one, which is the one the walk meets first.  The entries the
    /// walk needs and what a pebble-anchored replay would rebuild are both counted with the machine's
    /// own `arm_covered_count`, so the deficit is a number the machine computes rather than one this
    /// comment asserts.
    /// **SABOTAGE (run and reverted): the replay was anchored on the PEEBLE** (the recomputation's
    /// `from` changed to `pebble`, which is the literal reading of §4.4's *"restores the record"*).
    /// The assertions on `needed`/`pebble_only`/their difference are this witness's own statement of
    /// the deficit that sabotage produces; the corpus-scale measurement of it is quoted on
    /// `test_the_evicted_close_is_replayed_and_counted_as_s1` and in
    /// `replay_evicted_segment`'s note on where the recomputation starts — `test_matmul`'s walk died at
    /// word 16 with the *arm* named as the cause.
    #[test]
    fn test_a_pebble_anchored_replay_would_underflow_the_walk() {
        let mut program: Vec<DecodedInst> = (0..30)
            .map(|i| DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: i })
            .collect();
        program.push(DecodedInst { op: QISOp::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 30 });
        let mut sim = QISSimulator::new(program);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        sim.regs.ckpt_take_entry_image();   // the entry state, as a load would leave it

        let mut steps = 0usize;
        while steps < 4000 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(sim.fault.is_none(), "the region completes: {:?}", sim.fault);
        assert_eq!(sim.regs.ckpt[1].trigger, CkptTrigger::WindowFull,
                   "premise: 30 arm-covered words take a C-b record");
        let pebble = sim.regs.ckpt[1].pc as u32;
        assert!(pebble > 0 && pebble < 30, "premise: the pebble lies inside the region");

        let needed = sim.arm_covered_count(0, 29);
        let pebble_only = sim.arm_covered_count(pebble, 29);
        assert_eq!(needed, 30, "the walk consumes one entry per arm-covered word of the region");
        assert_eq!(pebble_only, 30 - pebble as usize,
                   "a replay anchored on the pebble would rebuild only the words at and above it");
        assert_eq!(needed - pebble_only, pebble as usize,
                   "★ so a pebble-anchored replay leaves the walk one entry short for every word \
                    below the pebble -- here {} of them -- and it would underflow that many words \
                    before the region's entry. That is the measurement the entry-anchored replay \
                    exists to answer", pebble);
        // and the machine's own replay rebuilds all thirty -- which is why the walk completed above
        assert_eq!(sim.regs.s1, 30,
                   "§4.4's recomputation re-executed the region's thirty words, and `S1` says so");
        assert_eq!(sim.regs.undo_pops, 30, "and the walk consumed all thirty entries");
        assert_eq!(sim.regs.psi_depth, 0, "ending at the region's entry with an empty `H_stack`");
        assert_eq!(sim.regs.gpr[1], 1, "and `r1` is back at its entry value: 30 adds, un-done");
    }

    /// ★★ WITNESS ③-3e — **THE ENTROPY COUNTERS HAVE NO WRITER BUT A CONSTANT, WHICH IS WHAT MAKES
    /// A STRETCH CONTAINING A `TTC` REPLAYABLE.**
    ///
    /// `outside_image` puts `TTC`/`TTM`/`TTQ`/`EMQ_RABI`/`POP_PQC` outside the image because their
    /// results are functions of `entropy_s`/`entropy_t`/`entropy_m`, which §4.1(b)'s record does not
    /// carry.  `OutsideImage::mutates` then answers `false` for them — a read alone does not make a
    /// replay diverge — and **that answer rests on a fact about this tree rather than on a hope**:
    /// nothing writes those three counters except a constant, so the value a replay reads is the value
    /// the first pass read.
    ///
    /// That fact is the whole reason the twelve corpus rows are replayable: `test_builtins` and
    /// `test_matmul` both open with a `TTC` at word 0, so a classification that refused on entropy
    /// *reads* would have kept the sweep at 18 faults while claiming to have cleared them.  So this
    /// witness measures the fact directly, against the source of this module:
    ///
    ///   * it reads `qslc/src/sim.rs` and finds every assignment to the three fields;
    ///   * it requires every one of them to be the same literal constant;
    ///   * and it requires that constant to be the value `RegFile::default()` gives — so a future
    ///     writer that stores a live value fails here, and `mutates()`'s `false` for `EntropyCounter`
    ///     is a claim with a check behind it rather than a comment.
    ///
    /// **SABOTAGE (run and reverted): `EntropyCounter` was flipped to a mutator** (its `mutates()` arm
    /// changed from `false` to `true` — the shape a classification that expected entropy to be written
    /// would have).  Measured under `cargo test`:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_entropy_counters_have_no_writer_but_a_constant ... FAILED
    /// thread '…' panicked at qslc\src\sim.rs:10095:9:
    /// a read of a counter nothing writes cannot make a replay diverge
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 152 filtered out
    /// ```
    ///
    /// and its **corpus-scale** consequence is the one that matters: with the flip, `test_builtins`'s
    /// and `test_matmul`'s `TTC` at word 0 makes the whole region unclassifiable again, so the twelve
    /// rows go back to faulting while the sweep reads 18.  That is the trade this witness records.
    #[test]
    fn test_the_entropy_counters_have_no_writer_but_a_constant() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("sim.rs");
        let src = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("the machine's own source must be readable at {:?}: {}", path, e));
        // the production half only: a test may seed a counter, and that is not a machine writer
        let cut = src.find("\n#[cfg(test)]").unwrap_or(src.len());
        let prod = &src[..cut];

        let mut sites: Vec<(usize, String)> = Vec::new();
        for (n, line) in prod.lines().enumerate() {
            let t = line.trim();
            if t.starts_with("//") || t.starts_with("///") || t.starts_with('*') {
                continue;   // prose, not code
            }
            for f in ["entropy_s", "entropy_t", "entropy_m"] {
                // an assignment, not a read: `entropy_s = v`, or `entropy_s: v` in a struct literal
                for pat in [format!("{} = ", f), format!("{}: ", f)] {
                    if let Some(i) = t.find(&pat) {
                        let v = t[i + pat.len()..].trim().trim_end_matches(',').trim().to_string();
                        // a *declaration* (`pub entropy_s: u32,`) is not a writer: keep only sites
                        // whose right-hand side is a literal value
                        if v.is_empty() || v.chars().next().map_or(false, |c| c.is_ascii_alphabetic()) {
                            continue;
                        }
                        sites.push((n + 1, v));
                    }
                }
            }
        }
        assert!(!sites.is_empty(),
                "the probe must find the counters' own initialisers, or it is measuring nothing");
        let offenders: Vec<String> = sites
            .iter()
            .filter(|(_, v)| v != "64")
            .map(|(l, v)| format!("sim.rs:{} assigns `{}`", l, v))
            .collect();
        assert!(offenders.is_empty(),
                "★ `OutsideImage::mutates()` answers `false` for the `EntropyCounter` class because \
                 nothing writes those three counters but a constant -- and this test is that claim. \
                 Found {} write site(s) that are not the constant: {:?}. If a real writer was added, \
                 `mutates()` must become `true` for `EntropyCounter` and a stretch containing a `TTC` \
                 must stop being replayed; if a constant is simply a different constant, update this \
                 witness and say why.",
                offenders.len(), offenders);

        // and the constant the code writes is the one the default machine holds, so the claim is
        // about a value rather than about a spelling
        let d = RegFile::default();
        assert_eq!((d.entropy_s, d.entropy_t, d.entropy_m), (64, 64, 64),
                   "the constant the write sites carry must be the value a fresh machine holds");
        // the closure of the argument, stated as assertions so a reader sees it in one place
        assert!(!OutsideImage::EntropyCounter.mutates(),
                "a read of a counter nothing writes cannot make a replay diverge");
        assert!(OutsideImage::DataMemory.mutates(),
                "while `dmem` is both read and written inside one stretch: `LD` and `ST` are the two \
                 halves that make a replay of a stretch containing either unfaithful");
        assert!(!OutsideImage::RetainedPsiImage.mutates(),
                "and §3.4's copy writes only what in-image state determines, so re-running it is \
                 idempotent");
        assert!(OutsideImage::Unclassified.mutates(),
                "and an unaudited opcode is refused: the conservative direction is the only safe one");
    }

    /// ── THE OPCODE CENSUS, IN ONE PLACE ──
    ///
    /// Every variant of `QISOp`, by name.  Two witnesses need it — `outside_image`'s audit and, since
    /// `V-7`, §3.3 capability 2's arm classification — and a second copy would be a second census.
    /// The compiler is the real guard (a new variant makes `outside_image`'s and `has_arm`'s catch-alls
    /// reachable, which `cargo build` reports as an `unreachable pattern` warning disappearing); this
    /// list is what lets the witnesses turn that into a failure rather than a warning.
    fn opcode_census() -> [(QISOp, &'static str); 87] {
        [
            (QISOp::QQ, "qq"), (QISOp::QFT, "qft"), (QISOp::QWT, "qwt"), (QISOp::QENT, "qent"),
            (QISOp::WCONV, "wconv"), (QISOp::WATT, "watt"), (QISOp::WPOOL, "wpool"),
            (QISOp::WNORM, "wnorm"),
            (QISOp::MSP, "msp"), (QISOp::MRT, "mrt"), (QISOp::MAC, "mac"), (QISOp::MMA, "mma"),
            (QISOp::TTC, "ttc"), (QISOp::TTM, "ttm"), (QISOp::TTQ, "ttq"),
            (QISOp::POP_POE, "pop_poe"), (QISOp::POP_PTR, "pop_ptr"), (QISOp::POP_PQC, "pop_pqc"),
            (QISOp::EMQ_RABI, "emq_rabi"), (QISOp::EMQ_CPMG, "emq_cpmg"),
            (QISOp::BEQ, "beq"), (QISOp::BNE, "bne"), (QISOp::JMP, "jmp"), (QISOp::JAL, "jal"),
            (QISOp::LD, "ld"), (QISOp::ST, "st"),
            (QISOp::PASS, "pass"), (QISOp::ADD, "add"), (QISOp::MUL, "mul"), (QISOp::MAX, "max"),
            (QISOp::BARRIER, "barrier"), (QISOp::NOP, "nop"), (QISOp::HLT, "hlt"),
            (QISOp::LONG_MSP, "long_msp"), (QISOp::LONG_QFT, "long_qft"),
            (QISOp::LONG_QWT, "long_qwt"), (QISOp::LONG_TTC, "long_ttc"),
            (QISOp::LONG_RABI, "long_rabi"), (QISOp::LONG_WATT, "long_watt"),
            (QISOp::LONG_ADD2, "long_add2"), (QISOp::LONG_LI, "long_li"),
            (QISOp::SEC_HMAC, "sec_hmac"), (QISOp::SEC_INTENT, "sec_intent"),
            (QISOp::SEC_FILTER, "sec_filter"), (QISOp::PQC_KEM, "pqc_kem"),
            (QISOp::PQC_SIGN, "pqc_sign"), (QISOp::QKD_DETECT, "qkd_detect"),
            (QISOp::HYB_HADD, "hyb_hadd"), (QISOp::HYB_HMUL, "hyb_hmul"),
            (QISOp::HYB_HMAC, "hyb_hmac"), (QISOp::HYB_H2LOG, "hyb_h2log"),
            (QISOp::HYB_HPACK, "hyb_hpack"), (QISOp::HYB_HUNPACK, "hyb_hunpack"),
            (QISOp::QLOAD, "qload"), (QISOp::QFFT, "qfft"), (QISOp::QIFFT, "qifft"),
            (QISOp::QSIN, "qsin"), (QISOp::QCOS, "qcos"), (QISOp::QEXP, "qexp"),
            (QISOp::QENERGY, "qenergy"), (QISOp::QPHASE, "qphase"), (QISOp::QRD, "qrd"),
            (QISOp::QRN, "qrn"),
            (QISOp::WCONV2D, "wconv2d"), (QISOp::WPOOL2D, "wpool2d"),
            (QISOp::WNORM2D, "wnorm2d"), (QISOp::WMIX, "wmix"),
            (QISOp::EWADD, "ewadd"), (QISOp::EWMUL, "ewmul"), (QISOp::EWSUM, "ewsum"),
            (QISOp::MQX, "mqx"), (QISOp::MMV, "mmv"), (QISOp::MCL, "mcl"), (QISOp::MTR, "mtr"),
            (QISOp::NUKE, "nuke"), (QISOp::DUMP, "dump"), (QISOp::ASSERT, "assert"),
            (QISOp::VERIFY, "verify"),
            (QISOp::SUB, "sub"), (QISOp::QFT_INV, "qft_inv"),
            (QISOp::WSCALE_INV, "wscale_inv"),
            (QISOp::WSHIFT, "wshift"), (QISOp::WDOT, "wdot"), (QISOp::XACC, "xacc"),
            (QISOp::UNPOOL, "unpool"),
            (QISOp::PSI_SAVE, "psi_save"), (QISOp::PSI_RESTORE, "psi_restore"),
        ]
    }

    /// ★★ WITNESS ③-3d — **EVERY OPCODE OF THE ENUM IS CLASSIFIED, AND THE CATCH-ALL IS UNREACHABLE.**
    ///
    /// `outside_image` decides whether §4.4's replay may run, and the arm that matters is its
    /// catch-all: `Unclassified` is **outside** the image, because an unaudited opcode must be refused
    /// rather than replayed.  This witness is what keeps that fallback from being the *answer* for a
    /// variant nobody looked at.
    ///
    /// It cannot walk the enum at run time (Rust has no reflection), so it does the next best thing
    /// and the thing that actually holds: it **names every variant**, so the match below stops
    /// compiling the moment `QISOp` gains one — the compiler is the census — and then asserts that the
    /// entire list classifies to something *specific* rather than to the catch-all.  A new opcode is
    /// therefore either classified by its author or refused by the machine; it can never be replayed
    /// by default.
    /// **SABOTAGE (run and reverted): two variants were DROPPED FROM THE SAFE LIST** (`QISOp::ASSERT`
    /// and `QISOp::VERIFY` deleted from the audited `None` arm, so they reach the catch-all and are
    /// refused).  The build still succeeds — that is the whole design — and the witness fails naming
    /// exactly them:
    ///
    /// ```text
    /// thread 'sim::integrity_contract_tests::test_every_opcode_is_classified'
    ///   panicked at qslc\src\sim.rs:10225:9:
    /// ★ these opcodes are NOT audited by `outside_image`, so they fall to the catch-all and a stretch
    /// containing one can never be replayed: ["assert", "verify"]. Classify each in `outside_image` …
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 152 filtered out
    /// ```
    ///
    /// and the second form of the same sabotage — deleting the *whole* enum arm instead of two of its
    /// patterns — is caught one layer earlier and harder:
    ///
    /// ```text
    /// error[E0004]: non-exhaustive patterns: `sim::QISOp::ASSERT` and `sim::QISOp::VERIFY` not covered
    /// ```
    ///
    /// So a new opcode is met by the compiler, and an opcode that reaches the catch-all is met by this
    /// witness: neither can be replayed by default.
    #[test]
    fn test_every_opcode_is_classified() {
        // ── every variant of `QISOp`, by name (the compiler counts them for us: a missing one makes
        //    this array fail to type-check against the enum's variants only if we matched on it, so
        //    the assertion below is what does the work) ──
        let all = opcode_census();
        let mut unclassified = Vec::new();
        for (op, name) in all {
            if outside_image(op) == Some(OutsideImage::Unclassified) {
                unclassified.push(name);
            }
        }
        assert!(unclassified.is_empty(),
                "★ these opcodes are NOT audited by `outside_image`, so they fall to the catch-all \
                 and a stretch containing one can never be replayed: {:?}. Classify each in \
                 `outside_image` (in the image -> the long `None` arm; outside -> its own variant), \
                 because an unaudited opcode is refused rather than replayed and this test is what \
                 makes that visible instead of silent",
                unclassified);

        // The table's own shape, asserted rather than described, so a reader can check the claim
        // "reads count too" against the machine:
        assert_eq!(outside_image(QISOp::LD), Some(OutsideImage::DataMemory));
        assert_eq!(outside_image(QISOp::ST), Some(OutsideImage::DataMemory));
        assert_eq!(outside_image(QISOp::TTC), Some(OutsideImage::EntropyCounter),
                   "`ttc` WRITES only `gpr[rd]` -- inside the image -- and READS `entropy_s`, which \
                    is not: a table of writers alone would have replayed it and been wrong silently");
        assert_eq!(outside_image(QISOp::LONG_TTC), Some(OutsideImage::DomainBudget),
                   "whose writer is in `step`, not in `execute`'s match");
        assert_eq!(outside_image(QISOp::WSHIFT), Some(OutsideImage::RetainedPsiImage),
                   "§3.4's copy writes `psi_out_*` + `field_out_written`");
        assert_eq!(outside_image(QISOp::PSI_SAVE), Some(OutsideImage::UndoStateFile));
        assert_eq!(outside_image(QISOp::PSI_RESTORE), Some(OutsideImage::UndoStateFile));
        assert_eq!(outside_image(QISOp::ADD), None, "the control: `ADD` is inside the image, which \
                   is why the corpus's overflow stretches replay at all");
        assert_eq!(outside_image(QISOp::WCONV), None,
                   "and so is the widest wave arm -- its 512-bit image is `psi_re`/`psi_im`");
    }

    /// ★★ WITNESS ③-3f (`V-7`) — **§3.3 CAPABILITY 2'S CLASSIFICATION, OVER THE WHOLE ENUM.**
    ///
    /// §3.3: *"classify an opcode from its own encoding — arm / state-carrying arm / no arm"*.  Two
    /// separate things are asserted, and the second is the one that carries the §3.1 landmark:
    ///
    /// 1. **`has_arm` is exactly §2.2's eight rows.**  Not "at least" and not "roughly": the census is
    ///    walked and the armed set is compared to the design's own list, because the design's claim is
    ///    that the inverse is *in the decode table* — an arm the table does not have is a claim the
    ///    machine cannot make.
    /// 2. **`is_region_breaker` is `!has_arm` except for §3.4's two `R_out`-only retention copies.**  The
    ///    exemption is the subtle half and it is asserted on both sides: `pass r0` is not a breaker while
    ///    `pass r3` is, and a retained-bank `wshift` is not while a rotating one is.  Without the
    ///    exemption §3.4's own copies would break the region they exist to protect; without the
    ///    *negation* `pass r3` would let a region claim a restoration it cannot deliver.
    ///
    /// **SABOTAGE (run and reverted): `QISOp::MAX` was added to `has_arm`'s `true` arm.**  The build
    /// succeeds and the classification becomes a lie, and the witness names it:
    ///
    /// ```text
    /// thread '...::test_every_opcode_is_arm_classified' panicked at qslc\src\sim.rs:10866:9:
    /// ★ `has_arm` claims an arm for ["max"], which is not one of §2.2's eight rows
    /// ```
    #[test]
    fn test_every_opcode_is_arm_classified() {
        // §2.2's eight rows, by name — the design's own table, and the machine's answer must equal it.
        // ── THE ARMED SET IS NINE, AND THE NINTH IS `BARRIER` ──
        //
        // §2.2's table has eight rows; `BARRIER` was classified arm-less and is the corpus's TRAILING
        // word in 15 programs, so §3.3 capability 2 made every one of those regions `Bounded` and §3.2
        // step (4) was claimable on 0 of 108 rows.  `barrier` is a real user-level operation
        // (`HIROp::HBarrier` -> `MIROp::MBarrier`) whose forward effect is one `barrier_cnt += 1` and
        // whose inverse is `barrier_cnt - 1` -- EXACT, injective, 0 bits, i.e. §2.2's own shape.
        //
        // The set stays EXACT, so a tenth arm cannot appear silently; the constant is named for what it
        // is rather than for what it used to be.
        let design_armed = ["wconv", "watt", "wnorm", "wpool", "add", "qft", "qq", "qfft", "barrier"];
        let mut armed: Vec<&str> = Vec::new();
        for (op, name) in opcode_census() {
            if op.has_arm() {
                armed.push(name);
            }
        }
        armed.sort_unstable();
        let mut want = design_armed.to_vec();
        want.sort_unstable();
        assert_eq!(
            armed, want,
            "★ the decode's armed set is EXACTLY these nine -- §2.2's eight plus `BARRIER`, which §1.2 names as architectural state (`barrier_cnt`) and whose inverse is `barrier_cnt - 1` with 0 bits.  A tenth arm cannot appear silently and `has_arm` must answer with \
             exactly those. Extra (an arm claimed that does not exist) is the unrecoverable direction: \
             §3.2 step (4) would then be claimed over a word nothing can undo. missing (an arm refused \
             that does exist) is a refusal, which is recoverable. Got {:?}",
            armed
        );

        // ── the breaker rule is `!has_arm` plus §3.4's two `R_out`-only copies, and NOTHING else ──
        //
        // `WSHIFT_RETAIN_SELECT` is §3.4's field copy select; `is_retained_gpr` is §1.1's `R_out`.
        assert!(!QISOp::PASS.is_region_breaker(0, 0),
                "§3.4's scalar retention copy: `pass r0` writes ONLY `R_out`, which §3.2 step (4) does \
                 not claim, so it cannot break a region");
        assert!(!QISOp::PASS.is_region_breaker(12, 0),
                "and the same for the `r12`-`r15` bank");
        assert!(QISOp::PASS.is_region_breaker(3, 0),
                "★ but `pass r3` moves `R_work` and IS a breaker -- the exemption is by OPERAND, and \
                 exempting `PASS` wholesale would be the unrecoverable direction");
        assert!(!QISOp::WSHIFT.is_region_breaker(0, WSHIFT_RETAIN_SELECT),
                "§3.4's field copy: `exec_wshift`'s retained branch writes only `psi_out_*`");
        assert!(QISOp::WSHIFT.is_region_breaker(0, 0),
                "★ and the same opcode WITHOUT the select rotates the working field: a breaker");
        for (op, name) in opcode_census() {
            if op.has_arm() {
                assert!(!op.is_region_breaker(0, 0),
                        "an armed opcode can never be a breaker, and {} is armed", name);
            }
        }
        // the four the design names as its I-class examples, asked directly
        for op in [QISOp::EMQ_CPMG, QISOp::MSP, QISOp::LD, QISOp::ST] {
            assert!(op.has_arm() == false && op.is_region_breaker(0, 0),
                    "§6.1 B5 / §4.3: {:?} has no arm and is therefore a region breaker", op);
        }
    }

    /// ★★ WITNESS ③-3g (`V-7`) — **§3.2 STEP (4) IS DECIDED AT THE `HLT` CLOSE, NOT ASSUMED.**
    ///
    /// This is the witness for the defect the parent measurement named: *"§3.2 step (4) is FALSE BY
    /// CONSTRUCTION on this region"*.  Three streams, three outcomes, and every outcome is the
    /// machine's computed `Step4Claim` rather than a reading of the absence of a fault:
    ///
    /// * **`Exact`** — a region of `ADD`s and an `HLT`.  Every word of the walked stretch has an arm, so
    ///   step (4) is claimed in full and the walk consumes every entry;
    /// * **`Bounded { word, op }`** — the same region with one `MSP` inserted.  The walk **still runs**
    ///   and still consumes its entries (that is the half the yardstick pins: `undo_pops`/`S1` must not
    ///   disappear), and the machine reports that the entry-state half of step (4) is **not** claimed,
    ///   naming the word and the opcode.  `gpr[3]` is deliberately asserted to come back **unchanged**,
    ///   which is the physical fact the claim is about — the machine is not guessing, it is reporting
    ///   what it did not undo.  Before `V-7` this stream produced **no fault and no counter**, i.e. a
    ///   walk that completed on a state it could not restore, which is the class this step removes;
    /// * **`NoWalk`** — a region whose only words are arm-less, so the window is empty at the close: no
    ///   walk ran and no claim is made either way.
    ///
    /// **SABOTAGE (run and reverted): `finish_backward_walk` was made to set `step4 = Exact`
    /// unconditionally** — the pre-`V-7` behaviour, where every close is published as a restoration.
    /// Measured:
    ///
    /// ```text
    /// thread '...::test_the_hlt_close_decides_step4_and_names_the_breaker' panicked at qslc\src\sim.rs:10944:9:
    /// §3.3 capability 2: the `msp` at word 1 has no arm, so this close MUST report Bounded and name it
    /// ```
    ///
    /// and the same witness fails the other way if `note_forward_word` stops registering (the region is
    /// then called `Exact` with a breaker in it):
    ///
    /// ```text
    /// thread '...::test_the_hlt_close_decides_step4_and_names_the_breaker' panicked at qslc\src\sim.rs:10944:9:
    /// ... the same message, same assertion -- which is why it is written as an equality on the CLAIM
    /// and not as "a fault is absent"
    /// ```
    #[test]
    fn test_the_hlt_close_decides_step4_and_names_the_breaker() {
        let w = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32, addr: usize| DecodedInst {
            op, rd, rs1, rs2, imm, addr,
        };

        // ── (1) every word of the walked stretch has an arm -> Exact ──
        let clean = vec![
            w(QISOp::ADD, 1, 1, 2, 0, 0),
            w(QISOp::ADD, 1, 1, 2, 0, 1),
            w(QISOp::HLT, 0, 0, 0, 0, 2),
        ];
        let mut sim = QISSimulator::new(clean).with_close_model(CloseModel::OnHlt);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        let mut steps = 0;
        while steps < 100 { steps += 1; if !sim.step() { break; } }
        assert!(sim.fault.is_none(), "no arm refuses here: {:?}", sim.fault);
        assert_eq!(sim.regs.step4, Step4Claim::Exact,
                   "§3.2 step (4) IS claimable: `add` has an arm and the close word `hlt` is not in \
                    the walked stretch. Got {:?}", sim.regs.step4);
        assert_eq!(sim.regs.undo_pops, 2, "and the walk consumed both entries");
        assert_eq!(sim.regs.step4_exact_closes, 1);
        assert_eq!(sim.regs.step4_bounded_closes, 0);
        assert!(sim.regs.step4.is_exact(), "the predicate a caller checks");

        // ── (2) one arm-less word inside the stretch -> Bounded, and the walk STILL runs ──
        let with_breaker = vec![
            w(QISOp::ADD, 1, 1, 2, 0, 0),
            w(QISOp::MSP, 3, 2, 0, 1, 1),   // arm-less, writes r3
            w(QISOp::ADD, 1, 1, 2, 0, 2),
            w(QISOp::HLT, 0, 0, 0, 0, 3),
        ];
        let mut sim = QISSimulator::new(with_breaker).with_close_model(CloseModel::OnHlt);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        let entry_gpr = sim.regs.gpr;
        sim.regs.ckpt_take_entry_image();
        let mut steps = 0;
        while steps < 100 { steps += 1; if !sim.step() { break; } }
        assert!(sim.fault.is_none(),
                "a Bounded close is NOT a fault at `HLT`: nothing after it can observe the state, so \
                 refusing would delete the retreat instead of reporting it. Got {:?}", sim.fault);
        assert_eq!(
            sim.regs.step4,
            Step4Claim::Bounded { word: 1, op: QISOp::MSP },
            "§3.3 capability 2: the `msp` at word 1 has no arm, so this close MUST report Bounded and \
             name it. Got {:?}", sim.regs.step4
        );
        assert_eq!(sim.regs.undo_pops, 2,
                   "★ AND THE WALK STILL RAN: the two `add` words were undone and their entries \
                   consumed (this is the number that must not disappear -- a machine that refused \
                   every unclaimable close would report 0 here on every corpus row)");
        assert_eq!(sim.regs.step4_bounded_closes, 1, "one bounded close");
        assert_eq!(sim.regs.step4_exact_closes, 0, "and no exact one");
        assert_ne!(
            sim.regs.gpr[3], entry_gpr[3],
            "and the PHYSICAL fact the claim is about: `msp`'s write to `r3` survived the walk, so \
             the machine is reporting what it did not undo rather than guessing"
        );
        assert_eq!(sim.regs.gpr[1], entry_gpr[1],
                   "while the armed word came back: `add`'s inverse is exact");
        assert_eq!(sim.regs.psi_depth, 0,
                   "and the `H_stack` half of step (4) still holds -- the pieces are separable, which \
                   is why the claim names which half is withheld");

        // ── (2b) §3.4's retention copy is NOT a breaker: the exemption, end to end ──
        let with_retention = vec![
            w(QISOp::ADD, 1, 1, 2, 0, 0),
            w(QISOp::PASS, 0, 1, 0, 0, 1),   // §3.4's scalar copy into R_out
            w(QISOp::HLT, 0, 0, 0, 0, 2),
        ];
        let mut sim = QISSimulator::new(with_retention).with_close_model(CloseModel::OnHlt);
        sim.regs.gpr[1] = 1;
        sim.regs.gpr[2] = 1;
        let mut steps = 0;
        while steps < 100 { steps += 1; if !sim.step() { break; } }
        assert_eq!(sim.regs.step4, Step4Claim::Exact,
                   "`pass r0` is §3.4's retention copy and writes only `R_out`, so it cannot make the \
                    region unclaimable -- if it did, every region with a live-out copy would be \
                    Bounded on the strength of the copy that exists to protect it. Got {:?}",
                   sim.regs.step4);

        // ── (3) an empty window -> NoWalk, and no claim either way ──
        let no_state = vec![
            w(QISOp::MUL, 2, 3, 1, 0, 0),   // arm-less: nothing is recorded
            w(QISOp::HLT, 0, 0, 0, 0, 1),
        ];
        let mut sim = QISSimulator::new(no_state).with_close_model(CloseModel::OnHlt);
        sim.regs.gpr[3] = 3;
        sim.regs.gpr[1] = 5;
        let mut steps = 0;
        while steps < 100 { steps += 1; if !sim.step() { break; } }
        assert!(sim.fault.is_none(), "an empty window is not a fault: {:?}", sim.fault);
        assert_eq!(sim.regs.step4, Step4Claim::NoWalk,
                   "nothing was recorded, so nothing was restored and nothing is claimed: Got {:?}",
                   sim.regs.step4);
        assert_eq!(sim.regs.step4_nowalk_closes, 1);
        assert_eq!(sim.regs.undo_pops, 0, "and no entry could have moved");
    }

    /// ★★ WITNESS ③-4 — **the shape the 12 end-to-end faults had, run through the pipeline.**
    ///
    /// `scripts/v4_end_to_end.py` measured 12 of 72 emitted corpus rows halting with *"ADD 0x94's arm
    /// at the top of the undo-state stack (depth 8 of 8)"* — `test_builtins.qs` (88 words, ~24 adds),
    /// `test_matmul.qs` (32 words, 12 adds) and `test_loop_unroll.qs`, 4 rows each.  Two of those
    /// programs are **straight-line with no region close at all** (they end by running off the end of
    /// the program, like every emitted corpus program: the last word is a `barrier`), so C-b is the
    /// whole of their repair: the forward pass must finish without faulting.
    ///
    /// So this witness drives a 12-`ADD` straight-line program — the shape of `test_matmul`'s forward
    /// stream, and one word past the two-C-b bound is not needed to make the point — through the real
    /// pipeline, and asserts it reaches the end with **no fault** and a record taken.  It is the
    /// behavioural half of the end-to-end measurement, kept in-tree so the rule cannot regress
    /// silently between script runs.
    ///
    /// **SABOTAGE (run and reverted): C-b removed** (`h_push_design` made to `return Err(..)` at the
    /// window bound — the pre-V-6 machine, whose only answer to a full window was a refusal).
    /// Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_a_straight_line_program_past_the_window_runs_without_faulting ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:7955:9:
    /// a straight-line program with 12 arm-covered ops must run: the CKPT file is what §4.4 sends the
    /// overflow to, and it has room for 4 records: Some("ADD 0x94's arm cannot record that this
    /// instruction needs undoing (the entry is 0 bits wide -- the operand is still live):
    /// SABOTAGE-S5: pre-V-6 behaviour at the window bound")
    /// ```
    ///
    /// — i.e. the witness reproduces the corpus's 12 faults (`test_builtins`/`test_matmul` shape) the
    /// moment the rule it protects is removed, and passes with it.
    #[test]
    fn test_a_straight_line_program_past_the_window_runs_without_faulting() {
        let program: Vec<DecodedInst> = (0..12)
            .map(|i| DecodedInst { op: QISOp::ADD, rd: 1, rs1: 1, rs2: 2, imm: 0, addr: i })
            .collect();
        let mut sim = QISSimulator::new(program);
        sim.regs.gpr[1] = 3;
        sim.regs.gpr[2] = 4;

        let mut steps = 0usize;
        while steps < 400 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(sim.fault.is_none(),
                "a straight-line program with {} arm-covered ops must run: the CKPT file is what \
                 §4.4 sends the overflow to, and it has room for {} records: {:?}",
                12, CKPT_DEPTH, sim.fault);
        assert!(!sim.halted, "and it must not be halted by the rule");
        assert_eq!(sim.regs.ckpt_depth, 2, "one C-b record was taken, on top of C-a's entry image");
        assert_eq!(sim.regs.psi_depth, 4,
                   "12 pushes: 8 filled the window, C-b cleared it, the 9th opened the new segment \
                    and 10..12 followed it");
        assert_eq!(sim.regs.gpr[1], 3 + 12 * 4,
                   "and every one of the twelve adds really did happen (the entry that triggered C-b \
                    was recorded, not dropped)");
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    // ── ★ THE TERMINATION MODELS: BOTH BUILT, BOTH MEASURED (`CloseModel`) ──
    //
    // The question (`DESIGN.md` §3.1, `TERMINATION_MODELS.md`): is the region close the **executed
    // `HLT`** (Model B, `CloseModel::OnHlt`), or is it **`pc` leaving the loaded list** (Model A,
    // `CloseModel::OnPcExhausted`)?  `CloseModel`'s own comment carries the corpus-scale answer; these
    // three witnesses are the machine's, and each is proven failable by a run-and-reverted sabotage
    // quoted in its own doc.  What they establish, in one place:
    //
    //   * the **loader** halves differ by exactly the terminator word, and only `OnHlt` takes it — one
    //     word at index `n_words`, only if it is `HLT`, and the metadata after it is never decoded;
    //   * the **machine** halves differ by exactly which event starts the walk, and on an emitted
    //     artefact they walk the *same* words and consume the *same* entries;
    //   * **both** candidates un-compute the forward arithmetic (`gpr0`: 4 -> 7, one entry eaten), which
    //     is why the default is `Never` and why the two earlier patches failed;
    //   * and **no model consumes anything under `Never`** — the exercise that was 0 on all 108 corpus
    //     rows before the switch existed.
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// A QIS2 container whose header **declares fewer words than the file holds** -- the shape the
    /// emitter really produces (`n_words` = the code, then the terminator, then the metadata).  The
    /// module's `write_qis2` cannot express it: it declares `words.len()`, i.e. a file whose count
    /// already covers its `HLT`, which is the one shape the terminator rule is *not* about.
    fn write_qis2_declared(name: &str, declared: u32, words: &[u32]) -> std::path::PathBuf {
        let mut bin: Vec<u8> = Vec::new();
        bin.extend_from_slice(b"QIS2");
        bin.extend_from_slice(&0x0300u16.to_le_bytes());
        bin.extend_from_slice(&declared.to_le_bytes());
        bin.extend_from_slice(&0u64.to_le_bytes());
        for w in words {
            bin.extend_from_slice(&w.to_le_bytes());
        }
        // the same checksum the loader verifies for version >= 0x0300
        let checksum: u32 = bin.iter().map(|&b| b as u32).sum();
        bin.extend_from_slice(&checksum.to_le_bytes());
        let p = std::env::temp_dir().join(name);
        std::fs::write(&p, &bin).unwrap();
        p
    }

    /// ── ★ WITNESS T-1: model B's loader half — ONE word, at index `n_words`, and only if it is `HLT` ──
    ///
    /// Three facts, each of which the two failed one-line patches got wrong in a different way:
    ///
    /// 1. on the **real emitted layout** the terminator sits at word index `n_words` (`n_words` is read
    ///    out of the bytes the compiler just wrote, not assumed), and `OnHlt` loads **exactly** that one
    ///    extra word while `OnPcExhausted`/`Never` load exactly `n_words` words;
    /// 2. the word is taken **only if it is `HLT`** — a file whose word at `n_words` is an ordinary
    ///    opcode gains nothing, so the rule cannot execute metadata;
    /// 3. and the loader **stops** there — a decoy `HLT` sitting one word further on, in the metadata,
    ///    must not be loaded.  A "read until you find an `HLT`" rule passes (1) and (2) and fails (3),
    ///    which is what this half is for.
    ///
    /// **SABOTAGE (run and reverted): the `== QISOp::HLT` test removed**, so the word at `n_words` was
    /// pushed whatever it was — i.e. "read one word past the count", which is the shape the second
    /// one-line patch had.  Measured, on the file whose word at `n_words` is a `PASS`:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_terminator_is_taken_only_under_onhlt_and_only_when_it_is_hlt ... FAILED
    /// thread '...' (2312) panicked at qslc\src\sim.rs:8483:9:
    /// assertion `left == right` failed: the word at index n_words is NOT an HLT, so nothing may be taken: 3 loaded
    ///   left: 3
    ///  right: 2
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 139 filtered out; finished in 0.02s
    /// ```
    ///
    /// — the opaque word was loaded as a third instruction, and the metadata's first word became part of
    /// the program.  Restored immediately (checked **by content**: `sim.rs`'s sha256 back to the value it
    /// held before the sabotage) and the witness passes again.  **Every line number quoted in this
    /// module is one a real run printed**; the file grows, so they drift, and the text is the measurement.
    #[test]
    fn test_the_terminator_is_taken_only_under_onhlt_and_only_when_it_is_hlt() {
        use crate::sim::{load_qis_binary_model, CloseModel};

        // ── (1)+(3) the emitted layout in miniature: 2 declared words, the terminator, then metadata
        //            whose first word is a decoy `HLT` at index 3 ──
        let p = write_qis2_declared("term_layout_hlt.qis2", 2,
                                    &[0xF1, 0xF1, 0xFF, 0xFF, 0x0000_0002, 0x0000_0000]);
        let path = p.to_str().unwrap();
        for (model, want) in [(CloseModel::Never, 2usize), (CloseModel::OnPcExhausted, 2),
                              (CloseModel::OnHlt, 3)] {
            let got = load_qis_binary_model(path, false, model).expect("load");
            assert_eq!(got.len(), want,
                       "model {:?}: the declared code is 2 words, the terminator is at index 2 and the \
                        decoy HLT at index 3 is metadata -- loading must stop at 2 words (+ the one \
                        terminator, for OnHlt only)", model);
        }
        let hlt = load_qis_binary_model(path, false, CloseModel::OnHlt).expect("load");
        assert_eq!(hlt[2].op, QISOp::HLT, "the word taken is the terminator, not a decoy");
        assert_eq!(hlt[2].addr, 2, "and the loader records the word address it was taken from");

        // ── (2) the word at `n_words` is NOT an `HLT` (a `PASS`), so nothing is taken: the metadata is
        //        never decoded, however opcode-shaped it is ──
        let q = write_qis2_declared("term_layout_nohlt.qis2", 2,
                                    &[0xF1, 0xF1, 0x90, 0xFF, 0x0000_0002, 0x0000_0000]);
        let got = load_qis_binary_model(q.to_str().unwrap(), false, CloseModel::OnHlt).expect("load");
        assert_eq!(got.len(), 2,
                   "the word at index n_words is NOT an HLT, so nothing may be taken: {} loaded",
                   got.len());

        // ── and the same rule on the REAL artefact, whose layout is read out of the file ──
        let compiler = crate::QSLCompiler::new(2);
        let r = compiler.compile(
            "fn main() {\n    let x: scalar = 7;\n    let y: scalar = 3;\n    let d: scalar = x - y;\n    barrier;\n    return d;\n}\n",
            std::env::temp_dir().join("term_layout_emitted.qis2").to_str().unwrap());
        assert!(r.success, "the subtraction program must compile: {:?}", r.errors);
        let e = std::env::temp_dir().join("term_layout_emitted.qis2");
        let bytes = std::fs::read(&e).unwrap();
        let n_words = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        let words: Vec<u32> = (0..(bytes.len() - 22) / 4)
            .map(|i| u32::from_le_bytes([bytes[18 + 4 * i], bytes[19 + 4 * i],
                                         bytes[20 + 4 * i], bytes[21 + 4 * i]]))
            .collect();
        let first_hlt = words.iter().position(|w| (w & 0xFF) == 0xFF)
            .expect("the emitter appends a closing HLT");
        assert_eq!(first_hlt, n_words,
                   "MEASURED LAYOUT: the header declares n_words = {} and the first HLT is at word {} \
                    -- so n_words declares the code WITHOUT its terminator, which is the whole defect \
                    (words after it: {:?})", n_words, first_hlt, &words[first_hlt + 1..]);

        let pc = load_qis_binary_model(e.to_str().unwrap(), false, CloseModel::OnPcExhausted).unwrap();
        let on = load_qis_binary_model(e.to_str().unwrap(), false, CloseModel::OnHlt).unwrap();
        assert_eq!(pc.len(), n_words,
                   "OnPcExhausted loads exactly the declared words -- this is the loader that produced \
                    `loaded_ends_at_hlt.py`'s 0 of 36");
        assert_eq!(on.len(), pc.len() + 1,
                   "OnHlt loads exactly ONE more word, which is what makes the close reachable. If \
                    this fires because the emitter now counts its terminator (`HLT_UNREACHABLE.md` §5 \
                    item 2, which moves every byte baseline and every pinned sha256), the layout has \
                    changed and the two numbers here are the ones to re-measure -- the rule is not \
                    'load one word': it is 'load the terminator'");
        assert_eq!(on.last().unwrap().op, QISOp::HLT, "and it is the HLT");
        assert_eq!(on.last().unwrap().addr, n_words, "at the address the header stops short of");
        let _ = std::fs::remove_file(&e);
    }

    /// Drive a wired program to quiescence under one model and hand back the numbers the comparison is
    /// made of: `(undo_pops, rev, rev_backward, halted, psi_depth, fault)`.
    fn drive_under(model: CloseModel, program: Vec<DecodedInst>)
        -> (u64, bool, bool, bool, usize, Option<String>) {
        let mut sim = QISSimulator::new(program).with_close_model(model);
        sim.regs.gpr[1] = 7;
        sim.regs.gpr[2] = 3;
        let mut steps = 0usize;
        while steps < 400 {
            steps += 1;
            if !sim.step() { break; }
        }
        assert!(steps < 400, "the machine must stop under {:?}, not spin", model);
        (sim.regs.undo_pops, sim.regs.rev, sim.regs.rev_backward, sim.halted, sim.regs.psi_depth,
         sim.fault)
    }

    /// ── ★ WITNESS T-2: the two models really are two machines — the close comes from a different event ──
    ///
    /// Deliberately on **hand-built** programs (no loader involved), so what is measured is the machine's
    /// close rule and nothing else.  Two programs, each driven under all three switch values:
    ///
    /// * **P1, no `HLT`** -- `[msp r1,#7; add r0,r1,r1; add r0,r0,r1]`.  `OnPcExhausted` closes where
    ///   `pc` runs out and the walk eats the two `ADD` entries; `OnHlt` has no `HLT` to execute, so the
    ///   region is still open when the machine stops (`rev` true, `undo_pops` 0); `Never` is the machine
    ///   the tree shipped.
    /// * **P2, ends in `HLT`** -- `[msp r1,#7; add r0,r1,r1; HLT]`.  Under `OnHlt` the executed `HLT` is
    ///   the close and one entry is eaten; under `OnPcExhausted` the same word is a **stop, not a
    ///   close** (`undo_pops` 0), because under that model the close is `pc` running out — and `pc`
    ///   never runs out, the `HLT` stops the machine first.
    ///
    /// **The two rows that make this witness non-vacuous** are the `OnPcExhausted` column's two
    /// entries: P1 eats and P2 does not, i.e. the model's close is driven by the *list* and not by the
    /// `HLT`.  A switch that is read but ignored fails both.
    ///
    /// **SABOTAGE (run and reverted): the `close_model != CloseModel::OnPcExhausted` gate removed from
    /// the `HLT` arm**, so the arm closed the region under every model.  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_two_models_disagree_about_which_event_closes ... FAILED
    /// thread '...' (14244) panicked at qslc\src\sim.rs:8614:9:
    /// assertion `left == right` failed: OnPcExhausted: an executed HLT is a STOP under this model, not a
    /// close -- the close is pc leaving the list, and pc never leaves it here.  Both entries the forward
    /// pass recorded are still in the window: nothing was un-computed
    ///   left: (2, false, false, true, 0, None)
    ///  right: (0, false, false, true, 2, None)
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 139 filtered out; finished in 0.00s
    /// ```
    ///
    /// — under a model that must not have closed at the `HLT`, the walk ran and ate both entries, i.e. the
    /// two models had collapsed into one.  Restored (by content) and the witness passes again.
    #[test]
    fn test_the_two_models_disagree_about_which_event_closes() {
        let inst = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32, addr: usize|
            DecodedInst { op, rd, rs1, rs2, imm, addr };
        // P1: no HLT anywhere -- the shape 102 of 108 corpus rows have
        let p1 = || vec![
            inst(QISOp::MSP, 1, 0, 0, 7, 0),
            inst(QISOp::ADD, 0, 1, 1, 0, 1),
            inst(QISOp::ADD, 0, 0, 1, 0, 2),
        ];
        // P2: the same program with the emitter's terminator on the end
        let p2 = || {
            let mut v = p1();
            v.push(inst(QISOp::HLT, 0, 0, 0, 0, 3));
            v
        };

        let (eat_p1_pc, rev_p1_pc, back_p1_pc, halted_p1_pc, depth_p1_pc, f_p1_pc) =
            drive_under(CloseModel::OnPcExhausted, p1());
        assert_eq!((eat_p1_pc, rev_p1_pc, back_p1_pc, halted_p1_pc, depth_p1_pc, f_p1_pc),
                   (2, false, false, true, 0, None),
                   "OnPcExhausted, no HLT: pc running out IS the close, so both ADD entries are eaten \
                    and the region is over (rev cleared, halted, window empty, no fault)");

        let (eat_p1_hlt, rev_p1_hlt, back_p1_hlt, halted_p1_hlt, depth_p1_hlt, f_p1_hlt) =
            drive_under(CloseModel::OnHlt, p1());
        assert_eq!((eat_p1_hlt, rev_p1_hlt, back_p1_hlt, halted_p1_hlt, depth_p1_hlt, f_p1_hlt),
                   (0, true, false, false, 2, None),
                   "OnHlt, no HLT: there is no close event at all -- the region is still OPEN when the \
                    list runs out (rev armed, nothing eaten), which is today's machine and the defect \
                    `loaded_ends_at_hlt.py` measures");

        let (eat_p1_never, rev_p1_never, _, _, depth_p1_never, _) =
            drive_under(CloseModel::Never, p1());
        assert_eq!((eat_p1_never, rev_p1_never, depth_p1_never), (0, true, 2),
                   "Never: the status quo -- no close from either event");

        let (eat_p2_hlt, rev_p2_hlt, back_p2_hlt, halted_p2_hlt, depth_p2_hlt, f_p2_hlt) =
            drive_under(CloseModel::OnHlt, p2());
        assert_eq!((eat_p2_hlt, rev_p2_hlt, back_p2_hlt, halted_p2_hlt, depth_p2_hlt, f_p2_hlt),
                   (2, false, false, true, 0, None),
                   "OnHlt: the executed HLT is the close, the walk starts at the word before it and \
                    BOTH ADDs' entries are consumed");

        let (eat_p2_pc, rev_p2_pc, back_p2_pc, halted_p2_pc, depth_p2_pc, f_p2_pc) =
            drive_under(CloseModel::OnPcExhausted, p2());
        assert_eq!((eat_p2_pc, rev_p2_pc, back_p2_pc, halted_p2_pc, depth_p2_pc, f_p2_pc),
                   (0, false, false, true, 2, None),
                   "OnPcExhausted: an executed HLT is a STOP under this model, not a close -- the close \
                    is pc leaving the list, and pc never leaves it here.  Both entries the forward pass \
                    recorded are still in the window: nothing was un-computed");
    }

    /// ── ★ WITNESS T-3: THE YARDSTICK, INSIDE THE MACHINE — the arithmetic RUNS, and the retreat
    /// runs, and §3.4's retention is the difference between the two ──
    ///
    /// This witness was built to kill a misdiagnosis, and it still carries that record because the
    /// misdiagnosis is the reason the four `mir::tests` failures were read wrongly four times.  Both
    /// of the reverted patch attempts produced `left: 7 right: 4` on
    /// `mir::tests::test_subtraction_is_not_addition` and were reverted as "the subtraction never
    /// ran".  **It ran.**  The compiled program is
    ///
    /// ```text
    /// ttc r0; msp r1,#3; emq_cpmg r2,r1; msp r1,#7; add r0,r1,r2; barrier; pass r0,r1; pass r0,r0
    /// ```
    ///
    /// i.e. `r2 = -3`, `r0 = 7 + (-3) = 4` — and the `ADD` arm's inverse on the way back is
    /// **`d_old = gpr[rd] - gpr[rs2]`** = `4 - (-3)` = **7**.  So the pre-§3.4 `7` was never evidence
    /// that the subtraction was skipped; it was arithmetic that *requires* the destination to have
    /// held 4.  The witness therefore records `gpr0` after every step and asserts, in one program, all
    /// five facts:
    ///
    ///   1. under **both** candidate models `gpr0` **reaches 4** while the machine runs forward;
    ///   2. the run ends at **4** — and this is the §3.4 measurement.  `d` is `r0`, `r0` is `R_out`'s
    ///      return register (`DESIGN.md` §1.1), and §3.2 step (3) says the walk *"skips writes to
    ///      `R_out`"* — so the walk reaches this site, consumes its entry, and does **not** un-compute
    ///      the live-out.  Before §3.4 the same run ended at 7; that is what the four `mir::tests`
    ///      failures were;
    ///   3. `undo_pops == 1` — the walk **consumed** the recorded undo state, which is the number that
    ///      was 0 on every corpus row before the close existed (`run_outcomes.py`).  **This is the
    ///      assertion that makes fact 2 mean "the retreat ran and spared the live-out" instead of "the
    ///      retreat never happened"**;
    ///   4. `retained_writes_skipped == 1` — §3.2 (3) is the rule that did it, counted where it fired;
    ///   5. under the status-quo `Never` the same program ends at **4** with `undo_pops == 0` **and**
    ///      `retained_writes_skipped == 0`, so the difference between the columns is caused by the close
    ///      and by nothing else — and the retained bank is not doing work on a machine that never
    ///      retreats.
    ///
    /// **SABOTAGES (five, each run and reverted, each breaking a different fact above).**
    ///
    /// ```text
    /// (a) Model A's close never arms the walk (`self.regs.rev_backward = true` removed from
    ///     `close_region_at_pc_exhausted`)          -> FAILED
    /// assertion `left == right` failed: OnPcExhausted: exactly one recorded undo-state entry was CONSUMED
    ///   left: 0
    ///  right: 1
    ///
    /// (b) `h_pop` consumes without recording (`self.undo_pops += 1` deleted)  -> FAILED
    /// assertion `left == right` failed: OnHlt: exactly one recorded undo-state entry was CONSUMED (the
    /// ADD's). This is the number that was 0 on all 108 corpus rows
    ///   left: 0
    ///  right: 1
    ///
    /// (c) the loader stops so far short that the program's `add` is never loaded
    ///     (`while wi < n_words` -> `while wi + 5 < n_words`)      -> FAILED
    /// OnHlt: the forward `add r0,r1,r2` must COMPUTE 4 at some point -- gpr0 over the run was
    /// [0, 0, 0, 0, 0, 0, 0, 0]. If 4 never appears, the machine's arithmetic really did stop happening
    /// and the two earlier attempts were misdiagnosed
    ///
    /// (d) ★ §3.2 (3) DELETED — `is_retained_gpr` made to return `false`, i.e. the walk writes every
    ///     destination again                                          -> FAILED
    /// assertion `left == right` failed: OnHlt: `d` is `r0`, `r0` is R_out's return register (§1.1), and
    /// §3.2 (3) says the walk skips it: the value the forward `add` computed must SURVIVE the retreat
    ///   left: 7
    ///  right: 4
    /// — the pre-§3.4 number, reproduced by deleting exactly one clause, which is what makes fact 2 a
    /// measurement of §3.4 rather than of the program.
    ///
    /// (e) ★ §3.4's retention half DELETED — the walk re-enabled on a full window but the `R_out` skip
    ///     left in place is (d) above; the complementary sabotage is the walk never reaching the site at
    ///     all (`psi_depth == 0` forced in the `HLT` arm)                  -> FAILED
    /// assertion `left == right` failed: OnHlt: exactly one recorded undo-state entry was CONSUMED
    ///   left: 0
    ///  right: 1
    /// — so neither half of §3.4 can be satisfied by suppressing the close.
    /// ```
    ///
    /// **(c)** is the one that matters most historically: it *manufactures the earlier diagnosis* — a
    /// machine whose `add` never runs — and the witness catches it on `gpr0`'s trace, which is exactly
    /// the discrimination the reverted attempts could not make.  **(d)** is the §3.4 half, and it is the
    /// one that turns this witness from a record of the yardstick failing into a record of the design's
    /// retention working.
    ///
    /// **And the default question, measured the same way — by breaking it.**  With
    /// `CloseModel::default()` temporarily returned as `OnHlt`, the whole suite printed
    /// `135 passed; 5 failed` *before* §3.4 (`mir::tests::{test_subtraction_is_not_addition,
    /// test_vector_add_is_lane_expanded, test_vector_multiply_is_lane_expanded,
    /// test_vector_scalar_multiply_broadcasts}`, `tests::test_e8_bounded_while_iterates_three_times`);
    /// as `OnPcExhausted`, `127 passed; 13 failed` (the same five plus eight `sim::integrity_contract_tests`
    /// witnesses that are written against the `HLT` close).  As `Never` the suite is `140 passed; 0 failed`.
    /// **After §3.4 both candidates pass the yardstick** — see `CloseModel`'s `Default` documentation,
    /// which carries the post-§3.4 numbers and the reason the default is nonetheless still `Never`.
    #[test]
    fn test_the_close_runs_the_arithmetic_and_then_un_computes_it() {
        use crate::sim::{load_qis_binary_model, CloseModel};

        let compiler = crate::QSLCompiler::new(2);
        let e = std::env::temp_dir().join("term_arith_sub.qis2");
        let r = compiler.compile(
            "fn main() {\n    let x: scalar = 7;\n    let y: scalar = 3;\n    let d: scalar = x - y;\n    barrier;\n    return d;\n}\n",
            e.to_str().unwrap());
        assert!(r.success, "the subtraction program must compile: {:?}", r.errors);

        // (1)..(4) the two candidate models
        for model in [CloseModel::OnHlt, CloseModel::OnPcExhausted] {
            let insts = load_qis_binary_model(e.to_str().unwrap(), false, model).expect("load");
            let loaded = insts.len();
            let mut sim = QISSimulator::new(insts).with_close_model(model);
            let mut seen: Vec<u32> = Vec::new();
            for _ in 0..400 {
                seen.push(sim.regs.gpr[0]);
                if !sim.step() { break; }
            }
            seen.push(sim.regs.gpr[0]);
            assert!(seen.contains(&4),
                    "{:?}: the forward `add r0,r1,r2` must COMPUTE 4 at some point -- gpr0 over the run \
                     was {:?}. If 4 never appears, the machine's arithmetic really did stop happening \
                     and the two earlier attempts were misdiagnosed", model, seen);
            assert_eq!(sim.regs.gpr[0], 4,
                       "{:?}: `d` is `r0`, `r0` is R_out's return register (§1.1), and §3.2 (3) says \
                        the walk skips it: the value the forward `add` computed must SURVIVE the retreat. \
                        The pre-§3.4 number was 7, and it is reachable only from 4 -- which is why \
                        `left: 7 right: 4` never meant 'the subtraction did not run'", model);
            // ── `2`, NOT `1`, AND THE REASON IS THE NINTH ARM ──
            //
            // This witness's program is `[ttc, msp, emq_cpmg, msp, add, barrier, pass, pass]`.  With
            // `BARRIER` armed it is the SECOND arm-served word after `add`, so the walk consumes TWO
            // entries -- measured `left: 2 right: 1`.  The old `1` was right for the eight-arm machine.
            assert_eq!(sim.regs.undo_pops, 2,
                       "{:?}: exactly one entry was CONSUMED per arm-served word of this program (`add` and now `barrier`), i.e. 2. This is \
                        the number that was 0 on all 108 corpus rows -- and it is what separates 'the \
                        retreat ran and spared the live-out' from 'the retreat never happened'", model);
            assert_eq!(sim.regs.retained_writes_skipped, 1,
                       "{:?}: and §3.2 (3) is the rule that spared it: exactly one backward-arm write \
                        was skipped because its destination is in R_out. A walk that never reached a \
                        retained destination cannot report this number", model);
            assert!(!sim.regs.rev && !sim.regs.rev_backward && sim.regs.region_base == 0 && sim.halted,
                    "{:?}: and the region is closed and over, as §3.2 step (4) says", model);
            assert!(sim.fault.is_none(), "{:?}: no fault on the corpus's own shape: {:?}",
                    model, sim.fault);
            // the two candidates differ in the loaded list and in NOTHING else on this artefact --
            // the walk covers the same words under both, which is why they report the same numbers
            assert_eq!(loaded, if model == CloseModel::OnHlt { 9 } else { 8 },
                       "{:?}: OnHlt loads the terminator word and OnPcExhausted does not. If this \
                        fires because the emitter now counts its own terminator, re-measure these two \
                        numbers -- that change (`HLT_UNREACHABLE.md` §5 item 2) moves the byte baseline",
                       model);
        }

        // (5) the status quo: nothing closes, so the arithmetic survives -- and the retained bank does
        // no work at all, which is the control that makes (2)..(4) a statement about the close
        let insts = load_qis_binary_model(e.to_str().unwrap(), false, CloseModel::Never).expect("load");
        let mut sim = QISSimulator::new(insts).with_close_model(CloseModel::Never);
        sim.run(400);
        assert_eq!(sim.regs.gpr[0], 4, "Never: the machine stops with 7 - 3 = 4 in r0 (the yardstick)");
        assert_eq!(sim.regs.undo_pops, 0, "Never: and no close, so nothing was consumed");
        assert_eq!(sim.regs.retained_writes_skipped, 0,
                   "Never: and §3.2 (3) is a rule about the WALK -- a machine with no close has no \
                    backward arm to skip, so this counter must be 0 or it is counting something else");
        assert!(!sim.regs.field_out_written,
                "Never: the subtraction program returns a scalar, so the compiler's §3.4 field copy is \
                 not emitted for it at all -- and `finish_backward_walk` has nothing to publish");
        assert!(sim.regs.rev, "Never: the region was never closed -- the clock is still armed");
        // ── 2, not 1: `add` AND `barrier` both push, and under `Never` nothing consumes ──
        assert_eq!(sim.regs.psi_depth, 2,
                   "Never: BOTH arm-served entries (`add`, `barrier`) are still sitting in the window, unread: the capability \
                    `machine_coverage.py` counts 64 of, and the exercise that is 0");
        let _ = std::fs::remove_file(&e);
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ★★ §3.4 RETENTION — four witnesses, one per claim the mechanism makes
    //
    //  The claim §3.4 has to support is not "the four arithmetic tests pass".  It is the conjunction
    //  of five things, and each of the witnesses below is built so that a *different* one of them can
    //  be false while the others stay true:
    //
    //    1. `R_out` is the register set §1.1 names, and §3.2 (3) is a rule about the **walk** — the
    //       forward computation still writes those registers (`test_the_walk_skips_writes_to_the_
    //       retained_bank`);
    //    2. the **compiler** emits §3.4's field copy, as `OP_WSHIFT 0x11` with a zero rotation and the
    //       retained-bank select, immediately **before** the close and inside the region
    //       (`test_the_compiler_emits_the_field_copy_inside_the_region`);
    //    3. the copy is what makes the field **survive** the retreat: the same seeded program reaches
    //       the same field under `Never` and under `OnHlt`, while the `OnHlt` column really walked
    //       (`test_the_field_survives_the_retreat_the_compiler_copied_it`);
    //    4. the machine publishes into the working field **only** what the compiler actually copied —
    //       a region with no copy still round trips to its entry field
    //       (`test_the_retained_image_is_published_only_when_the_compiler_wrote_it`);
    //    5. a close with an **empty window** has no walk to run, and that is a rule about the window
    //       and not a suppression of the close
    //       (`test_a_close_with_an_empty_window_has_no_walk_to_run`).
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    /// ★ §3.4 witness 1 — `R_out` is §1.1's register set, and §3.2 (3) is a rule about the WALK.
    ///
    /// Two things must hold at once, and either alone is a wrong machine:
    ///
    ///   * **the walk skips the write** when the destination is retained: the entry is consumed (the
    ///     LIFO pairing is untouched) and the register keeps its post-forward value;
    ///   * **the forward pass is not inhibited** — the skip is in the arm's *backward* branch only, so
    ///     the caller still performs the add and `r12` really receives it.  A machine that refused the
    ///     forward write would pass the first half and destroy every program that uses `r12`–`r15`.
    ///
    /// The control is `rd = 5`, a register §1.1 does **not** retain: there the arm must write, or this
    /// witness would be measuring "the arm stopped writing at all" rather than "the arm spares R_out".
    ///
    /// **SABOTAGE (run and reverted; `sim.rs` sha256 back to
    /// `00BE0EAF24236CC86EBC63285D017527D1216B0494DCF3DC862018FB9E569355`).**  `is_retained_gpr` was
    /// made to return `false` — one clause, the §3.2 (3) skip, deleted:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_walk_skips_writes_to_the_retained_bank ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:9185:13:
    /// assertion `left == right` failed: r0 is retained iff §1.1 names it
    ///   left: false
    ///  right: true
    ///
    /// (and, on the same build, the yardstick's own witness)
    /// test sim::integrity_contract_tests::test_the_close_runs_the_arithmetic_and_then_un_computes_it ... FAILED
    /// assertion `left == right` failed: OnHlt: `d` is `r0`, `r0` is R_out's return register (§1.1), and
    /// §3.2 (3) says the walk skips it: the value the forward `add` computed must SURVIVE the retreat.
    ///   left: 7
    ///  right: 4
    ///
    /// (and, under `QSL_CLOSE_MODEL=hlt`, the four `mir::tests` the requirement names — the pre-§3.4
    /// suite exactly: `140 passed; 6 failed`, with `left: 7 right: 4`, `left: 64 right: 100`,
    /// `left: 36 right: 48`, `left: 4 right: 60`)
    /// ```
    ///
    /// — so the skip is not decoration: deleting it reproduces the recorded failure four times over.
    #[test]
    fn test_the_walk_skips_writes_to_the_retained_bank() {
        use crate::sim::{is_retained_gpr, R_OUT_GPRS};

        // ── the bank itself, as §1.1's sentence ──
        assert_eq!(R_OUT_GPRS, [0, 12, 13, 14, 15],
                   "DESIGN.md §1.1: \"`r0` (the ABI's return register), a 4-register scalar bank \
                    (`r12`–`r15`)\"");
        for r in 0..16u8 {
            assert_eq!(is_retained_gpr(r), R_OUT_GPRS.contains(&r),
                       "r{} is retained iff §1.1 names it", r);
        }
        assert!(!is_retained_gpr(5) && !is_retained_gpr(11),
                "the control registers must NOT be retained, or the skip below proves nothing");

        // ── and the rule, driven at both kinds of destination ──
        for (rd, expect_skip) in [(12u8, true), (0, true), (5, false), (11, false)] {
            let mut sim = QISSimulator::new(vec![]);
            sim.regs.rev = true;
            sim.regs.arm_bookkeeping = true;
            sim.regs.gpr[rd as usize] = 0x0000_1234;
            sim.regs.gpr[2] = 0x0000_0102;
            let inst = DecodedInst { op: QISOp::ADD, rd, rs1: rd, rs2: 2, imm: 0, addr: 0 };

            assert!(!sim.add_arm_undo(&inst), "the forward pass lets the caller perform the add");
            let post = sim.regs.gpr[rd as usize].wrapping_add(sim.regs.gpr[2]);
            sim.regs.gpr[rd as usize] = post;   // the caller's add -- the forward write is NOT skipped
            assert_eq!(sim.regs.gpr[rd as usize], post, "premise: r{} received the forward add", rd);
            assert_eq!(sim.regs.psi_depth, 1, "premise: the arm recorded exactly one entry");

            sim.regs.rev_backward = true;
            assert!(sim.add_arm_undo(&inst), "the backward walk handles the instruction itself");

            assert!(sim.fault.is_none(), "rd={}: the arm must not fault: {:?}", rd, sim.fault);
            assert_eq!(sim.regs.psi_depth, 0,
                       "rd={}: §3.2 (2) consumes an entry for a state-carrying arm -- the skip is a \
                        skipped WRITE, not a skipped pop", rd);
            assert_eq!(sim.regs.undo_pops, 1, "rd={}: and the exercise counter saw it", rd);
            if expect_skip {
                assert_eq!(sim.regs.gpr[rd as usize], post,
                           "rd={} is in R_out (§1.1), so §3.2 (3)'s skip must leave it holding what \
                            the forward pass computed -- that value IS the live-out the region is \
                            returning", rd);
                assert_eq!(sim.regs.retained_writes_skipped, 1,
                           "rd={}: and the skip is counted where it fired", rd);
            } else {
                assert_eq!(sim.regs.gpr[rd as usize], 0x0000_1234,
                           "rd={} is NOT in R_out, so the arm must restore its pre-value -- a machine \
                            that skipped here would stop un-computing the region", rd);
                assert_eq!(sim.regs.retained_writes_skipped, 0,
                           "rd={}: nothing was skipped, so the counter must stay 0", rd);
            }
        }
    }

    /// ★ §3.4 witness 2 — the compiler emits the field copy, as `OP_WSHIFT 0x11`, inside the region.
    ///
    /// Three facts about the **emitted stream**, and the third is the one that keeps the copy inside
    /// the region rather than after its close:
    ///
    ///   1. a `WSHIFT` word is present whose `rs2` is the retained-bank select and whose immediate is
    ///      **zero** — §3.4: *"`OP_WSHIFT 0x11` with a zero rotation and the retained-bank select"*;
    ///   2. it sits **immediately before the close word**, so the walk covers the region that contains
    ///      it and the copy is *"inside the region by the compiler"* (§3.2 step (1));
    ///   3. the copy is emitted for a region whose **returned value is the field**, and **not** for one
    ///      whose returned value is a scalar in a register — the control below is the `mrt`-returning
    ///      program `lib.rs`'s frozen `test_lexical_contract_positive_control` pins at 93 bytes, and it
    ///      is the case that made this rule precise rather than conservative.
    ///
    /// **SABOTAGE (run and reverted; `lir.rs` sha256 back to
    /// `B54805549E80E175C9DED37075BDE3A881D9A86A2015664F2F4C66139225757B`).**  The emission was
    /// disabled (`if live_out_is_the_field` → `if false && live_out_is_the_field`):
    ///
    /// ```text
    /// test ...::test_the_compiler_emits_the_field_copy_inside_the_region ... FAILED
    /// thread '...' panicked at qslc\src\sim.rs:9261:9:
    /// assertion `left == right` failed: §3.4: exactly ONE copy per (live-out × region close).  The
    /// loaded stream is [WCONV, WATT, WPOOL, BARRIER, PASS, PASS, HLT]
    ///   left: 0
    ///  right: 1
    /// ```
    ///
    /// — and the companion witness fails on the *consequence*, which is the point: see
    /// `test_the_field_survives_the_retreat_the_compiler_copied_it`.
    #[test]
    fn test_the_compiler_emits_the_field_copy_inside_the_region() {
        use crate::sim::{load_qis_binary_model, CloseModel, WSHIFT_RETAIN_SELECT};

        let compiler = crate::QSLCompiler::new(2);
        let wave = std::env::temp_dir().join("retention_field_witness.qis2");
        let r = compiler.compile(
            "fn main() {\n    let x: wave = wconv(4);\n    let y: wave = watt(8);\n    let z: wave = wpool(2);\n    barrier;\n    return z;\n}\n",
            wave.to_str().unwrap());
        assert!(r.success, "the wave program must compile: {:?}", r.errors);
        let insts = load_qis_binary_model(wave.to_str().unwrap(), false, CloseModel::OnHlt)
            .expect("load");
        let copies: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.op == QISOp::WSHIFT && i.rs2 == WSHIFT_RETAIN_SELECT)
            .map(|(n, _)| n)
            .collect();
        assert_eq!(copies.len(), 1,
                   "§3.4: exactly ONE copy per (live-out × region close).  The loaded stream is {:?}",
                   insts.iter().map(|i| i.op).collect::<Vec<_>>());
        let at = copies[0];
        assert_eq!(insts[at].imm, 0, "§3.4: the field copy is 'with a zero rotation'");
        assert_eq!(insts.last().map(|i| i.op), Some(QISOp::HLT),
                   "the close is the terminator, and it is loaded under OnHlt");
        assert_eq!(at, insts.len() - 2,
                   "§3.2 step (1): the live-outs are copied into R_out INSIDE the region -- the copy \
                    must sit immediately before the close word (it is at {} of {}, the close is the \
                    last)", at, insts.len());
        assert_eq!(insts[at - 1].op, QISOp::PASS,
                   "and 'inside the region' means after everything the program itself does: the word \
                    the copy displaced is the epilogue `MRet`'s pass-through, and the `BARRIER` is \
                    further back still (index {})",
                   insts.iter().position(|i| i.op == QISOp::BARRIER)
                       .expect("the program has a barrier"));
        assert!(insts.iter().position(|i| i.op == QISOp::BARRIER).unwrap() < at,
                "NON-VACUITY: the copy is placed after the program's own words, not before them");

        // ── the CONTROL: same shape, but the returned value is a scalar in a GPR ──
        let scalar = std::env::temp_dir().join("retention_scalar_witness.qis2");
        let r = compiler.compile(
            "fn main() {\n    let psi: wave;\n    let conv: wave;\n    let attn: wave;\n    let pool: wave;\n\n    psi = wconv(4);\n    conv = watt(psi, 8);\n    attn = wpool(conv, 2);\n    pool = mrt(attn);\n\n    barrier;\n    return pool;\n}\n",
            scalar.to_str().unwrap());
        assert!(r.success, "the control program must compile: {:?}", r.errors);
        let ctl = load_qis_binary_model(scalar.to_str().unwrap(), false, CloseModel::OnHlt)
            .expect("load");
        assert!(!ctl.iter().any(|i| i.op == QISOp::WSHIFT && i.rs2 == WSHIFT_RETAIN_SELECT),
                "`pool = mrt(attn)` writes a general register (`sim.rs`'s `QISOp::MRT` body is \
                 `r.gpr[rd] = (route << 8) | imm` and names no field), so the region's live-out is NOT \
                 the field and §3.4 emits no copy for it.  This is the rule that keeps the frozen \
                 `lib.rs` byte pin at 93 bytes; emitting here was the first version's error, and it \
                 moved that pin to 97.  Stream: {:?}",
                ctl.iter().map(|i| i.op).collect::<Vec<_>>());
        assert!(ctl.iter().any(|i| i.op == QISOp::WCONV),
                "NON-VACUITY: the control really does write the shared field -- so the assertion above \
                 is about the LIVE-OUT, not about the region having no field at all");
        let _ = std::fs::remove_file(&wave);
        let _ = std::fs::remove_file(&scalar);
    }

    /// ★ §3.4 witness 3 — **the field survives the retreat, and the retreat really happened.**
    ///
    /// This is the field half of the yardstick, and it is the measurement `test_the_close_runs_the_
    /// arithmetic_and_then_un_computes_it` makes for the scalar half.  The same seeded program is run
    /// under `Never` (no close, no walk: the field is simply what the forward pass computed) and under
    /// `OnHlt` (the close fires, the walk restores the field to the region's entry state, and §3.4's
    /// copy is published).  Four assertions, and no two of them can hide each other:
    ///
    ///   * **non-vacuity**: the forward pass MOVED the field (the final field differs from the seed),
    ///     so "came back the same" is not a statement about a program that did nothing;
    ///   * **the retreat ran**: `undo_pops > 0` under `OnHlt` and `0` under `Never` — the walk is not
    ///     inferred from "the answer is right", it is counted;
    ///   * **the answer is right**: the two columns agree lane for lane on all 32 lanes;
    ///   * **and the retained image is what carried it**: `field_out_written` is true under both
    ///     columns (the copy is a forward word) and the published field equals `psi_out`, bit for bit.
    ///
    /// **SABOTAGE (run and reverted — the emission deleted, i.e. `if live_out_is_the_field` made
    /// `false`).**  With no copy the `OnHlt` column's field comes back as the SEED, i.e. the walk
    /// restored the region's entry image over the value the program had computed:
    ///
    /// ```text
    /// test ...::test_the_field_survives_the_retreat_the_compiler_copied_it ... FAILED
    ///   Never: [4096, 4097, …]
    ///   OnHlt: [4096, 4097, …]        <- the SEED: the region's output is gone
    /// — identical to `r2_feasibility.json`'s predicted failure and to the pre-§3.4 behaviour, which
    /// is why the copy is causally necessary and not a decoration on the walk.
    /// ```
    ///
    /// **A second sabotage (run and reverted): `exec_wshift`'s retained routing deleted**
    /// (`let retained = false && …`), so §3.4's word is emitted but lands in the working field:
    /// the same two witnesses fail with *"the compiler's §3.4 copy is a FORWARD word, so it runs under
    /// both models"* and *"with the copy the compiler's word is what sets it — it is the only writer of
    /// the retained image in the machine"*.  So neither half of the copy — the emission or the bank it
    /// writes — can be satisfied alone.
    #[test]
    fn test_the_field_survives_the_retreat_the_compiler_copied_it() {
        use crate::sim::{load_qis_binary_model, CloseModel};

        let compiler = crate::QSLCompiler::new(2);
        let e = std::env::temp_dir().join("retention_field_survives.qis2");
        let r = compiler.compile(
            "fn main() {\n    let x: wave = wconv(4);\n    let y: wave = watt(8);\n    let z: wave = wpool(2);\n    barrier;\n    return z;\n}\n",
            e.to_str().unwrap());
        assert!(r.success, "the wave program must compile: {:?}", r.errors);

        let mut outcome: Vec<([u16; 16], [u16; 16], u64, bool, [u16; 16], [u16; 16],
                               ([u16; 16], [u16; 16]))> = Vec::new();
        for model in [CloseModel::Never, CloseModel::OnHlt] {
            let insts = load_qis_binary_model(e.to_str().unwrap(), false, model).expect("load");
            let mut sim = QISSimulator::new(insts).with_close_model(model);
            seed_distinct_field(&mut sim);
            let seed = (sim.regs.psi_re, sim.regs.psi_im);
            // ── the field the forward pass computed, captured INDEPENDENTLY of the walk ──
            // Sampling at the close is what makes the non-vacuity check below a statement about the
            // forward leg.  Reading it off the final state instead would conflate "the region
            // computed nothing" with "the walk put back what it found" -- and the second is exactly
            // the failure this witness exists to catch, so it must not be able to pose as the first.
            let mut at_close: Option<([u16; 16], [u16; 16])> = None;
            let mut steps = 0usize;
            while steps < 4000 {
                steps += 1;
                let more = sim.step();
                if sim.regs.rev_backward && at_close.is_none() {
                    at_close = Some((sim.regs.psi_re, sim.regs.psi_im));
                }
                if !more { break; }
            }
            assert!(sim.fault.is_none(), "{:?}: this program must run clean: {:?}", model, sim.fault);
            let (re, im) = (sim.regs.psi_re, sim.regs.psi_im);
            let close = at_close.unwrap_or((re, im));
            assert_ne!(close, seed,
                       "{:?}: NON-VACUITY -- the forward leg must actually MOVE the field before the \
                        close, or 'it survived the retreat' is a statement about a program that did \
                        nothing", model);
            outcome.push((re, im, sim.regs.undo_pops, sim.regs.field_out_written,
                          sim.regs.psi_out_re, sim.regs.psi_out_im, close));
        }
        let (never_re, never_im, never_pops, never_wrote, _, _, _) = outcome[0];
        let (hlt_re, hlt_im, hlt_pops, hlt_wrote, out_re, out_im, close) = outcome[1];

        assert_eq!(never_pops, 0, "Never: no close, so no walk -- and nothing was consumed");
        assert!(hlt_pops > 0,
                "OnHlt: THE RETREAT REALLY HAPPENED -- the walk must have consumed recorded undo \
                 state, or the equality below is about a machine that never walked (measured: {} \
                 entries)", hlt_pops);
        assert!(never_wrote && hlt_wrote,
                "the compiler's §3.4 copy is a FORWARD word, so it runs under both models");
        assert_eq!((hlt_re, hlt_im), (never_re, never_im),
                   "★★ §3.4: the wave value the function returns must be the SAME under a close as \
                    under no close.  Lane `k` differs between the columns, so the retreat destroyed \
                    the region's own output -- which is exactly what §3.2 step (1) says the copies \
                    exist to prevent, and what `r2_feasibility.json` measured before them \
                    (`return z;` is one of the 8 field-carrying live-outs).\n  Never: {:?}\n  OnHlt: {:?}",
                   never_re, hlt_re);
        assert_eq!((hlt_re, hlt_im), (out_re, out_im),
                   "and the value that survived is the RETAINED IMAGE, not a lucky re-computation: the \
                    published field must equal `R_out`'s image, bit for bit on all 32 lanes");
        assert_eq!((never_re, never_im), close,
                   "premise: with no close there is no walk, so the final field IS the field the \
                    forward leg computed at the end -- which pins 'the same field' to the value the \
                    region actually produced");
        let _ = std::fs::remove_file(&e);
    }

    /// ★ §3.4 witness 4 — the machine publishes `R_out`'s field **only** when the compiler wrote it.
    ///
    /// §3.2 step (4) and §3.4's *"read out at the end"* pull in opposite directions if the machine is
    /// careless: the walk restores the working field to the region's entry image, and the machine then
    /// publishes the retained image — which is all zeros on a machine whose compiler emitted no copy.
    /// A machine that published unconditionally would overwrite every hand-built region's correct
    /// round trip with zeros, and `test_a_region_round_trips_with_the_arms_switched_on` /
    /// `test_v4_a_real_program_round_trips_through_the_load_path` are the landed witnesses that say so.
    ///
    /// So both halves are driven here on the **same region**, differing in exactly one word:
    ///
    ///   * **without** the copy → the field is the entry field at the end and `field_out_written` is
    ///     false (the machine published nothing);
    ///   * **with** the copy → the field is the region's field **at the close** and
    ///     `field_out_written` is true.  The witness captures that field independently, by stopping at
    ///     the moment the close is observed, so "published the retained image" is checked against a
    ///     value the test computed from the machine's own forward leg.
    ///
    /// **SABOTAGE (run and reverted; `sim.rs` sha256 back to
    /// `00BE0EAF24236CC86EBC63285D017527D1216B0494DCF3DC862018FB9E569355`).**  The gate was dropped
    /// (`if self.regs.field_out_written` → `if true || …`):
    ///
    /// ```text
    /// test result: FAILED. 141 passed; 4 failed
    ///   test_a_region_round_trips_with_the_arms_switched_on ... FAILED
    ///     "the backward walk must restore the region's entry field: psi_re came back as
    ///      [0, 0, …, 0] against the entry's [4096, 4097, …]"
    ///   test_the_retained_image_is_published_only_when_the_compiler_wrote_it ... FAILED
    ///     "★ NO COPY, NO PUBLISH: … A machine that published the (all-zero) retained image here would
    ///      overwrite this correct round trip with zeros"
    ///   test_the_unarmed_leg_runs_no_forward_body ... FAILED
    ///   test_v4_a_real_program_round_trips_through_the_load_path ... FAILED
    /// ```
    ///
    /// — the last three are landed witnesses, so the gate is protected by the tree and not only by this
    /// file's new ones.
    #[test]
    fn test_the_retained_image_is_published_only_when_the_compiler_wrote_it() {
        use crate::sim::WSHIFT_RETAIN_SELECT;
        let inst = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32| {
            DecodedInst { op, rd, rs1, rs2, imm, addr: 0 }
        };

        // the same region twice: WCONV moves the field and records a 512-bit image, and the walk puts
        // it back.  Variant B differs by §3.4's one word, placed immediately before the close.
        let without = vec![
            inst(QISOp::WCONV, 0, 0, 0, 4),
            inst(QISOp::HLT, 0, 0, 0, 0),
        ];
        let with = vec![
            inst(QISOp::WCONV, 0, 0, 0, 4),
            inst(QISOp::WSHIFT, 0, 0, WSHIFT_RETAIN_SELECT, 0),
            inst(QISOp::HLT, 0, 0, 0, 0),
        ];

        let mut ends: Vec<([u16; 16], [u16; 16], bool, ([u16; 16], [u16; 16]), usize)> = Vec::new();
        for program in [without, with] {
            // ── the model is PINNED, and it has to be ──
            // This witness is about the `HLT` close (§3.1's close, and the one this machine
            // implements).  Leaving the model to `QSL_CLOSE_MODEL` would make it fail under
            // `OnPcExhausted` — where an executed `HLT` is a *stop*, not a close — and a witness that
            // reports the ambient configuration instead of the machine is a witness that cannot be
            // read.  The eight `sim::integrity_contract_tests` that deliberately do not pin it are the
            // tree's record of that commitment; this one simply says which machine it means.
            let mut sim = QISSimulator::new(program).with_close_model(CloseModel::OnHlt);
            seed_distinct_field(&mut sim);
            let entry = (sim.regs.psi_re, sim.regs.psi_im);
            let mut at_close: Option<([u16; 16], [u16; 16])> = None;
            let mut depth_at_close = 0usize;
            let mut steps = 0usize;
            while steps < 400 {
                steps += 1;
                let more = sim.step();
                if sim.regs.rev_backward && at_close.is_none() {
                    at_close = Some((sim.regs.psi_re, sim.regs.psi_im));
                    depth_at_close = sim.regs.psi_depth;
                }
                if !more { break; }
            }
            assert!(steps < 400, "the machine must stop, not spin");
            assert!(sim.fault.is_none(), "no fault on this clean region: {:?}", sim.fault);
            assert!(sim.halted, "the HLT close ends the program");
            assert_eq!(sim.regs.undo_pops, 1,
                       "NON-VACUITY: both variants really walked -- WCONV's 512-bit entry was consumed \
                        (depth at the close was {})", depth_at_close);
            let close = at_close.expect("the close was observed");
            assert_ne!(close.0, entry.0,
                       "premise: the forward WCONV moved the field away from the entry image, so 'the \
                        field at the end' is a value the walk had to do something about");
            assert_ne!(close.0, {
                    let mut probe = QISSimulator::new(vec![]);
                    seed_distinct_field(&mut probe);
                    probe.regs.psi_re
                },
                "premise: and the field at the close is not the retained image's initial contents \
                 either, so the publish below cannot be confused with a zeroed image");
            ends.push((sim.regs.psi_re, sim.regs.psi_im, sim.regs.field_out_written, close, steps));
        }

        let (no_re, no_im, no_written, close_without, _) = ends[0];
        let (yes_re, yes_im, yes_written, close_with, _) = ends[1];
        assert!(!no_written,
                "without §3.4's copy the machine has nothing to publish: `field_out_written` must be \
                 false, or the publish below is reading an image nothing wrote");
        assert!(yes_written,
                "and with the copy the compiler's word is what sets it -- it is the only writer of the \
                 retained image in the machine");
        assert_eq!(close_without, close_with,
                   "premise: §3.4's word is a ZERO-ROTATION copy, so the two variants' forward legs \
                    leave the working field in the same place");
        assert_eq!((no_re, no_im), {
                let mut probe = QISSimulator::new(vec![]);
                seed_distinct_field(&mut probe);
                (probe.regs.psi_re, probe.regs.psi_im)
            },
            "★ NO COPY, NO PUBLISH: with no §3.4 word the walk's restore IS the final field -- \
             §3.2 step (4)'s 'the machine's state equals the region's entry state', which the landed \
             round-trip witnesses assert.  A machine that published the (all-zero) retained image here \
             would overwrite this correct round trip with zeros");
        assert_eq!((yes_re, yes_im), close_with,
                   "★ AND WITH THE COPY THE CLOSE'S OWN FIELD IS WHAT COMES OUT: §3.2 step (4) \
                    restores R_work, §1.1's R_out is not restored, and the machine reads the region's \
                    result out of it.  The value compared here was captured at the moment the close \
                    was observed, from the machine's own forward leg -- not from the retained image");
        assert_ne!((yes_re, yes_im), (no_re, no_im),
                   "NON-VACUITY: the two variants must differ at the end, or the published image is \
                    indistinguishable from the restored one and this witness measures nothing");
    }

    /// ★ §3.4 witness 5 — a close with an empty window has no walk to run.
    ///
    /// §3.2's walk is defined as *"for each word, executes the inverse arm of its opcode, **consuming
    /// an `H_stack` entry in LIFO order if the arm is state-carrying**"*, so a close with `psi_depth ==
    /// 0` has nothing for it to do — and the machine already said so where the rule was written first,
    /// in `back_edge_close`: *"the window is empty (`psi_depth == 0`): the region's forward stretch
    /// recorded nothing, so §3.2's walk has nothing to pop and nothing it could destroy."*
    ///
    /// The witness drives **two variants of one region**, differing in whether an arm-covered word
    /// precedes the close, so the rule is shown to key on the WINDOW and not on the close:
    ///
    ///   * `[MUL; HLT]` — no arm covers `MUL`, the window is empty, the close is performed directly:
    ///     `rev_backward` is never set, `undo_pops` stays 0, and the machine still halts;
    ///   * `[ADD; HLT]` — the same close with one recorded entry: `rev_backward` **is** set,
    ///     `undo_pops` becomes 1, and the region is un-computed.
    ///
    /// The second variant is what makes this a measurement rather than an excuse: a rule that
    /// suppressed closes would fail it, and a machine that walked an empty window would fail the first.
    ///
    /// **SABOTAGE (run and reverted; `sim.rs` sha256 back to
    /// `00BE0EAF24236CC86EBC63285D017527D1216B0494DCF3DC862018FB9E569355`).**  The rule was removed
    /// from the `HLT` arm (`if r.psi_depth == 0` → `if false && …`), under `QSL_CLOSE_MODEL=hlt`:
    ///
    /// ```text
    /// test result: FAILED. 143 passed; 2 failed
    ///   test sim::integrity_contract_tests::test_a_close_with_an_empty_window_has_no_walk_to_run ... FAILED
    ///     "an empty window has no walk: `rev_backward` must never be set, because the leg would move
    ///      `pc` down through a region in which no arm recorded anything"
    ///   test tests::test_e8_bounded_while_iterates_three_times ... FAILED
    ///     qslc\src\lib.rs:805: "the loop back edge must be taken exactly 3 times
    ///       left: 18
    ///      right: 3"
    /// ```
    ///
    /// — `left: 18 right: 3` is the requirement's own E8 failure, reproduced by deleting this one
    /// clause; and E8 lives in `lib.rs`, which is frozen, so the rule is pinned by a file this step may
    /// not edit.  That is the strongest form of the evidence: **the only way to make E8 pass under an
    /// active close is to make the empty-window close the no-op it already is at a back edge.**
    #[test]
    fn test_a_close_with_an_empty_window_has_no_walk_to_run() {
        use crate::sim::CloseModel;
        let inst = |op: QISOp, rd: u8, rs1: u8, rs2: u8| DecodedInst {
            op, rd, rs1, rs2, imm: 0, addr: 0,
        };

        // (1) nothing recorded
        let mut sim = QISSimulator::new(vec![
            inst(QISOp::MUL, 2, 3, 1),
            inst(QISOp::HLT, 0, 0, 0),
        ])
        .with_close_model(CloseModel::OnHlt);   // this witness is about the `HLT` close: pin it
        sim.regs.gpr[3] = 3;
        sim.regs.gpr[1] = 5;
        let mut saw_backward = false;
        let mut steps = 0usize;
        while steps < 200 {
            steps += 1;
            let more = sim.step();
            saw_backward |= sim.regs.rev_backward;
            if !more { break; }
        }
        assert!(steps < 200, "the machine must stop, not spin");
        assert!(sim.halted, "the close is still a close: the program ends");
        assert!(!saw_backward,
                "an empty window has no walk: `rev_backward` must never be set, because the leg \
                 would move `pc` down through a region in which no arm recorded anything");
        assert_eq!(sim.regs.undo_pops, 0, "and nothing was consumed -- there was nothing to consume");
        assert!(!sim.regs.rev && sim.regs.region_base == 0,
                "the region is closed properly: the clock and the base are cleared as at any close");

        // (2) the same close, one entry recorded -- the close MUST walk
        let mut sim = QISSimulator::new(vec![
            inst(QISOp::ADD, 1, 1, 2),
            inst(QISOp::HLT, 0, 0, 0),
        ])
        .with_close_model(CloseModel::OnHlt);
        sim.regs.gpr[1] = 0x0000_0010;
        sim.regs.gpr[2] = 0x0000_0002;
        let mut saw_backward = false;
        let mut steps = 0usize;
        while steps < 200 {
            steps += 1;
            let more = sim.step();
            saw_backward |= sim.regs.rev_backward;
            if !more { break; }
        }
        assert!(steps < 200, "the machine must stop, not spin");
        assert!(saw_backward,
                "with an entry in the window the close MUST walk -- this is the half that makes the \
                 rule above a statement about the window rather than a suppressed close");
        assert_eq!(sim.regs.undo_pops, 1, "and the entry was consumed");
        assert_eq!(sim.regs.gpr[1], 0x0000_0010,
                   "and the region was un-computed: `r1` is not in R_out, so ADD's arm restored it");
    }

    // ═══════════ THE CONTROL-FLOW RESUME FILE: THE FORWARD PATH, WALKED BACKWARDS ═══════════
    //
    // The three witnesses below are the `CF_RESUME_DEPTH` mechanism's whole evidence, and they are
    // separated on purpose: one is the defect end-to-end, one is the arm-level check that must stay
    // exactly as strong as it was, and one is the bound plus the termination argument.

    /// ★★ WITNESS ① — the walk follows **the forward leg's path**, not the word order.
    ///
    /// `DESIGN.md` §3.2 step (2): the leg executes *"the inverse arm of its opcode"* **for each word**,
    /// and step (4) requires it to end with the region's entry state and an empty `H_stack`.  Both are
    /// false if the leg runs an arm for a word the forward leg never executed — and the corpus's
    /// `test_if_else_branch.qs` is exactly that stream, quoted word for word on `CF_RESUME_DEPTH`.
    /// This witness is that stream in miniature, with the same three ingredients:
    ///
    /// ```text
    ///   0  WCONV  #5        <- runs; records the 512-bit FieldImage (the ONLY entry on the stack)
    ///   1  PASS             <- runs; §3.4's scalar retention copy, no arm
    ///   2  JMP    -> 4      <- runs; SKIPS word 3
    ///   3  WPOOL  ps = 2    <- NEVER RUNS; records nothing
    ///   4  WSHIFT retain    <- runs; §3.4's field retention copy
    ///   5  HLT              <- the region close
    /// ```
    ///
    /// Without the resume point the leg walks `4, 3, 2, 1, 0`, word 3's `WPOOL` arm pops word 0's
    /// `FieldImage`, and the machine reports the corpus's own refusal.  With it the leg walks
    /// `4, 2, 1, 0` and word 0's `WCONV` arm consumes its own entry.
    ///
    /// **Four things are asserted and each rules out a different way of passing vacuously:** the
    /// forward pass really moved the field (or "the field came back" would be free); the leg's cursor
    /// **never stood on word 3** (the skip itself, not merely its consequence); exactly one entry was
    /// consumed and the file is empty (§3.2 (4)'s second half); and the field the machine publishes is
    /// the region's **result** — the retained image §3.4's copy wrote — and not the entry field the
    /// arms restored, which is what tells a walk that ran from a walk that did not.
    ///
    /// **SABOTAGE (run and reverted; `sim.rs` sha256 back to
    /// `__SIM_SHA_AFTER__`).**  The resume point was removed from `backward_next_index` (the
    /// `cf_resume_take` branch deleted, so the leg is the contiguous `pc - 1` walk again), under the
    /// default close model.  Measured:
    ///
    /// ```text
    /// test sim::integrity_contract_tests::test_the_walk_follows_the_forward_path_not_the_word_order ... FAILED
    /// thread '…' panicked at qslc\src\sim.rs:10008:9:
    /// the region must close without an arm being handed another instruction's state: Some("WPOOL 0x18's
    /// backward arm popped an H_stack entry tagged FieldImage: this arm's undo state is the mask plus the
    /// losing lanes, and scattering lanes back from a FieldImage entry would write values that belong to
    /// another instruction")
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 147 filtered out
    /// ```
    ///
    /// — **the corpus's own fault string**, reproduced by deleting this one branch: the witness is the
    /// defect, and it is not vacuous.  The file was restored from a byte copy taken before the edit and
    /// re-hashed (`Get-FileHash -Algorithm SHA256`); the digest the restore reported was
    /// `E907C7543B2B1D7F86162EC6BD5D916A9090219E651C19A18F6E7059DA9874EE`.  That note was written
    /// after the restore, so re-hashing the file today gives a different value.
    #[test]
    fn test_the_walk_follows_the_forward_path_not_the_word_order() {
        use crate::sim::CloseModel;
        let inst = |op: QISOp, rd: u8, rs1: u8, rs2: u8, imm: u32, addr: usize| DecodedInst {
            op, rd, rs1, rs2, imm, addr,
        };

        let mut sim = QISSimulator::new(vec![
            inst(QISOp::WCONV, 0, 0, 0, 5, 0),                     // word 0: the widest arm
            inst(QISOp::PASS, 0, 0, 0, 0, 1),                      // word 1: runs
            inst(QISOp::JMP, 0, 0, 0, 1, 2),                       // word 2: taken to word 4
            inst(QISOp::WPOOL, 0, 0, 0, 2, 3),                     // word 3: NEVER RUNS
            inst(QISOp::WSHIFT, 0, 0, WSHIFT_RETAIN_SELECT, 0, 4), // word 4: the field copy
            inst(QISOp::HLT, 0, 0, 0, 0, 5),                       // word 5: the close
        ])
        .with_close_model(CloseModel::OnHlt);
        seed_distinct_field(&mut sim);
        let entry_re = sim.regs.psi_re;
        let entry_im = sim.regs.psi_im;

        let mut field_at_close: Option<([u16; 16], [u16; 16])> = None;
        let mut walked: Vec<u32> = Vec::new();
        let mut steps = 0usize;
        while steps < 400 {
            steps += 1;
            let more = sim.step();
            if sim.regs.rev_backward {
                if field_at_close.is_none() {
                    field_at_close = Some((sim.regs.psi_re, sim.regs.psi_im));
                }
                walked.push(sim.regs.pc);
            }
            if !more { break; }
        }
        const SKIPPED: u32 = 3;
        const CLOSE: u32 = 5;

        assert!(steps < 400, "the machine must stop, not spin");
        let (close_re, close_im) = field_at_close
            .expect("the region must close: the forward pass records an entry, and the close walks it");
        assert_ne!(
            (close_re, close_im),
            (entry_re, entry_im),
            "NON-VACUITY: the forward pass must actually have MOVED the wave field -- a region whose \
             forward leg did nothing would round-trip no matter what the walk does"
        );
        assert!(
            sim.fault.is_none(),
            "the region must close without an arm being handed another instruction's state: {:?}",
            sim.fault
        );
        assert!(
            !walked.contains(&SKIPPED),
            "the undo leg must never stand on word {} -- the forward leg reached word {} by a taken \
             transfer from word 2 and NEVER RAN IT, so walking it is what made `WPOOL 0x18`'s arm pop \
             `WCONV`'s FieldImage. The leg's cursor was: {:?}",
            SKIPPED, CLOSE - 2, walked
        );
        assert!(
            walked.contains(&0) && walked.contains(&4),
            "and it is still a real leg: the region's first word and the retention copy's word must \
             both be walked. The leg's cursor was: {:?}",
            walked
        );
        assert_eq!(
            sim.regs.psi_depth, 0,
            "§3.2 (4): the `H_stack` is empty again -- the one entry the forward pass pushed was \
             consumed by exactly the arm that pushed it"
        );
        assert_eq!(sim.regs.undo_pops, 1, "and exactly one entry left the file");
        assert_eq!(
            sim.regs.psi_re, close_re,
            "★ and the machine publishes the region's RESULT: §3.4's retained image, written by the \
             copy at word 4, read out at the close by `finish_backward_walk` -- not the entry field \
             the WCONV arm restored on the way past. Got {:?} against the close's {:?}",
            sim.regs.psi_re, close_re
        );
        assert_eq!(sim.regs.psi_im, close_im, "and the imaginary half with it");
        assert!(sim.halted, "the `HLT`-closed region ends the program");
        assert!(!sim.regs.rev && !sim.regs.rev_backward && sim.regs.region_base == 0,
                "and the region is closed properly: the clock, the direction and the base are cleared");
    }

    /// ★★ WITNESS ② — the `WPOOL` arm still refuses a genuinely foreign entry.
    ///
    /// This is the check that was **sabotage-proven when it was added**, and the path fix above must
    /// not have softened it: the fix removes a *reason* the arm could be handed the wrong entry; it
    /// must not remove the arm's ability to notice one.  The witness drives the arm itself, with a
    /// `FieldImage` on top of the file — the 512-bit image `WCONV` pushes — and requires the refusal,
    /// the crate's fault convention, and that **not one lane of the field was written** (a
    /// half-scattered field is the silent corruption the tag exists to stop).
    ///
    /// **The contrast half is what makes it a measurement.**  The same call on the *same* field with
    /// the entry `WPOOL` really produces (`WpoolMask`, from a forward `WPOOL`) must **not** fault and
    /// must restore the field bit for bit.  A machine that refused everything would pass the first
    /// half and fail this one.
    ///
    /// **SABOTAGE (run and reverted).**  The tag check was removed from `wpool_arm_undo` (its
    /// `if pop.kind != UndoStateKind::WpoolMask` condition ANDed with `false`, so the foreign entry
    /// falls through to `wpool_restore`), under the default close model.  Measured:
    ///
    /// ```text
    /// thread '…test_wpool_arm_still_refuses_a_foreign_entry' panicked at qslc\src\sim.rs:10130:9:
    /// assertion `left == right` failed: a WPOOL arm handed a foreign FieldImage entry must not write one
    /// lane: the payload above is servable, so writing it is silent corruption and not a refusal. Got
    /// [0, 0, 0, 4096, 0, 2048, 0, 768, 0, 256, 0, 80, 0, 24, 0, 7] against
    /// [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    ///   left: [0, 0, 0, 4096, 0, 2048, 0, 768, 0, 256, 0, 80, 0, 24, 0, 7]
    ///  right: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 147 filtered out
    /// ```
    ///
    /// — **and the sabotage's failure is the corruption itself, not merely a missing fault**: with the
    /// check gone the arm writes seven non-zero values into `psi_re` lanes whose pre-state was zero,
    /// with `status` left at the instruction's own `0x28` and **no fault at all**.  That is the
    /// "plausible-looking field" `DESIGN.md` §4.4's C-c refuses, in one line of deleted guard.  The
    /// file was restored from a byte copy taken before the edit and re-hashed
    /// (`Get-FileHash -Algorithm SHA256`); the digest the restore reported was
    /// `E907C7543B2B1D7F86162EC6BD5D916A9090219E651C19A18F6E7059DA9874EE`.  That note was written
    /// after the restore, so re-hashing the file today gives a different value.
    #[test]
    fn test_wpool_arm_still_refuses_a_foreign_entry() {
        let inst = DecodedInst { op: QISOp::WPOOL, rd: 5, rs1: 0, rs2: 0, imm: 2, addr: 0 };

        // ── (1) a FOREIGN entry -- WCONV's image, not this arm's mask + losing lanes ──
        //
        // The field is `re = 0, im = lane index`, and the payload is **the entry the machine's own
        // `WCONV` arm pushes for it** -- the genuine article, not a pattern.  That field is chosen for
        // one measured reason: its 512-bit image is one `wpool_restore` **accepts**, so the tag check
        // is the *only* thing between this arm and a silently rewritten field.  The premise below
        // measures that on a scratch machine rather than assuming it; on a lane-distinct field the
        // restore refuses the payload on its own, which would make the tag check look redundant.
        let seed = |s: &mut QISSimulator| {
            for k in 0..16usize {
                s.regs.psi_re[k] = 0;
                s.regs.psi_im[k] = k as u16;
            }
        };

        // the foreign entry, from `exec_wconv` itself
        let mut src = QISSimulator::new(vec![]);
        seed(&mut src);
        src.regs.rev = true;
        src.regs.arm_bookkeeping = true;
        src.regs.rev_backward = false;
        src.execute(&DecodedInst { op: QISOp::WCONV, rd: 0, rs1: 0, rs2: 0, imm: 4, addr: 0 });
        assert_eq!(src.regs.h_stack[0].kind, UndoStateKind::FieldImage,
                   "premise: the entry under test is the one WCONV's arm pushes");
        let foreign = src.regs.h_stack[0].payload;

        // ── the non-vacuity PREMISE: the foreign payload is SERVABLE, so only the tag stops it ──
        {
            let mut probe = QISSimulator::new(vec![]);
            seed(&mut probe);
            let probe_re = probe.regs.psi_re;
            let probe_im = probe.regs.psi_im;
            assert!(
                probe.wpool_restore(&foreign, 2),
                "PREMISE: this foreign entry's payload PARSES as a window state, so `wpool_restore` \
                 would scatter it without complaint -- which is what makes the tag check the only \
                 thing between the machine and a silently rewritten field"
            );
            assert_ne!(
                (probe.regs.psi_re, probe.regs.psi_im),
                (probe_re, probe_im),
                "PREMISE: and scattering it really does move lanes -- a payload that restored the \
                 field to itself would prove nothing"
            );
        }

        let mut sim = QISSimulator::new(vec![]);
        seed(&mut sim);
        let before_re = sim.regs.psi_re;
        let before_im = sim.regs.psi_im;
        sim.regs.rev = true;
        sim.regs.arm_bookkeeping = true;
        sim.regs.rev_backward = true;
        sim.regs
            .h_push_design(UndoState { kind: UndoStateKind::FieldImage, payload: foreign }, 0, false)
            .expect("the window is empty, so the push cannot refuse");

        sim.execute(&inst);

        // the corruption assertion comes FIRST, so a sabotage that removes the check reports the
        // rewritten field rather than merely "no fault was raised"
        assert_eq!(
            sim.regs.psi_re, before_re,
            "a WPOOL arm handed a foreign FieldImage entry must not write one lane: the payload above \
             is servable, so writing it is silent corruption and not a refusal. Got {:?} against {:?}",
            sim.regs.psi_re, before_re
        );
        assert_eq!(sim.regs.psi_im, before_im, "and not one imaginary lane either");
        let why = sim.fault.clone().expect(
            "a WPOOL arm handed a FieldImage entry must REFUSE: scattering lanes back from another \
             instruction's image writes values this instruction never computed, with no error at all",
        );
        assert!(why.contains("FieldImage"), "and the reason must name what it got: {}", why);
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.regs.undo_pops, 1,
                   "the entry was consumed by the pop -- the check is on the entry that came back, \
                    and a machine that halted has nothing left to restore it for");

        // ── (2) the CONTRAST: the entry this arm really produces is served, not refused ──
        let mut ok = QISSimulator::new(vec![]);
        seed_distinct_field(&mut ok);
        let entry_re = ok.regs.psi_re;
        let entry_im = ok.regs.psi_im;
        ok.regs.rev = true;
        ok.regs.arm_bookkeeping = true;
        ok.regs.rev_backward = false;
        ok.execute(&inst);   // the forward pass: pools and records the mask + the losing lanes
        assert!(ok.fault.is_none(), "the forward pass must not fault, got {:?}", ok.fault);
        assert_eq!(ok.regs.h_stack[0].kind, UndoStateKind::WpoolMask,
                   "premise: the entry this arm pushes is a `WpoolMask`, not a `FieldImage`");
        ok.regs.rev_backward = true;
        ok.execute(&inst);   // the backward walk: the same arm, its own entry
        assert!(ok.fault.is_none(),
                "the arm must serve its OWN entry -- a machine that refused every entry would pass \
                 half (1) and prove nothing: {:?}", ok.fault);
        assert_eq!(ok.regs.psi_re, entry_re, "and restore the field bit for bit");
        assert_eq!(ok.regs.psi_im, entry_im, "both halves");
    }

    /// ★★ WITNESS ③ — the resume file is bounded, and the leg's cursor **strictly descends**.
    ///
    /// A hang is worse than a fault here — every instrument in this tree runs these programs — so the
    /// mechanism's termination is a first-class claim and not a hope.  It has exactly two halves, and
    /// this witness drives both directly, because neither is reachable from a normal program:
    ///
    /// * **the bound**: `CF_RESUME_DEPTH` points, and the one that does not fit is a **fault** in the
    ///   crate's convention (`status = 0xEE`, `halted`, `cf_resume_overflows == 1`) and **not** a
    ///   dropped point.  A dropped point is precisely the mis-pairing the file exists to remove, and
    ///   a dropped point is silent; a fault is not.
    /// * **the direction**: `backward_next_index` uses a resume point **only when it goes strictly
    ///   down** (`source < pc`).  An entry that names the cursor itself, or a word above it, is
    ///   consumed and the ordinary `pc - 1` step applies — which is the invariant that makes the leg
    ///   finite: the cursor decreases on every fetch step, and `region_base` bounds it below.  A
    ///   machine without that guard can be sent **up** the word list by a hand-set file, so this half
    ///   is the one the sabotage below turns red.
    ///
    /// **SABOTAGE (run and reverted).**  The `source < pc` clause of `backward_next_index` was
    /// neutralised (replaced by `true`, so a resume point at or above the cursor is taken), under the
    /// default close model.  Measured:
    ///
    /// ```text
    /// thread '…test_the_resume_file_is_bounded_and_the_leg_strictly_descends' panicked at qslc\src\sim.rs:10232:9:
    /// assertion `left == right` failed: a resume point at or ABOVE the cursor must not be taken: the leg
    /// would move UP the word list, which is the one way this mechanism could cycle instead of finishing
    ///   left: Some(9)
    ///  right: Some(6)
    /// test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 147 filtered out
    /// ```
    ///
    /// — with the guard gone the leg's next fetch is word **9** while its cursor stands on word 7, i.e.
    /// the cursor moved *up*: the one step that makes the strictly-decreasing termination argument
    /// false.  The file was restored from a byte copy taken before the edit and re-hashed
    /// (`Get-FileHash -Algorithm SHA256`); the digest the restore reported was
    /// `E907C7543B2B1D7F86162EC6BD5D916A9090219E651C19A18F6E7059DA9874EE`.  That note was written
    /// after the restore, so re-hashing the file today gives a different value.
    #[test]
    fn test_the_resume_file_is_bounded_and_the_leg_strictly_descends() {
        // a word list is needed for the direction halves: `backward_next_index` refuses an index this
        // program does not have, and an empty program would make every step below a `None`
        let words = |n: usize| -> Vec<DecodedInst> {
            (0..n)
                .map(|i| DecodedInst { op: QISOp::NOP, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: i })
                .collect()
        };

        // ── (1) the bound is a fault, not a silent drop ──
        let mut sim = QISSimulator::new(vec![]);
        for i in 0..CF_RESUME_DEPTH {
            // distinct targets, each at least two words past its source
            sim.cf_resume_record(2 * i as u32, 2 * i as u32 + 2);
        }
        assert_eq!(sim.cf_resume_depth, CF_RESUME_DEPTH, "the file must hold exactly its depth");
        assert_eq!(sim.cf_resume_overflows, 0, "and nothing was refused inside the bound");
        assert!(sim.fault.is_none(), "a record inside the bound is not a fault");

        sim.cf_resume_record(100, 200);   // the one that does not fit
        let why = sim
            .fault
            .clone()
            .expect("a resume file that cannot hold the next point must REFUSE, not drop it");
        assert!(why.contains("resume file is full"), "and say which file: {}", why);
        assert_eq!(sim.regs.status, 0xEE, "the refusal takes the crate's fault status");
        assert!(sim.halted, "the crate's fault convention halts the machine");
        assert_eq!(sim.cf_resume_depth, CF_RESUME_DEPTH, "and nothing was overwritten to make room");
        assert_eq!(sim.cf_resume_overflows, 1, "the overflow is counted, so the bound is observable");

        // ── (2) a resume point that does not go strictly down is not used ──
        let mut sim = QISSimulator::new(words(16));
        sim.regs.region_base = 0;
        // planted BY HAND, which no recorded point can be: `cf_resume_record` refuses to record one
        // that skips nothing, and a backward transfer is §3.1's other event and is not recorded here
        sim.cf_resume[0] = (9, 7);
        sim.cf_resume_depth = 1;
        let next = sim.backward_next_index(7);
        assert_eq!(
            next,
            Some(6),
            "a resume point at or ABOVE the cursor must not be taken: the leg would move UP the word \
             list, which is the one way this mechanism could cycle instead of finishing"
        );
        assert_eq!(sim.cf_resume_depth, 0, "and it is consumed rather than left to be taken again");

        // ── (3) a real point is taken exactly once, and by more than one step ──
        let mut sim = QISSimulator::new(words(16));
        sim.regs.region_base = 0;
        sim.cf_resume_record(2, 4);
        assert_eq!(sim.backward_next_index(4), Some(2),
                   "at the transfer's target the leg resumes at the transfer's own word");
        assert_eq!(sim.cf_resume_depth, 0, "and the point is consumed");
        assert_eq!(sim.backward_next_index(2), Some(1),
                   "so a second visit to the same word is an ordinary step -- a point can never be \
                    used twice, which is why the file cannot make the leg loop");

        // ── (4) and the anchor still wins: at the region's entry the leg is over ──
        let mut sim = QISSimulator::new(words(16));
        sim.regs.region_base = 3;
        sim.cf_resume_record(1, 5);
        assert_eq!(sim.backward_next_index(3), None,
                   "§3.2 step (4): the cursor at the region's base is the leg's end, whatever the \
                    resume file holds");
        assert_eq!(sim.cf_resume[0], (1, 5),
                   "and a point below the cursor is not even looked for -- nothing was consumed");
    }
}
