use crate::error::CompileError;
use crate::mir::{MIRInst, MIROp};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
#[allow(non_camel_case_types)]
pub enum LIROp {
    ASSERT = 0xF5,
    DUMP = 0xF3,
    EWADD = 0xD0,
    EWMUL = 0xD1,
    EWSUM = 0xD2,
    LLI = 0xB7,
    MCL = 0xE2,
    MMV = 0xE1,
    MQX = 0xE0,
    MTR = 0xE3,
    NUKE = 0xF2,
    QCOS = 0x06,
    QENERGY = 0x09,
    QEXP = 0x07,
    QFFT = 0x02,
    QIFFT = 0x03,
    QLOAD = 0x01,
    QPHASE = 0x0A,
    QRD = 0x0B,
    QRN = 0x0D,
    QSIN = 0x05,
    VERIFY = 0xF6,
    WCONV2D = 0xC0,
    WMIX = 0xC3,
    WNORM2D = 0xC2,
    WPOOL2D = 0xC1,

    // QOP 量子运算 (0x0x)
    QQ       = 0x00,
    QFT      = 0x04,
    QWT      = 0x08,
    QENT     = 0x0C,
    // WOP 波算子 (0x1x)
    WCONV    = 0x10,
    WATT     = 0x14,
    WPOOL    = 0x18,
    WNORM    = 0x1C,
    // ── OPT-IN INVERSE SURFACE (0x15 / 0x19) ──
    // Only ever emitted when the `--isa rev-ext` extension is enabled (default off, and the
    // default path is byte-identical without it — see `LIRBuilder::isa_rev_ext`).  The bytes
    // are the ones the inverse-surface proposal proves free four ways: not in qis_pkg.vh, no
    // decoder arm, zero occurrences in opcode position of any loadable QIS2 container, and
    // rejected as an unknown opcode by the shipped reference simulator.
    // ── ROUTE A2: XACC / WDOT / WSHIFT ──
    // WDOT and XACC are IMPLEMENTED IN RTL and measured; the compiler could not name them until now,
    // which is why no program has ever emitted either. WSHIFT is new and is the one that matters:
    // the measured CNN step is a 2.036x LOSS and the recorded cause is "no cross-lane movement".
    // A rotate turns a sliding window into a phase, and WDOT already reduces over lanes.
    WSHIFT     = 0x11,   // cross-lane rotate of the whole field by imm[3:0]
    WDOT       = 0x86,   // weighted cross-lane reduction (RTL: OP_WDOT, FAMILY_GWIDE)
    XACC       = 0x82,   // accumulator read + conditional clear (RTL: OP_XACC, FAMILY_GWIDE)
    WSCALE_INV = 0x15,   // inverse of WATT 0x14 (odd hd) / WNORM 0x1C (recorded odd scale)
    UNPOOL     = 0x19,   // inverse of WPOOL 0x18 (argmax-mask state; exact at ps = 1)
    // ── R2-PRICED: THE LIVE-OUT COPY (0x1E) ──
    // The instruction DESIGN.md 5.2's honesty condition 2 demands and 5.3 did not price.
    //
    // `raw/r2_feasibility.json` measured why it is needed: every wave op writes ONE shared field
    // in place, a wave value's name is not a private copy, 8 of the 10 genuinely-live sites'
    // live-out IS that field, and 0 of 78 LIROp variants is a field-to-field copy.  Reverse-order
    // undo therefore destroys the value the function is about to return, unless the live-out is
    // first moved out of the field.
    //
    // `PSI_SAVE` is that move: it copies all 512 bits of the wave field (16 lanes x 16 bits x
    // {re, im}) into a register file slot, so the undo chain cannot reach it.  It is the only new
    // encoded instruction this design adds, and it is charged under M1:
    //
    //     opcode          1 new byte, 0x1E (free on all four of the criteria the inverse surface
    //                     was checked against -- see ISA_DOMAIN_ALLOCATION.md 1.4)
    //     words           1 word = 4 B per region close with a live-out
    //     state           512 bits held per live region
    //
    // Default OFF: emitted only under `bennett --r2`, so every existing caller and every pinned
    // number is untouched.
    PSI_SAVE   = 0x1E,
    // The other half of the pair: copies the 512-bit snapshot back into the wave field.  This is
    // the inverse of `WCONV`, which has no inverse *function* -- `paper.tex:927` records that the
    // map is quadratic and all 16 unit impulses lie in its kernel, so the only exact restore is a
    // snapshot.  Emitted by the R2 arm at a region close, in reverse order with the region's other
    // inverses, so the field returns to its initial value while the region's live-out survives in
    // the snapshot.
    PSI_RESTORE = 0x1F,
    // MOP 矩阵/MoE (0x2x)
    MSP      = 0x20,
    MRT      = 0x24,
    MAC      = 0x28,
    MMA      = 0x2C,
    // TOP 熵隧穿 (0x3x)
    TTC      = 0x30,
    TTM      = 0x34,
    TTQ      = 0x38,
    // POP 光子-操作 (0x4x)
    POP_POE  = 0x40,
    POP_PTR  = 0x44,
    POP_PQC  = 0x48,
    // EMQ 电磁-量子 (0x5x)
    EMQ_RABI = 0x50,
    EMQ_CPMG = 0x54,
    // BRH 分支/跳转 (0x6x)
    BEQ      = 0x60,
    BNE      = 0x64,
    JMP      = 0x68,
    JAL      = 0x6C,
    // LSU 加载/存储 (0x7x)
    LD       = 0x70,
    ST       = 0x74,
    // SCALAR 标量 ALU (0x9x) — v3.1
    PASS     = 0x90,
    ADD      = 0x94,
    MUL      = 0x98,
    MAX      = 0x9C,
    // ── OPT-IN INVERSE SURFACE (0x93 / 0x96) ──
    // `--isa rev-ext` only; see the WOP block above for why these bytes are free.
    SUB      = 0x93,     // inverse of ADD 0x94 (d = d - s, the accumulating form)
    QFT_INV  = 0x96,     // inverse of QFT 0x04 for an odd forward factor f = (imm % 8) + 1
    // HYBRID 混合进制 (0x9x 与 SCALAR 共享高半字节) — v3.3; 2026-09 发射面补齐 (HMAC/H2LOG 契约见 docs/HYBRID_HMAC_H2LOG_CONTRACT.md)
    HYB_H2LOG   = 0x92,
    HYB_HADD    = 0x95,
    HYB_HMUL    = 0x99,
    HYB_HMAC    = 0x9D,
    HYB_HPACK   = 0x9E,
    HYB_HUNPACK = 0x9F,
    // SEC 安全指令族 (0xAx/0xBx) — v3.2; 2026-09 发射面补齐 (sec_unit 语义)
    SEC_HMAC   = 0xA0,
    SEC_INTENT = 0xA4,
    SEC_FILTER = 0xA8,
    PQC_KEM    = 0xB0,
    PQC_SIGN   = 0xB4,
    QKD_DETECT = 0xB8,
    // SYS 系统 (0xFx)
    BARRIER  = 0xF0,
    NOP      = 0xF1,
    HLT      = 0xFF,
}

/// ── ★ §3.4: THE RETAINED-BANK SELECT OF THE FIELD COPY ──
///
/// §3.4: *"The field copy is `OP_WSHIFT 0x11` with a zero rotation and the retained-bank select of
/// §2.4."*  §2.4 carries that select in the **`ws` field's bit 3** — *"the design takes bit 3 of the
/// 4-bit `ws` field as a bank select … `WSHIFT`'s rotation range falls from 0–15 to 0–7"*.
///
/// **This machine carries the select in `rs2` instead, and the deviation is a measurement, not a
/// preference.**  `WSHIFT`'s `ws` operand is `imm[3:0]`, and `qis_alu.v:274-275` — inside the frozen
/// `qis_rtl/**` no step of this work may touch — implements the full 0–15 rotation over all four bits.
/// Taking bit 3 in the reference machine would therefore
///
///   * make the simulator disagree with the frozen RTL on every rotation of 8–15 — the sim↔RTL
///     divergence class this tree treats as a defect (the QFFT twiddle table is the precedent), and
///   * break four landed, measured witnesses that rotate by 8–15 through `sim.rs::exec_wshift`:
///     `route_a2_wshift_is_an_exact_rotation` (0..16), `route_a2_wshift_zero_is_identity_and_sixteen_restores`
///     (5 then 11), `route_a2_wshift_makes_a_window_a_phase` (0..14) and
///     `route_a2_weighted_convolution_runs_end_to_end` (0..taps).
///
/// `rs2` is read by **no** arm of `exec_wshift`, and the front end never sets it for `wshift`
/// (`hir.rs:650-653`: `wshift` takes an immediate, not a second operand), so `rs2 = 15` costs 0 bits,
/// 0 bytes and moves no existing behaviour — every `wshift` word this compiler and every witness in
/// the tree has ever emitted carries `rs2 = 0`.  The cost is stated rather than hidden: **§2.4's own
/// pricing (the rotation range halving) is not paid by this landing**, and a step that lands §2.4 in
/// `qis_rtl` can move the select back into `ws[3]` by changing this one constant and the single branch
/// in `exec_wshift` that reads it.
pub const WSHIFT_RETAIN_SELECT: u8 = 0xF;

/// Does this LIR operation's **machine body** write the shared 512-bit wave field (`sim.rs`'s
/// `psi_re` / `psi_im`)?
///
/// §3.4's retention copy exists for the values the retreat would otherwise destroy, and the wave field
/// is one of them: §5.2's measured refutation records that *"every wave op writes one shared field in
/// place"*, so a region that runs any of these has field state the walk restores to the region's entry
/// image.  The list is **read off the machine's own bodies**, not from a table of names: `wconv`,
/// `watt`, `wpool`, `wnorm`, `wshift`, the `*2d` family, `ewadd`/`ewmul`, the transforms `qfft`/`qifft`,
/// `qload`, `qrd`, and the three opt-in/R2 field writers (`psi_restore`, `unpool`, `wscale_inv`).
///
/// **Deliberately excluded, and each for a stated reason:** `ewsum`, `qenergy`, `qphase` and the whole
/// `QWT`/`MSP`/`MRT`/`TTC`/`QQ`/`QFT` families write a **general register** and no field (`sim.rs`'s
/// `QISOp::QWT`, `QISOp::QQ`, `QISOp::QFT`, `QISOp::TTC` bodies are `r.gpr[rd] = …` and nothing else),
/// `wmix` is an explicit no-op on this machine (`sim.rs`'s `QISOp::WMIX` sits in the empty arm), and
/// `qrt`/`qcos`/`qsin` are read-only or register-only.  A name missing from this list costs **zero**
/// words (the conservative direction for a byte baseline) but also emits no copy; the list is therefore
/// asserted against the machine by a witness rather than trusted.
pub fn writes_the_wave_field(op: LIROp) -> bool {
    matches!(
        op,
        LIROp::WCONV
            | LIROp::WATT
            | LIROp::WPOOL
            | LIROp::WNORM
            | LIROp::WSHIFT
            | LIROp::WCONV2D
            | LIROp::WPOOL2D
            | LIROp::WNORM2D
            | LIROp::EWADD
            | LIROp::EWMUL
            | LIROp::QFFT
            | LIROp::QIFFT
            | LIROp::QLOAD
            | LIROp::QRD
            | LIROp::PSI_RESTORE
            | LIROp::UNPOOL
            | LIROp::WSCALE_INV
    )
}

#[derive(Debug, Clone)]
pub struct LIRInst {
    pub op: LIROp,
    pub dest: u8,
    pub src1: u8,
    pub src2: u8,
    pub imm: u32,   // GOLDEN ALIGN (宽发射): 字面量 imm (12-bit 域或 LONG 载荷)
    pub line: usize,
}

pub struct LIRBuilder {
    reg_map: HashMap<String, u8>,
    next_reg: u8,
    /// GOLDEN ALIGN (Phase 1, anchor18): B 类语义丢失硬报错收集 (未知 op/寄存器溢出)
    pub errors: Vec<CompileError>,
    /// GOLDEN ALIGN: A 类合法脚手架消除计数 (MLi/MJmp/MBranch/MRet — 无 QIS2 语义)
    pub scaffold_dropped: usize,
    /// GOLDEN ALIGN (Phase 1): 生存期复用分配器 — 每名最后引用 index (预扫), 到期释放寄存器;
    /// 修复: 原按名永久占用 → >16 活名即溢出静默丢弃 (黄金程序被截断 = 空心编译根因之二)
    last_ref: HashMap<String, usize>,
    pub allow_encoding_gaps: bool,  // DEAD: 无人读取; 见 lib.rs 的 QSLCompiler::allow_encoding_gaps
    pub encoding_gaps: Vec<(String, usize)>,
    /// ── OPT-IN INVERSE SURFACE (`qslc --isa rev-ext`) ──
    /// Off by default, and off means the shipped ISA: the same opcodes are unknown, the same
    /// reverse operators are refused, and the emitted stream is byte-identical to the stream
    /// this compiler produced before the extension existed.  Turning it on admits the four
    /// proposed inverse encodings (SUB 0x93, QFT_INV 0x96, WSCALE_INV 0x15, UNPOOL 0x19) and
    /// nothing else: an inverse whose *state* is not implemented stays refused even here.
    pub isa_rev_ext: bool,
    /// ── V-4 follow-up: sites the machine serves ONLY in place, made in place here ──
    ///
    /// Counts the `qft`/`qq` sites whose destination name was bound to the source name's register
    /// so that the **encoded word** is the in-place shape `op rd, rd` -- the only shape
    /// `sim.rs`'s `qft_arm_undo` / `qq_arm_undo` serve (`DESIGN.md` §2.2/§6.2).  See
    /// `bind_in_place_only_site`.  It is a register choice, not an inverse choice: no inverse
    /// opcode is selected and none is emitted (`DESIGN.md` §2.1).
    pub in_place_coalesced: usize,
    /// ── ★ §3.4 RETENTION: THE WORDS THIS BUILD EMITTED FOR IT ──
    ///
    /// §3.4: *"**This is the design's entire static footprint: 1 word per (live-out × region close)**,
    /// plus 0 words for the clock, the inverse and the barriers."*  This counter is that sentence as a
    /// number: it counts the **new** words this pass emitted, i.e. the field copies (`OP_WSHIFT 0x11`).
    /// The scalar live-outs are *not* counted here and cost nothing new — they are the existing
    /// pass-through `MRet` already lowers to (`OP_PASS 0x90`, `lir.rs`'s `MIROp::MRet` arm), which is
    /// §3.4's own statement of what the scalar copy is: *"the scalar copies are the existing
    /// pass-through (`OP_PASS 0x90` …; the same instruction `MRet` already lowers to)"*.
    pub retention_words: usize,
    // ── V-4: the two R2 fields are DELETED, and this is the record of why ──
    //
    // `r2` let `MWconvReverse` (and, under the "unified predicate", a marked `qft`/`qq`) lower to
    // `OP_PSI_RESTORE 0x1F`; `r2_restore_intent` carried the pass's per-site decision in through
    // the instruction's `epsilon`.  Both existed so the LOWERING could answer a question the PASS
    // had already answered -- from a table of forward shapes.  After V-4 no compiler path emits a
    // reverse operator at all (`V1_STANDALONE_ISA.md` §4), so there is no decision left to carry
    // and nothing reads either field.  Measured before deleting them: nothing in the crate ever
    // wrote the `R2_RESTORE_INTENT` sentinel, so `r2_restore_intent` was always `false` and its
    // arm was already dead code (`V4_CHANGESET.md` §7.4).
}

impl LIRBuilder {
    pub fn new() -> Self {
        LIRBuilder {
            encoding_gaps: Vec::new(),
            allow_encoding_gaps: false,
            isa_rev_ext: false,
            reg_map: HashMap::new(),
            next_reg: 0,
            errors: Vec::new(),
            scaffold_dropped: 0,
            last_ref: HashMap::new(),
            in_place_coalesced: 0,
            retention_words: 0,
        }
    }

    fn free_expired(&mut self, idx: usize) {
        let expired: Vec<String> = self
            .reg_map
            .keys()
            .filter(|n| self.last_ref.get(*n).map_or(false, |&l| l < idx))
            .cloned()
            .collect();
        for n in expired {
            self.reg_map.remove(&n);
        }
    }

    fn allocate(&mut self, name: &str, idx: usize) -> Option<u8> {
        if name.is_empty() {
            return Some(0);
        }
        self.free_expired(idx);
        if let Some(&r) = self.reg_map.get(name) {
            return Some(r);
        }
        // GOLDEN ALIGN: 最低空闲槽 (生存期复用; 原 next_reg 单调递增 = 溢出根源)
        for r in 0..16u8 {
            if !self.reg_map.values().any(|&v| v == r) {
                self.reg_map.insert(name.to_string(), r);
                return Some(r);
            }
        }
        None
    }

    pub fn lower(&mut self, mir_insts: &[MIRInst]) -> Vec<LIRInst> {
        // GOLDEN ALIGN: 预扫每名最后引用 index (dest/src 任一字段最后一次出现)
        self.last_ref.clear();
        let mut first_ref: HashMap<String, usize> = HashMap::new();
        for (i, mir) in mir_insts.iter().enumerate() {
            for n in [&mir.dest, &mir.src1, &mir.src2] {
                if !n.is_empty() {
                    first_ref.entry(n.clone()).or_insert(i);
                    self.last_ref.insert(n.clone(), i);
                }
            }
        }
        // ── E8 修复: 循环感知的生存期 ──
        // 原分配器按**直线代码**算生存期 (每名最后一次引用后即可释放)。带回边的程序里
        // 循环头会**重复执行**, 于是循环内最后一次引用之后被释放的寄存器, 会在下一趟
        // 循环头处被读到 —— 值已经换成别人的了 (实测循环不终止/趟数错)。
        // 规则: 生存期与任一循环区间相交的名字, 生存期延长到覆盖该循环。
        // 循环区间 = 目标在前的跳转 (回边) 的 [目标, 回边] 区间。
        {
            let mut label_mir: HashMap<String, usize> = HashMap::new();
            for (i, mir) in mir_insts.iter().enumerate() {
                if !mir.label.is_empty() {
                    label_mir.entry(mir.label.clone()).or_insert(i);
                }
            }
            let mut loops: Vec<(usize, usize)> = Vec::new();
            for (i, mir) in mir_insts.iter().enumerate() {
                if matches!(mir.op, MIROp::MJmp | MIROp::MBranch) && !mir.target.is_empty() {
                    if let Some(&t) = label_mir.get(&mir.target) {
                        if t < i { loops.push((t, i)); }
                    }
                }
            }
            if !loops.is_empty() {
                let names: Vec<String> = self.last_ref.keys().cloned().collect();
                for name in names {
                    let first = first_ref.get(&name).copied().unwrap_or(0);
                    let last = self.last_ref[&name];
                    let mut lo = first;
                    let mut hi = last;
                    let mut changed = true;
                    while changed {
                        changed = false;
                        for &(t, e) in &loops {
                            if lo <= e && hi >= t {
                                if t < lo { lo = t; changed = true; }
                                if e > hi { hi = e; changed = true; }
                            }
                        }
                    }
                    if hi != last {
                        self.last_ref.insert(name, hi);
                    }
                }
            }
        }
        let mut result: Vec<LIRInst> = Vec::new();
        // ── ★ the retention pass needs to trace the RETURNED NAME to the word that produced it ──
        // `lir_at[i]` is the index in `result` of the word MIR instruction `i` lowered to (`None` for
        // the scaffold paths that emit nothing).  Tracing by MIR name is exact; tracing by *register*
        // would not be, because this lowering uses `dest = 0` both for the real `r0` and for "this
        // instruction has no destination" (`LIRBuilder::allocate("")`), so a backward scan for
        // `dest == ret_reg` would stop on a `BARRIER` or on the `MRet`'s own `PASS`.
        let mut lir_at: Vec<Option<usize>> = vec![None; mir_insts.len()];
        // ── C36 附带: 死常量消除 ──
        // 前端为每个字面量临时值发一条 MLi, 但字面量常常已被折进消费者的 imm 字段
        // (wconv(4)/watt(psi,8)/...), 于是这些 MLi 的目标寄存器从头到尾没人读。
        // 让它们真的发射 (LLI, 2 字/条) 会往产物里塞死指令 —— 实测 control.qs 白涨 24 字节。
        // 判据精确到"从未作为任何指令的源出现": 这类 MLi 一定是死的, 删除不改变可观测语义。
        let mut read_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for mir in mir_insts.iter() {
            if !mir.src1.is_empty() { read_names.insert(mir.src1.as_str()); }
            if !mir.src2.is_empty() { read_names.insert(mir.src2.as_str()); }
        }
        let mut dead_consts = 0usize;
        // ── C37 目标约定 (RTL 真值, qis_rtl/qis_pipeline.v:907-914) ──
        //   branch_target = 分支指令自身的指令下标 + 1 + 符号扩展(imm[11:0])
        //   RTL 注释原文: "ex_pc_snap = 分支指令自身的 PC (指令索引)"; "单位为指令条数"。
        //   同一约定由两条独立实现各自实现: gold sim (qslc/src/sim.rs, pc 在取指后 +1 再 +imm)
        //   与第二实现 (papers/OOPSLA2027R1_QSL/indep/isa_ref.py, pc+1+s12(imm))。
        //   因此标签表与偏移**都按指令条数计**, 不按字数计 (LONG 形态占 2 字但仍是 1 条指令)。
        let mut label_pos: HashMap<String, usize> = HashMap::new();
        let mut fixups: Vec<(usize, String, usize)> = Vec::new(); // (LIR 下标, 目标标签, 行号)
        for (i, mir) in mir_insts.iter().enumerate() {
            // 标签声明 = "谁落在这里" (label 字段); 分支的跳转目标在 target 字段, 二者已分离
            // (mir.rs 的 MIRInst 把 target 从 label 里拆出来 —— 见那里的 E8 说明)。
            if !mir.label.is_empty() {
                label_pos.entry(mir.label.clone()).or_insert(result.len());
            }
            // 死常量: 目标名从未被任何指令读 -> 不发射 (也不占寄存器)
            if mir.op == MIROp::MLi && !read_names.contains(mir.dest.as_str()) {
                dead_consts += 1;
                continue;
            }
            // ── C36 (2026-10-02 修订): 常量物化改用**四个实现都有的编码** ──
            // 原方案发 LONG_LI (opcode 0x80 / subop 7)。但 RTL 的解码器里
            //   qis_rtl/qis_decoder.v:538  —— OP_GWIDE 的 subop case 只列了 0..6,
            //   `default:` 把其余子操作码标成 is_illegal; qis_pkg.vh 里也没有 GW_LI 宏。
            // 实测后果 (RTL 协同仿真): 任何含常量的程序在真核上跑不动 ——
            //   test_builtins  pc 冻结在 6, 2001 周期 halted=0
            //   test_moe_routing  pc 6, 2001 周期 halted=0
            // 而不含宽指令的 cp_if_else 与 RTL 逐位一致。
            // => 编译器不得发射硬件声明为非法的东西。新方案只用既有编码:
            //   1) TTC rd, #0    零种子: gpr[rd] = entropy_s * 0 = 0
            //   2) MSP rd, rd, #imm   gpr[rd] = 0 + imm (窄形态 imm12 / 宽形态 LONG_MSP,
            //      后者在 RTL 的 GW_MSP 臂里是有语义的)
            // 两条都是既有编码, 编译器/仿真器/RTL/第二实现四方无需任何新路径。
            if mir.op == MIROp::MLi {
                match self.allocate(&mir.dest, i) {
                    Some(dest) => {
                        let imm = mir.imm as u32;
                        result.push(LIRInst {
                            op: LIROp::TTC, dest, src1: 0, src2: 0, imm: 0, line: mir.line,
                        });
                        if imm != 0 {
                            result.push(LIRInst {
                                op: LIROp::MSP, dest, src1: dest, src2: 0, imm, line: mir.line,
                            });
                        }
                    }
                    None => self.errors.push(CompileError {
                        message: format!(
                            "register overflow (max 16 GPRs): variable '{}' cannot be allocated",
                            mir.dest
                        ),
                        line: mir.line,
                        col: 0,
                    }),
                }
                continue;
            }
            // ── V-4 FOLLOW-UP: `qft`/`qq` sites are emitted IN PLACE, or not at all ──
            //
            // The machine's `QFT` 0x04 and `QQ` 0x00 arms serve the in-place shape only and refuse
            // `rd != rs1` permanently (`DESIGN.md` §2.2/§6.2).  This is the last point at which
            // `rd` and `rs1` are still a choice, so it is where the site's shape is decided; the
            // full reasoning, the measurement, and the loop argument are on
            // `bind_in_place_only_site`.  **The compiler selects no inverse here** -- §2.1 forbids
            // it and V-4 deleted the machinery that did: nothing below names an inverse opcode.
            match self.bind_in_place_only_site(mir, i) {
                Ok(_) => {}
                Err(e) => {
                    self.errors.push(e);   // B 类: 硬报错, 绝不发射机器会拒绝的字
                    continue;
                }
            }
            // ── V-4: the R2 decision used to be read off the instruction's `epsilon` here ──
            // There is no decision to read any more: the pass emits no reverse operator, so this
            // loop only ever sees the forward program.
            match self.lower_mir(mir, i) {
                Ok(Some(lir)) => {
                    if matches!(lir.op, LIROp::JMP | LIROp::BEQ | LIROp::BNE) {
                        fixups.push((result.len(), mir.target.clone(), mir.line));
                    }
                    lir_at[i] = Some(result.len());
                    result.push(lir);
                }
                Ok(None) => self.scaffold_dropped += 1, // A 类: 脚手架消除 (无 QIS2 语义)
                Err(e) => self.errors.push(e),           // B 类: 硬报错
            }
        }
        // ══════════════════════════════════════════════════════════════════════════════════════════
        //  ★★ §3.4 RETENTION — THE DESIGN'S ONLY EMITTED WORD, AND THIS IS WHERE IT IS EMITTED
        //
        //  `DESIGN.md` §3.4, verbatim:
        //
        //  > *"Before a region closes, the values that must survive the retreat are copied into `R_out`
        //  > (§1.1).  The scalar copies are the existing pass-through (`OP_PASS 0x90` …; the same
        //  > instruction `MRet` already lowers to).  The field copy is `OP_WSHIFT 0x11` with a zero
        //  > rotation and the retained-bank select of §2.4."*
        //  >
        //  > *"**This is the design's entire static footprint: 1 word per (live-out × region close)**,
        //  > plus 0 words for the clock, the inverse and the barriers."*
        //
        //  and §3.2 step (1) says what it is for: *"the live-outs were already copied into `R_out`
        //  **inside** the region by the compiler, so the walk cannot destroy them."*
        //
        //  ── WHAT MAKES THIS §3.4 AND NOT THE THING V-4 DELETED ──
        //
        //  §2.1 forbids *per-site inverse selection*, and V-4 deleted every function that did it
        //  (`inverse_of`, `inverse_lir`, `inverse_lir_gated`, `resource_is_dead_after`,
        //  `produces_scalar`+`inject`, 197 non-comment lines).  **Nothing below names an inverse
        //  opcode, asks what the inverse of anything is, or looks at a site.**  It answers one
        //  question — *does this region have to carry a value across the close, and is that value the
        //  shared wave field?* — and it answers it once per **region close**, not once per site.  The
        //  word it emits is a copy, and a copy has no inverse to select.
        //
        //  ── THE LIVE-OUT, AND HOW IT IS RECOGNISED ──
        //
        //  * **The live-out exists iff the MIR carries an `MRet` with a source.**  An `MRet` with an
        //    empty source is the function epilogue and carries nothing (`sim.rs`'s compiled witnesses
        //    print it as `PASS r0, r0`).
        //  * **The live-out is the FIELD iff the word that produced the returned name writes the
        //    shared field and no general register.**  That trace is *forced*, not stylistic: the two
        //    other candidate rules are both measurably wrong.  "Every returned value is the field"
        //    would copy the field out of regions whose result is a scalar — and `lib.rs`'s frozen
        //    `test_lexical_contract_positive_control` pins exactly such a program at **93 bytes**
        //    (`return pool;` where `pool = mrt(attn)` and `sim.rs`'s `QISOp::MRT` body is
        //    `r.gpr[rd] = (route << 8) | imm`, no field write).  "Every region that writes the field
        //    has a field live-out" would be simpler and is what an earlier version of this block did;
        //    it costs that same frozen byte pin.  What is left is the honest rule: **follow the
        //    returned name to its producer and ask whether that producer writes the field.**
        //  * **A scalar live-out costs nothing new.**  `MIROp::MRet` already lowers to `LIROp::PASS`
        //    with `dest = 0` — *"返回值落 r0"* — and `r0` is `R_out`'s first register (§1.1), so the
        //    copy §3.4 asks for **is** that word.  The half that was missing was on the machine
        //    (`sim.rs`'s `is_retained_gpr` and §3.2 step (3)'s skip), not here.  This is the design's
        //    own accounting: the scalar copy is *"the existing pass-through"*.
        //  * **A field live-out costs one word.**  §5.2's measured refutation is why the field can be
        //    the live-out at all: *"every wave op writes one shared field in place, and a wave value's
        //    name is not a private copy … 8 of the 10 genuinely-live sites' live-out **is** the
        //    field"*.  The field is `R_work`; the walk restores it to the region's entry state; so a
        //    region whose returned value **is** that field has a value that does not survive the
        //    retreat unless it is copied first.
        //  * **The copy is placed immediately BEFORE each close word**, so it is *inside* the region,
        //    which is §3.4's word — *"before a region closes"* — and §3.2's: *"**inside** the region by
        //    the compiler"*.  On the one-close programs this tree emits, that is one word per program.
        //  * **A region with no live-out gets no copy.**  That matters for a landed witness rather than
        //    in principle: `sim.rs`'s `test_v4_a_real_program_round_trips_through_the_load_path`
        //    compiles a `wconv`/`watt`/`wpool` chain ending in `discard`, and requires the field at the
        //    end of the walk to be the field at the region's entry, bit for bit.  That program returns
        //    nothing, so nothing is live out of its region, so no copy is emitted and `R_out` stays
        //    unwritten — which is the state `finish_backward_walk` reads before it publishes anything.
        //
        //  ── WHY IT IS INSERTED HERE AND NOT EARLIER ──
        //
        //  The branch fix-ups below address words, so an insertion made *before* they are computed is
        //  counted by them for free; an insertion after would silently move every backward branch by
        //  one word.  `label_pos` / `fixups` therefore have to be shifted by the insertions, which is
        //  what `bump` does.
        // ══════════════════════════════════════════════════════════════════════════════════════════
        let live_out_is_the_field = (|| {
            let ret = mir_insts
                .iter()
                .rposition(|m| m.op == MIROp::MRet && !m.src1.is_empty())?;
            let name = mir_insts[ret].src1.as_str();
            let producer = (0..ret).rev().find(|&j| mir_insts[j].dest == name)?;
            let word = result[lir_at[producer]?].op;
            Some(writes_the_wave_field(word))
        })()
        .unwrap_or(false);
        if live_out_is_the_field {
            // §3.4's one word: `OP_WSHIFT 0x11`, zero rotation, retained-bank select.
            let copy = LIRInst {
                op: LIROp::WSHIFT,
                dest: 0,
                src1: 0,
                // §2.4's retained-bank select.  It rides in `rs2` rather than in `ws[3]`; the reason
                // is stated once on `WSHIFT_RETAIN_SELECT` above, and it is that `ws[3]` is a rotation
                // bit in the frozen `qis_rtl/**`.
                src2: WSHIFT_RETAIN_SELECT,
                // §3.4: *"with a zero rotation"* — the copy moves the field; it does not permute it.
                imm: 0,
                line: 0,
            };
            let mut shifted: Vec<LIRInst> = Vec::with_capacity(result.len() + 1);
            // `bump[i]` = how many copies were inserted at or before `result[i]`, i.e. the element
            // originally at `i` now sits at `i + bump[i]`.
            let mut bump: Vec<usize> = Vec::with_capacity(result.len() + 1);
            let mut delta = 0usize;
            for l in result.iter() {
                if l.op == LIROp::HLT {
                    shifted.push(copy.clone());
                    self.retention_words += 1;
                    delta += 1;
                }
                bump.push(delta);
                shifted.push(l.clone());
            }
            bump.push(delta);
            if delta == 0 {
                // No close word of the program's own: `QISEmitter::emit` appends the terminator after
                // every instruction it is handed, so the region's close is the end of this list and
                // that is where §3.4's copy belongs — still inside the region, still before the close.
                shifted.push(copy);
                self.retention_words += 1;
            } else {
                for v in label_pos.values_mut() {
                    *v += bump[*v];
                }
                for (idx, _, _) in fixups.iter_mut() {
                    *idx += bump[*idx];
                }
            }
            result = shifted;
        }
        // 分支/跳转偏移回填。偏移越界或标签不存在 = 硬报错, 绝不静默留 0
        // (留 0 的 JMP 会跳到"下一条", 静默改变控制流 —— 正是 C34/C37 那类缺陷的形状)。
        //
        // ── C40-补 (2026-10-02): 偏移改为 **字空间** ──
        // 原实现按"指令条数"算, 依据是 RTL 自己的注释 (qis_pipeline.v:909 "指令索引" /
        // :911 "单位为指令条数")。但 RTL 的**实现**是字寻址: if_pc_reg 对变长指令
        // 按字数步进 (qis_pipeline.v:300-302 的 if_len2 / if_is_wide3), 分支目标算的是
        // `ex_pc_snap + 1 + offset`, 其中 ex_pc_snap 就是那个字地址。
        // 变长指令集里"指令索引"根本无法在运行时换算成取指地址 —— 所以对硬件而言
        // 唯一自洽的口径是字位移 (RISC-V 用字节位移同理)。
        // 复现: 循环体内含 >12-bit 常量 (2 字宽 LONG_MSP) 时, 回边在 RTL 上跳过条件测试,
        // 循环永不退出 (真核 halted=0 / 2001 周期), 而 gold sim 正确返回 15000。
        // 因此: 标签表与偏移都改按**字**计 (LONG 形态占 2 字)。
        let mut word_at: Vec<u32> = Vec::with_capacity(result.len() + 1);
        let mut acc_words: u32 = 0;
        for l in result.iter() {
            word_at.push(acc_words);
            acc_words += QISEmitter::inst_words(l);
        }
        word_at.push(acc_words);   // 末尾哨兵: "程序结束"的字地址
        for (idx, label, line) in fixups {
            match label_pos.get(&label) {
                Some(&target) => {
                    let off = word_at[target] as i64 - (word_at[idx] as i64 + 1);
                    if !(-2048..=2047).contains(&off) {
                        self.errors.push(CompileError {
                            message: format!(
                                "branch offset {} (words) to label '{}' exceeds the 12-bit signed \
                                 range (-2048..=2047 words)",
                                off, label
                            ),
                            line,
                            col: 0,
                        });
                        continue;
                    }
                    result[idx].imm = (off as i32 & 0xFFF) as u32;
                }
                None => self.errors.push(CompileError {
                    message: format!(
                        "branch to unknown label '{}': no instruction in this program carries it",
                        label
                    ),
                    line,
                    col: 0,
                }),
            }
        }
        if self.scaffold_dropped > 0 {
            eprintln!(
                "[qslc] note: {} scaffold instruction(s) eliminated (no QIS2 semantic — non-error)",
                self.scaffold_dropped
            );
        }
        if dead_consts > 0 && std::env::var("QSL_DEBUG_LIR").is_ok() {
            eprintln!("[qslc] note: {} dead constant materialisation(s) eliminated", dead_consts);
        }
        if self.in_place_coalesced > 0 && std::env::var("QSL_DEBUG_LIR").is_ok() {
            eprintln!(
                "[qslc] note: {} `qft`/`qq` site(s) bound in place (rd == rs1: the only shape the \
                 machine's decode arm serves, DESIGN.md §2.2/§6.2)",
                self.in_place_coalesced
            );
        }
        // 逐条 LIR (含已回填的分支偏移) —— 核对"哪条指令落到哪个寄存器/跳到哪"时用这个。
        if std::env::var("QSL_DEBUG_LIR").is_ok() {
            for (i, l) in result.iter().enumerate() {
                let extra = match l.op {
                    LIROp::JMP | LIROp::BEQ | LIROp::BNE => {
                        let off = if l.imm & 0x800 != 0 { l.imm as i32 - 0x1000 } else { l.imm as i32 };
                        // 偏移是**字位移** (见 lower 的 C40-补 说明), 所以这里只能报位移本身,
                        // 不能再拿 LIR 下标去加 (那会印出一个不存在的"目标指令号")。
                        format!(" word_offset={}", off)
                    }
                    LIROp::LLI => format!(" imm=0x{:X}", l.imm),
                    _ => String::new(),
                };
                eprintln!(
                    "LIR {:2} | {:?} | rd={} rs1={} rs2={} imm={}{}",
                    i, l.op, l.dest, l.src1, l.src2, l.imm, extra
                );
            }
        }
        result
    }

    /// ══ V-4 FOLLOW-UP: the two opcodes whose machine arm serves ONLY the in-place shape ══
    ///
    /// `DESIGN.md` §2.2 gives `QFT` 0x04 and `QQ` 0x00 a **0-bit inverse only at `rd == rs1`**, and
    /// §6.2 makes the refusal at `rd != rs1` **permanent**: the forward write `gpr[rd] = gpr[rs1] · f`
    /// (and the copy `gpr[rd] = gpr[rs1]`) is a function of the source alone, so the destination's
    /// pre-value is destroyed, the forward pass never read it, and no state the arm could carry
    /// brings it back.  `sim.rs`'s `qft_arm_undo` / `qq_arm_undo` therefore fault (`status = 0xEE`)
    /// and **write nothing** -- and they are right to: "serving" that shape with a plausible value
    /// is the failure mode this machine refuses rather than commits.
    ///
    /// **So the site must not be in the emitted stream, and this is the one place that is
    /// decided** -- the only place where `rd` and `rs1` are actual register numbers.  It is a
    /// **register choice, not an inverse choice** (`DESIGN.md` §2.1: if the pass still selected an
    /// inverse per site, the design's novelty claim would be empty; V-4 deleted that machinery and
    /// nothing here restores it -- no inverse opcode is named).  When the source name's register is
    /// free from this index on, binding the destination name to that same register makes the
    /// encoded word `op rd, rd` -- the in-place shape **whose pre-value is the destination itself**,
    /// which is exactly why the arm serves it: `QFT` multiplies in place by `f = (imm % 8) + 1`
    /// (undone exactly by multiplying by `f⁻¹`, which exists because `f` is odd -- the arm's second
    /// refusal), and `QQ` is the identity (undone by nothing).
    ///
    /// **Measured before this fix** (`scripts/v4_end_to_end.py`, 2026-10-16, 72 rows = 18 programs
    /// × 2 operating points × 2 arms): **18 emitted `qft`/`qq` words at `rd != rs1`, every one of
    /// them faulting the machine** -- 16 `QFT` fault rows and 4 `QQ` fault rows, 40 rows clean.
    /// Every one of the 18 had a source that is read by the site and by nothing else, so every one
    /// of them is served by this binding rather than refused (`v4_mir_sites.json`).
    ///
    /// `last_ref` is the crate's own **loop-aware** lifetime (E8, above): a name whose live range
    /// intersects a loop has its last reference extended to the loop's end, so `last_ref[src] == idx`
    /// already implies the site is not inside a loop body that is re-entered -- the source cannot be
    /// overwritten on iteration `n` and read again on iteration `n + 1`.
    fn in_place_only_site(mir: &MIRInst) -> Option<(&str, &str)> {
        if mir.op != MIROp::MQop {
            return None;
        }
        if !matches!(mir.func.as_str(), "qft" | "qq") {
            return None;
        }
        if mir.dest == mir.src1 {
            return None;   // already the shape the arm serves: leave it exactly as it is
        }
        Some((mir.dest.as_str(), mir.src1.as_str()))
    }

    /// The diagnostic for a site that cannot be made in place.  It names the site (opcode, byte,
    /// destination, source, source line) and says which of the two reasons applies.
    fn unservable_site(mir: &MIRInst, why: &str) -> CompileError {
        let byte = match mir.func.as_str() {
            "qft" => "0x04",
            "qq" => "0x00",
            _ => "?",
        };
        CompileError {
            message: format!(
                "[LIR] refusing the '{}' site at line {} ({} rd='{}', rs1='{}'): the machine's {} \
                 decode arm has an inverse only at rd == rs1, so at rd != rs1 the forward write \
                 destroys the destination's pre-value and the arm faults (status 0xEE) instead of \
                 serving it -- `DESIGN.md` §2.2/§6.2 record that refusal as permanent. This \
                 compiler emits such a site IN PLACE by binding the destination and the source to \
                 one register -- a register choice, not an inverse choice, since no inverse opcode \
                 is selected (§2.1) -- but here it cannot: {}. The program is refused rather than \
                 emitted as a word the machine will refuse at run time.",
                mir.func, mir.line, byte, mir.dest, mir.src1, byte, why),
            line: mir.line,
            col: 0,
        }
    }

    /// Bind a `qft`/`qq` site's destination to its source's register so the emitted word is the
    /// in-place shape, or refuse with a diagnostic naming the site.  See `in_place_only_site`.
    ///
    /// Returns `Ok(true)` when the site was bound (or already shared one register), `Ok(false)`
    /// when the instruction is not such a site, and `Err` when the shape cannot be made in place.
    fn bind_in_place_only_site(&mut self, mir: &MIRInst, idx: usize)
        -> Result<bool, CompileError> {
        let (rd_name, rs_name) = match Self::in_place_only_site(mir) {
            Some(pair) => pair,
            None => return Ok(false),
        };
        // (1) the source's register is free from this index on iff this instruction is its last
        //     reference -- and because `last_ref` is loop-extended, that also excludes the case
        //     where a later pass over a loop body would read the result of an earlier one.
        let rs_reg: Option<u8> = if rs_name.is_empty() {
            // the empty name IS the zero register: `allocate("")` answers r0 unconditionally
            Some(0)
        } else if self.last_ref.get(rs_name).copied() == Some(idx) {
            self.free_expired(idx);
            match self.reg_map.get(rs_name).copied() {
                Some(r) => Some(r),
                // the source has no register yet: give it the one `allocate` would have chosen
                None => (0..16u8).find(|r| !self.reg_map.values().any(|&v| v == *r)),
            }
        } else {
            None
        };
        let rs_reg = match rs_reg {
            Some(r) => r,
            None => return Err(Self::unservable_site(
                mir,
                "the source still has live readers after the site, so moving the destination onto \
                 its register would destroy a value the program goes on to read (copy the source \
                 into a fresh name first, and let the site's source be that name)",
            )),
        };
        // (2) the destination: the zero register for an empty name (`allocate` returns 0 for it and
        //     no binding can change that), otherwise the register the allocator would give it --
        //     which is ours to choose while it has none
        let rd_reg: u8 = if rd_name.is_empty() {
            0
        } else {
            self.reg_map.get(rd_name).copied().unwrap_or(rs_reg)
        };
        if rd_reg != rs_reg {
            return Err(Self::unservable_site(
                mir,
                &format!("the destination is already bound to r{}, which is not the source's r{}",
                         rd_reg, rs_reg),
            ));
        }
        if !rs_name.is_empty() {
            self.reg_map.insert(rs_name.to_string(), rs_reg);
        }
        if !rd_name.is_empty() {
            self.reg_map.insert(rd_name.to_string(), rs_reg);
        }
        self.in_place_coalesced += 1;
        Ok(true)
    }

    fn lower_mir(&mut self, mir: &MIRInst, idx: usize) -> Result<Option<LIRInst>, CompileError> {
        // ── Reverse-operator admission (defect R1) ──
        // Every Bennett reverse operator is decided *before* the func lookup: a reverse op
        // carries the forward name in `func` (for classification/diagnostics), and the func
        // lookup used to come first, so MQftReverse{func:"qft"} hit the "qft" arm and emitted
        // the FORWARD instruction: injection was unobservable and semantically empty.
        //
        // **The decision is the ISA's, and after V-4 it is the only producer of it**: no compiler
        // path emits a reverse operator (V1_STANDALONE_ISA.md §4), so there is no second table for
        // the lowering to agree or disagree with.  What remains is the single opcode pair this
        // machine has.
        let mut ctrl: Option<LIROp> = None;
        if crate::mir::BennettPass::is_reverse_op(&mir.op) {
            // ── v1 §2.1: the decision belongs to the MACHINE's decode table ──
            //
            // After V-4 no compiler path emits a reverse operator at all, so the lowering's only
            // question is "does this ISA have an opcode for it" -- and the answer is the one pair
            // `qis_pkg.vh:52` allocates, OP_QFFT 0x02 / OP_QIFFT 0x03.  There is no table to consult
            // and no per-site selection to agree with: the two producers became one, and then zero.
            // (Both `isa_rev_ext` modes answered QIFFT for this pair before V-4 -- shipped at
            // `lir.rs:475`, extension at the deleted `inverse_lir_gated`'s first row -- so making it
            // unconditional preserves the behaviour of every surviving caller.)
            let decided: Option<LIROp> = match mir.op {
                MIROp::MQftReverse => Some(LIROp::QIFFT),
                _ => None,
            };
            match decided {
                Some(lir) => ctrl = Some(lir),
                None => {
                    let why = "reverse operator has no encoding in this ISA: the only (forward, \
                               inverse) opcode pair is QFFT 0x02 / QIFFT 0x03, and after V-4 the \
                               machine's decode arms are the inverse (DESIGN.md §2.1); lowering \
                               will not fall back to the forward operation";
                    return Err(CompileError {
                        message: format!("{} (op {:?}, func '{}', operand {})",
                            why, mir.op, mir.func, mir.imm),
                        line: mir.line,
                        col: 0,
                    });
                }
            }
        }
        // ── C37: 控制流按 **MIR op** 判定, 不按 func 名 ──
        // MBranch 的 func 字段装的是 then 标签 (不是指令名), 按名字查表会漏成 NOP;
        // 这正是"条件分支必须被发射"被判失败的机制。
        let ctrl = ctrl.or(match mir.op {
            MIROp::MJmp => Some(LIROp::JMP),      // 无条件跳转 (结构化控制流的回边/出口)
            MIROp::MBranch => Some(LIROp::BEQ),   // MIR 已取反: 条件 == 0 时跳到 else 标签
            MIROp::MRet => Some(LIROp::PASS),     // 返回值落 r0 (dest="" -> 寄存器 0)
            // ── R2-PRICED ──
            // The live-out copy.  Decided by `(op, func)` before the name table, for the same
            // reason every reverse operator is: its func is a marker, not an ISA name, and the
            // name lookup would either miss it or, worse, resolve it to a forward instruction.
            // `dest` carries the register slot the 512-bit field is copied into.
            MIROp::MWop if mir.func == "psi_save" => Some(LIROp::PSI_SAVE),
            MIROp::MWop if mir.func == "psi_restore" => Some(LIROp::PSI_RESTORE),
            _ => None,
        });
        let op = match ctrl {
            Some(o) => o,
            None => match mir.func.as_str() {
            "qq" => LIROp::QQ,
            "qft" => LIROp::QFT,
            "qwt" => LIROp::QWT,
            "qent" => LIROp::QENT,
            // ROUTE A2: XACC / WDOT / WSHIFT
            "wshift" => LIROp::WSHIFT,
            // R2-PRICED: the live-out copy.  Named here as well as in the `(op, func)` arm so a
            // hand-written MIR naming `psi_save` lowers the same way the pass emits it.
            "psi_save" => LIROp::PSI_SAVE,
            "psi_restore" => LIROp::PSI_RESTORE,
            // the ISA spelling. `wdot` is the compiler's OWN two-operand vector
            // dot product (HIROp::HWdot) and is deliberately not remapped.
            "wsum" => LIROp::WDOT,
            "xacc" => LIROp::XACC,
            "wconv" => LIROp::WCONV,
            "watt" => LIROp::WATT,
            "wpool" => LIROp::WPOOL,
            "wnorm" => LIROp::WNORM,
            "pass" => LIROp::PASS,
            "add" => LIROp::ADD,
            "mul" => LIROp::MUL,
            "max" => LIROp::MAX,
            "msp" => LIROp::MSP,
            "mrt" => LIROp::MRT,
            "mac" => LIROp::MAC,
            "mma" => LIROp::MMA,
            "ld" => LIROp::LD,
            "st" => LIROp::ST,
            "ttc" => LIROp::TTC,
            "ttm" => LIROp::TTM,
            "ttq" => LIROp::TTQ,
            "pop_poe" => LIROp::POP_POE,
            "pop_ptr" => LIROp::POP_PTR,
            "pop_pqc" => LIROp::POP_PQC,
            "emq" | "emq_rabi" => LIROp::EMQ_RABI,
            "emq_cpmg" => LIROp::EMQ_CPMG,
            "beq" => LIROp::BEQ,
            "bne" => LIROp::BNE,
            "jmp" => LIROp::JMP,
            "jal" => LIROp::JAL,
            "barrier" => LIROp::BARRIER,
            // GAP CLOSURE: wsync 是波场同步原语, 目标上就是屏障指令 (BARRIER),
            // 不是"无编码"的图形方言 —— 它必须真的发射, 而不是记为编码缺口降级为 NOP。
            "wsync" => LIROp::BARRIER,
            "hlt" => LIROp::HLT,
            "nop" => LIROp::NOP,
            "sec_hmac" => LIROp::SEC_HMAC,
            "sec_intent" => LIROp::SEC_INTENT,
            "sec_filter" => LIROp::SEC_FILTER,
            "pqc_kem" => LIROp::PQC_KEM,
            "pqc_sign" => LIROp::PQC_SIGN,
            "qkd_detect" => LIROp::QKD_DETECT,
            "hyb_hadd" => LIROp::HYB_HADD,
            "hyb_hmul" => LIROp::HYB_HMUL,
            "hyb_hmac" => LIROp::HYB_HMAC,
            "hyb_hpack" => LIROp::HYB_HPACK,
            "hyb_hunpack" => LIROp::HYB_HUNPACK,
            "hyb_h2log" => LIROp::HYB_H2LOG,
            "" => match mir.op {
                MIROp::MBarrier => LIROp::BARRIER,
                MIROp::MNop => LIROp::NOP,
                MIROp::MWvadd => LIROp::ADD,
                MIROp::MWvmul => LIROp::MUL,
                MIROp::MWvdiscard => LIROp::NOP,
                // ── C36: 常量物化不再是脚手架 ──
                // MLi 直接发 LONG_LI (0x80/subop 7): gpr[rd] = 载荷整字, 不依赖任何源寄存器。
                // 原缺陷: MLi 既在脚手架清单被丢弃、又落到 lower_mir 的兜底分支降级为 NOP,
                // 于是任何常量都从未进入产物 (实测 0xF1 imm=7: 值留在 NOP 的 imm 字段里)。
                MIROp::MLi => LIROp::LLI,
                _ => LIROp::NOP,
            },
            _ => {
                // GOLDEN ALIGN (Phase 1, anchor18): 前端领域方言占位. 向量/图形方言 op
                // (wtex/wgeo/wdot/wvconstruct/wvswiz/...) 无 PCU-QIS2 ISA 编码, 保持既有 NOP 占位:
                // 黄金语料 (test_sample/test_matmul/graphics_pipeline/vec_* 等) 与 lib 测试契约
                // 依赖 exit 0, 且 legacy .qis2 中本即 NOP 行 — 非静默丢弃 (指令保留为 NOP, 计入
                // LIR count). B 类真正未知调用由 HIR compile_call 硬报错 (原 HNop 静默蒸发);
                // Bennett clock 界标 (bennett.*) 亦为 NOP 占位. 兜底: 未知非空 func + 非占位 op = 硬报错.
                match mir.op {
                    MIROp::MWvnorm => LIROp::WNORM,
                    MIROp::MWvmul => LIROp::MUL,
                    MIROp::MWvadd => LIROp::ADD,
                    MIROp::MWvdiscard => LIROp::NOP,
                    MIROp::MWop
                    | MIROp::MWvconstruct
                    | MIROp::MWvswiz
                    | MIROp::MWdot
                    | MIROp::MWvcross
                    | MIROp::MWvlerp
                    | MIROp::MWvsat
                    | MIROp::MWvclamp
                    | MIROp::MWpmat
                    | MIROp::MWtex
                    | MIROp::RevMarker
                    | MIROp::RevEnd
                    | MIROp::CheckpointBarrier => LIROp::NOP,
                    _ if !mir.func.is_empty() => {
                        let resolved = match mir.func.as_str() {
                        // ROUTE A2: XACC / WDOT / WSHIFT -- the FALLBACK resolver needs
                        // these too. A name missing ONLY here lowers to the fallback default
                        // silently, and only for the programs that take this path.
                        "wshift" => LIROp::WSHIFT,
            // R2-PRICED: the live-out copy.  Named here as well as in the `(op, func)` arm so a
            // hand-written MIR naming `psi_save` lowers the same way the pass emits it.
            "psi_save" => LIROp::PSI_SAVE,
            "psi_restore" => LIROp::PSI_RESTORE,
                        "wsum" => LIROp::WDOT,
                        "xacc" => LIROp::XACC,
                        "wnorm2d" => LIROp::WNORM2D,
                        "wpool2d" => LIROp::WPOOL2D,
                        "verify" => LIROp::VERIFY,
                        "wconv2d" => LIROp::WCONV2D,
                        "wmix" => LIROp::WMIX,
                        "qrd" => LIROp::QRD,
                        "qrn" => LIROp::QRN,
                        "qsin" => LIROp::QSIN,
                        "qifft" => LIROp::QIFFT,
                        "qload" => LIROp::QLOAD,
                        "qphase" => LIROp::QPHASE,
                        "qenergy" => LIROp::QENERGY,
                        "qexp" => LIROp::QEXP,
                        "qfft" => LIROp::QFFT,
                        "mtr" => LIROp::MTR,
                        "nuke" => LIROp::NUKE,
                        "qcos" => LIROp::QCOS,
                        "mcl" => LIROp::MCL,
                        "mmv" => LIROp::MMV,
                        "mqx" => LIROp::MQX,
                        "ewmul" => LIROp::EWMUL,
                        "ewsum" => LIROp::EWSUM,
                        "lli" => LIROp::LLI,
                        "assert" => LIROp::ASSERT,
                        "dump" => LIROp::DUMP,
                        "ewadd" => LIROp::EWADD,
                        "qq" => LIROp::QQ,
                        "qft" => LIROp::QFT,
                        "qwt" => LIROp::QWT,
                        "qent" => LIROp::QENT,
                        "wconv" => LIROp::WCONV,
                        "watt" => LIROp::WATT,
                        "wpool" => LIROp::WPOOL,
                        "wnorm" => LIROp::WNORM,
                        "msp" => LIROp::MSP,
                        "mrt" => LIROp::MRT,
                        "mac" => LIROp::MAC,
                        "mma" => LIROp::MMA,
                        "ttc" => LIROp::TTC,
                        "ttm" => LIROp::TTM,
                        "ttq" => LIROp::TTQ,
                        "pop_poe" => LIROp::POP_POE,
                        "pop_ptr" => LIROp::POP_PTR,
                        "pop_pqc" => LIROp::POP_PQC,
                        "emq_rabi" => LIROp::EMQ_RABI,
                        "emq_cpmg" => LIROp::EMQ_CPMG,
                        "beq" => LIROp::BEQ,
                        "bne" => LIROp::BNE,
                        "jmp" => LIROp::JMP,
                        "jal" => LIROp::JAL,
                        "ld" => LIROp::LD,
                        "st" => LIROp::ST,
                        "pass" => LIROp::PASS,
                        "add" => LIROp::ADD,
                        "mul" => LIROp::MUL,
                        "max" => LIROp::MAX,
                        "hyb_h2log" => LIROp::HYB_H2LOG,
                        "hyb_hadd" => LIROp::HYB_HADD,
                        "hyb_hmul" => LIROp::HYB_HMUL,
                        "hyb_hmac" => LIROp::HYB_HMAC,
                        "hyb_hpack" => LIROp::HYB_HPACK,
                        "hyb_hunpack" => LIROp::HYB_HUNPACK,
                        "sec_hmac" => LIROp::SEC_HMAC,
                        "sec_intent" => LIROp::SEC_INTENT,
                        "sec_filter" => LIROp::SEC_FILTER,
                        "pqc_kem" => LIROp::PQC_KEM,
                        "pqc_sign" => LIROp::PQC_SIGN,
                        "qkd_detect" => LIROp::QKD_DETECT,
                        "barrier" => LIROp::BARRIER,
                        "nop" => LIROp::NOP,
                        "hlt" => LIROp::HLT,
                            _ => { self.encoding_gaps.push((mir.func.clone(), mir.line)); LIROp::NOP }
                        };
                        resolved
                    }
                    _ => LIROp::NOP,
                }
            }
            }
        };

        // GOLDEN ALIGN (Phase 1): 寄存器溢出 = 硬报错 (原 WARNING+静默丢弃)
        let dest = self.allocate(&mir.dest, idx).ok_or_else(|| CompileError {
            message: format!(
                "register overflow (max 16 GPRs): variable '{}' cannot be allocated",
                mir.dest
            ),
            line: mir.line,
            col: 0,
        })?;
        let src1 = self.allocate(&mir.src1, idx).ok_or_else(|| CompileError {
            message: format!(
                "register overflow (max 16 GPRs): variable '{}' cannot be allocated",
                mir.src1
            ),
            line: mir.line,
            col: 0,
        })?;
        let src2 = self.allocate(&mir.src2, idx).ok_or_else(|| CompileError {
            message: format!(
                "register overflow (max 16 GPRs): variable '{}' cannot be allocated",
                mir.src2
            ),
            line: mir.line,
            col: 0,
        })?;

        let imm32 = mir.imm as u32;
        // GOLDEN ALIGN (宽发射): imm>12-bit 且 op 无 LONG 形态 → 硬报错 (不静默截断)
        if imm32 > 0xFFF && long_subop(op).is_none() {
            return Err(CompileError {
                message: format!(
                    "immediate 0x{:X} exceeds 12-bit range for '{}' (no wide/LONG form); max 0xFFF",
                    imm32,
                    lir_op_name(op)
                ),
                line: mir.line,
                col: 0,
            });
        }
        Ok(Some(LIRInst {
            op,
            dest,
            src1,
            src2,
            imm: imm32,
            line: mir.line,
        }))
    }
}

/// GOLDEN ALIGN (宽发射): 有 LONG 形态的 op → 2-word 变长子码 (opcode 0x80 + subop)
/// subop 真值取自 qis_rtl/qis_pipeline.v 的解码臂 (0..5)、sim.rs 的 load_qis_binary、
/// 与第二实现 isa_ref.py 的 decode —— 三方一致。
fn long_subop(op: LIROp) -> Option<u8> {
    match op {
        LIROp::MSP => Some(0),
        LIROp::QFT => Some(1),
        LIROp::QWT => Some(2),
        LIROp::TTC => Some(3),
        LIROp::EMQ_RABI => Some(4),
        LIROp::WATT => Some(5),
        // LIROp::LLI => Some(7),   // 见下方说明: 降级层已不再发射 LLI
        _ => None,
    }
}

/// LLI (opcode 0x80 / subop 7) 的编解码路径**保留**在这里, 但降级层已不使用它 ——
/// 因为 RTL 的解码器把 subop 7 判为非法 (qis_rtl/qis_decoder.v:538 的 default 臂)。
/// 保留原因: (a) 格式已写入容器规范, 删掉会让既有 .qis2 无法反汇编;
/// (b) 若将来 RTL 补上 GW_LI 臂, 只需把 MLi 的降级改回这一条即可。
/// 常量物化现在走 TTC 零种子 + MSP (见 lower() 里的 C36 修订说明)。
pub const LLI_SUBOP: u8 = 7;

fn lir_op_name(op: LIROp) -> &'static str {
    match op {
        // ROUTE A2: XACC / WDOT / WSHIFT -- names for the printer, so `lir_op_name`
        // round-trips what the string tables above accept.
        LIROp::WSHIFT => "wshift",
    LIROp::PSI_SAVE => "psi_save",
    LIROp::PSI_RESTORE => "psi_restore",
        LIROp::WDOT => "wdot",
        LIROp::XACC => "xacc",
        LIROp::WNORM2D => "wnorm2d",
        LIROp::WPOOL2D => "wpool2d",
        LIROp::VERIFY => "verify",
        LIROp::WCONV2D => "wconv2d",
        LIROp::WMIX => "wmix",
        LIROp::QRD => "qrd",
        LIROp::QRN => "qrn",
        LIROp::QSIN => "qsin",
        LIROp::QIFFT => "qifft",
        LIROp::QLOAD => "qload",
        LIROp::QPHASE => "qphase",
        LIROp::QENERGY => "qenergy",
        LIROp::QEXP => "qexp",
        LIROp::QFFT => "qfft",
        LIROp::MTR => "mtr",
        LIROp::NUKE => "nuke",
        LIROp::QCOS => "qcos",
        LIROp::MCL => "mcl",
        LIROp::MMV => "mmv",
        LIROp::MQX => "mqx",
        LIROp::EWMUL => "ewmul",
        LIROp::EWSUM => "ewsum",
        LIROp::LLI => "lli",
        LIROp::ASSERT => "assert",
        LIROp::DUMP => "dump",
        LIROp::EWADD => "ewadd",
        LIROp::QQ =>"qq", LIROp::QFT =>"qft", LIROp::QWT =>"qwt", LIROp::QENT =>"qent",
        LIROp::WCONV =>"wconv", LIROp::WATT =>"watt", LIROp::WPOOL =>"wpool", LIROp::WNORM =>"wnorm",
        LIROp::WSCALE_INV =>"wscale_inv", LIROp::UNPOOL =>"unpool",
        LIROp::SUB =>"sub", LIROp::QFT_INV =>"qft_inv",
        LIROp::MSP =>"msp", LIROp::MRT =>"mrt", LIROp::MAC =>"mac", LIROp::MMA =>"mma",
        LIROp::TTC =>"ttc", LIROp::TTM =>"ttm", LIROp::TTQ =>"ttq",
        LIROp::POP_POE =>"pop_poe", LIROp::POP_PTR =>"pop_ptr", LIROp::POP_PQC =>"pop_pqc",
        LIROp::EMQ_RABI =>"emq_rabi", LIROp::EMQ_CPMG =>"emq_cpmg",
        LIROp::BEQ =>"beq", LIROp::BNE =>"bne", LIROp::JMP =>"jmp", LIROp::JAL =>"jal",
        LIROp::LD =>"ld", LIROp::ST =>"st",
        LIROp::PASS =>"pass", LIROp::ADD =>"add", LIROp::MUL =>"mul", LIROp::MAX =>"max",
        LIROp::HYB_H2LOG =>"hyb_h2log", LIROp::HYB_HADD =>"hyb_hadd", LIROp::HYB_HMUL =>"hyb_hmul",
        LIROp::HYB_HMAC =>"hyb_hmac", LIROp::HYB_HPACK =>"hyb_hpack", LIROp::HYB_HUNPACK =>"hyb_hunpack",
        LIROp::SEC_HMAC =>"sec_hmac", LIROp::SEC_INTENT =>"sec_intent", LIROp::SEC_FILTER =>"sec_filter",
        LIROp::PQC_KEM =>"pqc_kem", LIROp::PQC_SIGN =>"pqc_sign", LIROp::QKD_DETECT =>"qkd_detect",
        LIROp::BARRIER =>"barrier", LIROp::NOP =>"nop", LIROp::HLT =>"hlt",
    }
}

pub struct QISEmitter;

const QIS2_MAGIC: &[u8; 4] = b"QIS2";

#[derive(Debug, Clone)]
pub struct SymbolTable {
    pub symbols: Vec<Symbol>,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub offset: u32,
    pub kind: SymbolKind,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SymbolKind {
    Function,
    GlobalVar,
    LocalVar,
    Label,
}

/// Lower a MIR slice and emit it as a QIS2 binary.  Returns the byte count.
///
/// Exists so that a pass which rewrites MIR (the Bennett pass) can be observed **in an
/// artifact** and not only in a unit test: `qslc bennett --emit-qis2` uses this, and the
/// resulting binary is runnable with `qslc sim`.  Before it, the pass's output was computed
/// and discarded, so no path in the repository could show that injection had any effect.
///
/// `isa_rev_ext` selects the opt-in inverse surface.  The public entry point below defaults it
/// to `false`, so every existing caller keeps the shipped-ISA stream byte for byte.
pub fn emit_mir_program_ext(mir: &[MIRInst], filename: &str, isa_rev_ext: bool)
    -> Result<usize, String> {
    let mut builder = LIRBuilder::new();
    builder.isa_rev_ext = isa_rev_ext;
    let lir = builder.lower(mir);
    if !builder.errors.is_empty() {
        let msgs: Vec<String> = builder.errors.iter().map(|e| e.message.clone()).collect();
        return Err(format!("lowering failed: {}", msgs.join("; ")));
    }
    let bytes = QISEmitter::emit(&lir, filename)?;
    Ok(bytes.len())
}

/// ── R2: the lowering entry point that used to know about the snapshot pair ──
///
/// **The `r2` parameter is inert after V-4** and is kept only so every caller and every instrument
/// keeps working unchanged: `MWconvReverse` is now refused in *both* modes, because no compiler path
/// emits a reverse operator at all and the machine's decode arms are the inverse (`DESIGN.md`
/// §2.1/§2.2).  This entry point is therefore `emit_mir_program_ext` by construction.
pub fn emit_mir_program_r2(mir: &[MIRInst], filename: &str, isa_rev_ext: bool, r2: bool)
    -> Result<usize, String> {
    let mut builder = LIRBuilder::new();
    builder.isa_rev_ext = isa_rev_ext;
    let _ = r2;   // inert after V-4: the snapshot arm's emitter is gone
    let lir = builder.lower(mir);
    if !builder.errors.is_empty() {
        let msgs: Vec<String> = builder.errors.iter().map(|e| e.message.clone()).collect();
        return Err(format!("lowering failed: {}", msgs.join("; ")));
    }
    let bytes = QISEmitter::emit(&lir, filename)?;
    Ok(bytes.len())
}

pub fn emit_mir_program(mir: &[MIRInst], filename: &str) -> Result<usize, String> {
    emit_mir_program_ext(mir, filename, false)
}

impl QISEmitter {
    /// GOLDEN ALIGN (write failure contract): 写盘失败必须上报给调用方 ——
    /// 原实现用 `let _ = std::fs::write(...)` 吞掉错误, 编译器照报"编译成功"。
    /// 返回 Err(消息) 时调用方 (lib.rs) 把它变成编译错误。
    pub fn emit(insts: &[LIRInst], filename: &str) -> Result<Vec<u8>, String> {
        let mut binary = Vec::new();
        binary.extend_from_slice(QIS2_MAGIC);

        // GOLDEN ALIGN (binary integrity contract): 版本字必须**声明**产物已经带校验和,
        // 否则加载侧按 "legacy, 只做结构校验" 处理 —— 校验和写了却从不被验证。
        // 真值: sim.rs 的 load_qis_binary 只在 version >= 0x0300 时验证;
        // 第二实现的解码器 qis2.py 有同一常量 CHECKSUM_MIN_VERSION = 0x0300。
        // 原实现写 0x0200 而正文里已经带 4 字节校验和尾部 => 所有编译器产物都绕过了校验
        // (实测: 截断 4 字节 / 位翻转 后 sim 照样 exit 0 "加载成功")。
        let version: u16 = 0x0300;
        binary.extend_from_slice(&version.to_le_bytes());

        // GOLDEN ALIGN (宽发射): n = 总字数 (含 LONG 载荷字; 旧 1:1 不变)
        let n_words = insts.iter().map(|i| Self::inst_words(i)).sum::<u32>();
        binary.extend_from_slice(&n_words.to_le_bytes());

        let entry_point: u64 = 0;
        binary.extend_from_slice(&entry_point.to_le_bytes());

        let mut sym_table = SymbolTable { symbols: Vec::new() };
        Self::build_symbol_table(insts, &mut sym_table);

        let _inst_data_offset: u32 = 4 + 2 + 4 + 8;
        let mut inst_data = Vec::new();
        for inst in insts {
            inst_data.extend_from_slice(&Self::encode_inst(inst));
        }

        let hlt = LIRInst { op: LIROp::HLT, dest: 0, src1: 0, src2: 0, imm: 0, line: 0 };
        inst_data.extend_from_slice(&Self::encode_inst(&hlt));

        binary.extend_from_slice(&inst_data);

        let symbol_count = sym_table.symbols.len() as u32;
        binary.extend_from_slice(&symbol_count.to_le_bytes());

        for sym in &sym_table.symbols {
            let name_len = sym.name.len() as u8;
            binary.push(name_len);
            binary.extend_from_slice(sym.name.as_bytes());
            binary.extend_from_slice(&sym.offset.to_le_bytes());
            binary.push(sym.kind as u8);
        }

        let debug_info_offset: u32 = 0;
        binary.extend_from_slice(&debug_info_offset.to_le_bytes());

        let checksum: u32 = binary.iter().map(|&b| b as u32).sum();
        binary.extend_from_slice(&checksum.to_le_bytes());

        if !filename.is_empty() {
            std::fs::write(filename, &binary)
                .map_err(|e| format!("{} ({} bytes)", e, binary.len()))?;
        }

        Ok(binary)
    }

    fn build_symbol_table(insts: &[LIRInst], sym_table: &mut SymbolTable) {
        // entry point
        sym_table.symbols.push(Symbol {
            name: "entry_point".to_string(),
            offset: 0,
            kind: SymbolKind::Function,
        });
        // HLT / end label
        let end_offset = (insts.iter().map(|i| Self::inst_words(i)).sum::<u32>().saturating_add(1) * 4) as u32;
        sym_table.symbols.push(Symbol {
            name: "_end".to_string(),
            offset: end_offset,
            kind: SymbolKind::Label,
        });
    }

    /// 一条 LIR 指令占几个**字** (而非几条指令)。
    ///   * LLI 恒 2 字;
    ///   * EWOP (0xD0/D1/D2) 恒 2 字 —— 见 `encode_inst` 里的 C47 说明;
    ///   * 其余只有 imm>12-bit 的 LONG 族才带载荷字。
    /// 分支偏移按**字**计 (见 `lower` 里的 C40-补 说明), 所以这个函数同时被 `lower`
    /// 用来算字地址, 也被产物头部字数与符号表偏移使用。
    pub(crate) fn inst_words(inst: &LIRInst) -> u32 {
        if inst.op == LIROp::LLI { return 2; }
        if matches!(inst.op, LIROp::EWADD | LIROp::EWMUL | LIROp::EWSUM) { return 2; }
        if inst.imm > 0xFFF && long_subop(inst.op).is_some() { 2 } else { 1 }
    }

    /// EWOP 是 **8B 定长 (2 字)** 的族 —— 真值: `qis_rtl/qis_pkg.vh:161-166`
    /// ("8B 定长 (2 字): b0=opcode, b1=src_a[5:0], b2=dst[2:0], b3=src_b[5:0], + imm32")
    /// 与 `qis_rtl/qis_pipeline.v:299-302` 的取指步进 (`if_is_ewop` → PC+2)。
    /// 编译器此前把它当**1 字**发射, 于是真核每遇到一条 EWOP 就少取一条指令。
    ///
    /// 实测 (决定性, 最小复现): `t tc; msp r1,#7; ewmul r2,r1,r1; msp r3,#5; barrier; hlt`
    ///   真核 A 组 (无 EWMUL): gpr3 = 5    B 组 (含 EWMUL): gpr3 = **0**
    ///   => 紧随 EWOP 的那条指令被吞掉。语料里 `test_graphics_pipeline.qs` 含 5 条 EWOP。
    ///
    /// 修法: 按规格发 2 字 —— 控制字 (op/rd/rs1/rs2/imm12, 与通用布局一致) + 载荷字。
    /// 真核的 EWOP 执行单元 (`qis_wave_unit.v`) 在整个波场上运算、由 `ewop_op` 限定符
    /// 选择, **不读**这两个操作数字段, 也不读载荷字; 因此补一个载荷字既满足长度,
    /// 又不改变语义。
    fn encode_inst(inst: &LIRInst) -> Vec<u8> {
        debug_assert!(inst.dest < 16 && inst.src1 < 16 && inst.src2 < 16,
            "QIS2 instruction fields only support 4-bit register indices");
        if matches!(inst.op, LIROp::EWADD | LIROp::EWMUL | LIROp::EWSUM) {
            let op_val = inst.op as u32;
            let word = (op_val & 0xFF)
                | ((inst.dest as u32 & 0xF) << 8)
                | ((inst.src1 as u32 & 0xF) << 12)
                | ((inst.src2 as u32 & 0xF) << 16)
                | ((inst.imm & 0xFFF) << 20);
            let mut out = word.to_le_bytes().to_vec();
            out.extend_from_slice(&inst.imm.to_le_bytes());   // 载荷字 (真核按长度跳过)
            return out;
        }
        // LLI 恒走宽形态: 窄码位 0xB7 在模拟器/RTL/第二实现三处都没有解码臂。
        if inst.op == LIROp::LLI || inst.imm > 0xFFF {
            // GOLDEN ALIGN (宽发射): 2-word WIDE (opcode 0x80, subop; 载荷 = imm32 整字)
            let sub = long_subop(inst.op).expect("wide imm on op without LONG form must be rejected earlier");
            let ctrl = 0x80u32
                | ((inst.dest as u32 & 0xF) << 8)
                | ((inst.src1 as u32 & 0xF) << 12)
                | ((sub as u32) << 16);
            let mut out = ctrl.to_le_bytes().to_vec();
            out.extend_from_slice(&inst.imm.to_le_bytes());
            out
        } else {
            let op_val = inst.op as u32;
            let word = (op_val & 0xFF)
                | ((inst.dest as u32 & 0xF) << 8)
                | ((inst.src1 as u32 & 0xF) << 12)
                | ((inst.src2 as u32 & 0xF) << 16)
                | ((inst.imm & 0xFFF) << 20);
            word.to_le_bytes().to_vec()
        }
    }
}

impl From<SymbolKind> for u8 {
    fn from(k: SymbolKind) -> Self {
        match k {
            SymbolKind::Function => 0,
            SymbolKind::GlobalVar => 1,
            SymbolKind::LocalVar => 2,
            SymbolKind::Label => 3,
        }
    }
}

pub const LAT_BEQ: u32 = 1;
pub const LAT_BNE: u32 = 1;
pub const LAT_JMP: u32 = 1;
pub const LAT_JAL: u32 = 1;
