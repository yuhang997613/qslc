use crate::error::CompileError;
use crate::hir::{HIRInst, HIROp};
// V-4: `LIROp` is no longer named by any non-test code in this module (the encodability tables
// that did are deleted), so the import lives in the test module where it is still used.
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MIROp {
    MLi,
    MQop,
    MWop,
    MMop,
    MTop,
    MBarrier,
    MJmp,
    MBranch,
    MRet,
    MNop,
    MWvconstruct,
    MWvswiz,
    MWdot,
    MWvcross,
    MWvnorm,
    MWvlerp,
    MWvsat,
    MWvclamp,
    MWvmul,
    MWvadd,
    MWvdiscard,
    MWpmat,
    MWtex,
    // ── Bennett 逆算子 (R 类, 无损, 论文 §3.5/§4.1) ──
    MQqReverse,
    MQftReverse,
    MQwtReverse,
    MQentReverse,
    MWconvReverse,
    MWattReverse,
    MWnormReverse,
    MEmqRabiReverse,
    MEmqCpmgReverse,
    MWvaddReverse,
    // ── Bennett 近似逆算子 (S 类, 带界 ε, 论文 §3.5/§4.3) ──
    MWpoolReverse,
    MMspReverse,
    MMrtReverse,
    MMacReverse,
    MMmaReverse,
    MMulReverse,
    MTtcReverse,
    MTtmReverse,
    MTtqReverse,
    // ── Bennett clock 界标与屏障 (论文 §4.3 Fig.4, §app:injector_detail) ──
    CheckpointBarrier,
    RevMarker,
    RevEnd,
}

#[derive(Debug, Clone)]
pub struct MIRInst {
    pub op: MIROp,
    pub dest: String,
    pub src1: String,
    pub src2: String,
    pub imm: i32,
    /// **标签声明**: 本条指令就是该标签的落点 (跳转目标)。由标签合并 pass 填入。
    pub label: String,
    /// **跳转目标**: 仅 MJmp/MBranch 使用 —— 这是"跳到哪个标签", 不是"谁落在这里"。
    /// 两者分开是 E8 的前提: 循环头标签必须能落在**条件分支自己**身上,
    /// 否则回边会跳过条件测试 (实测死循环, 回边 332 次而非 3 次)。
    pub target: String,
    pub line: usize,
    pub func: String,
    /// Bennett 软可逆 (S 类) 逆算子的误差界 ε; R 类与非逆算子恒为 0.0 (论文 §4.3).
    pub epsilon: f64,
}

impl MIRInst {
    pub fn new(op: MIROp) -> Self {
        MIRInst {
            op,
            dest: String::new(),
            src1: String::new(),
            src2: String::new(),
            imm: 0,
            label: String::new(),
            target: String::new(),
            line: 0,
            func: String::new(),
            epsilon: 0.0,
        }
    }
}

/// GOLDEN ALIGN (变长/宽发射前置, anchor18): 字面量 → imm 前送 — 读 imm 的内建函数族,
/// 末参为数字字面量时置入 imm (取代历史"imm=参数个数"占位, 见 Phase1 诚实负面);
/// 字面量不再注册化 (src 位留空). 非 imm 函数族 (qq/qent/mac 等, 字面量=操作数值) 维持旧行为.
/// C28 修复: 字面量 → 立即数位模式的**精确**转换.
///   原实现把大整数当小数走 Q8.8 路径, 而 Rust 的浮点转整是**饱和**的:
///   qwt(b, 3584909441) 曾静默变成 qwt(b, 2147483647) === i32::MAX, 无任何诊断.
///   现在:
///     * 整数文本: i64 精确解析, 允许 [-2^31, 2^32-1], 以 32 位位模式存放
///       (目标载荷是 32 位整字, u32 全域可表示);
///     * 小数文本: Q8.8 定点折算, 必须落在 i32 可表示区间;
///     * 越界返回 None, 由调用方给出诊断, 绝不饱和也绝不变成 0.
fn literal_imm(raw: &str) -> Option<i32> {
    let is_int_text = !raw.contains('.') && !raw.contains('e') && !raw.contains('E');
    if is_int_text {
        let v: i64 = raw.parse().ok()?;
        if v >= i32::MIN as i64 && v <= 0xFFFF_FFFF { Some(v as i32) } else { None }
    } else {
        let f: f64 = raw.parse().ok()?;
        let q = (f * 256.0).round();
        if q >= i32::MIN as f64 && q <= i32::MAX as f64 { Some(q as i32) } else { None }
    }
}

fn call_fields(args: &[String], temps: &HashMap<String, i32>) -> (String, String, i32) {
    // F1 修复: qrn 的重整化率是编码字段 imm[7:0] (qis_qext.v:36 与 sim.rs 的 QRN
    // 都取 imm 低 8 位做除数), 必须像 qft/qwt 一样把末参字面量前送到 imm ——
    // 否则 imm 退化成参数个数, qrn(a, 2) 与 qrn(a, 4) 会算出同一个率 (实测都是 3)。
    let head = args.first().map(|s| s.as_str());
    let fwd = matches!(
        head,
        Some("wconv" | "watt" | "wpool" | "msp" | "mrt" | "mma" | "ttc" | "qft" | "qwt"
            | "emq" | "emq_rabi" | "pop_poe" | "pop_ptr" | "qrn")
    );
    // P0 定案 (2026-10-08): qrn 的率就是编码字段 imm[7:0] (SSOT qis_pkg.vh:62 "rate 为操作数字段";
    // qis_qext.v:36 与 sim.rs QRN 都取 imm 低 8 位做除数)。ISA 对"省略率"没有定义 —— 硬件只有
    // 一条"未指定"编码: imm[7:0] == 0 ⇒ rate 1。因此当率取不到字面量时, 前端必须落到这条
    // 未指定编码 (imm = 0), 而不能拿 `imm = args.len()` (=2, 连内建名都算作操作数的产物) 当率:
    // 那会让 `qrn(f)` 静默变成"除以 2", 与硬件默认相反且无任何 ISA 依据。
    let is_qrn = matches!(head, Some("qrn"));
    let n = args.len();
    let mut src1 = args.get(1).cloned().unwrap_or_default();
    let mut src2 = args.get(2).cloned().unwrap_or_default();
    let mut imm = n as i32;   // 历史缺省: 参数个数 (无字面量调用, 语料既有语义保持)
    if fwd {
        // 末参字面量 → imm: 直接数字, 或经 HLi %临时 定义 (HConst 别名丢失修复: %临时值在此解析)
        let lit: Option<i32> = args.last().and_then(|s| {
            literal_imm(s).or_else(|| temps.get(s).copied())
        });
        if let Some(v) = lit {
            imm = v;
            if n == 3 { src2 = String::new(); }
            else if n == 2 { src1 = String::new(); }
        } else if is_qrn {
            // 率缺省 (或率不是可解析的字面量) ⇒ ISA 的未指定编码, 与硬件默认 (rate 1) 一致。
            imm = 0;
        }
    }
    (src1, src2, imm)
}

pub struct MIRBuilder;

impl MIRBuilder {
    /// GOLDEN ALIGN (lowering failure contract): 返回 (指令, 诊断)。
    /// 原缺陷: 未处理的 HIROp 落到通配分支被静默丢弃 —— 源程序里的操作在降级阶段蒸发,
    /// 编译照样成功、产物照样生成。
    pub fn lower(hir_insts: &[HIRInst]) -> (Vec<MIRInst>, Vec<CompileError>) {
        use std::collections::HashMap;
        let mut result = Vec::new();
        let mut errors: Vec<CompileError> = Vec::new();
        let mut temps: HashMap<String, i32> = HashMap::new();  // %临时 HLi 值表 (字面量前送)
        // GAP CLOSURE (lane expansion): 向量值的静态车道绑定。
        // 目标机没有向量单元, 因此向量不是"一个寄存器里的值", 而是若干标量车道的命名集合:
        // 构造与置换在编译期消失, 其余运算展开成已编码指令的序列 (MAC/MUL/ADD/取负)。
        let mut lanes: HashMap<String, Vec<String>> = HashMap::new();
        // C20 修复前置: let/赋值在 HIR 里是一条 HConst 别名 (值 -> 名字), 原实现不发射任何东西,
        // 于是被绑定的名字永远没有定义指令 —— 读到的是未初始化寄存器, 而且没有任何诊断。
        // 这里先把别名关系收集起来, 降级完成后再按需物化。
        let mut li_cache: HashMap<i32, String> = HashMap::new();   // 常量物化缓存 (值 -> 寄存器名)
        let mut aliases: HashMap<String, (String, usize)> = HashMap::new();
        for hir in hir_insts {
            if matches!(hir.op, HIROp::HConst) && !hir.result.is_empty() && !hir.args.is_empty() {
                let src = hir.args[0].clone();
                if src != hir.result && !src.starts_with("fn.") && src.parse::<i64>().is_err() {
                    aliases.insert(hir.result.clone(), (src, hir.line));
                }
            }
        }
        let dbg = std::env::var("QSL_DEBUG_LANES").is_ok();
        for hir in hir_insts {
            if dbg { eprintln!("HIR {:?} args={:?} -> {}", hir.op, hir.args, hir.result); }
            MIRBuilder::lower_one(hir, &mut result, &mut temps, &mut lanes, &aliases, &mut li_cache, &mut errors);
            if dbg { eprintln!("   lanes now: {:?}", lanes.keys().collect::<Vec<_>>()); }
        }
        MIRBuilder::materialise_aliases(&mut result, &aliases, &temps, &mut li_cache);
        // C34: 标签标记只用于给出跳转落点。把它**合并到其后第一条真实指令**上并删除标记本身,
        // 这样 MIR 的条目编号不变 —— 否则插入标记会改变寄存器分配的生存期, 扰动无关程序的产物。
        {
            let mut out: Vec<MIRInst> = Vec::new();
            let mut pending = String::new();
            for inst in result.into_iter() {
                // MNop 标记就是"标签声明"。C34 的教训: MJmp/MBranch 过去把**跳转目标**装在
                // 同一个 label 字段里, 于是它们既不能当声明点、又不能被合并 —— 回边于是消失。
                // 现在跳转目标在 target 字段, label 只表示"谁落在这里", 分支也能携带标签。
                if inst.op == MIROp::MNop && !inst.label.is_empty() && inst.target.is_empty() {
                    pending = inst.label.clone();
                    continue;
                }
                let mut it = inst;
                if !pending.is_empty() && it.label.is_empty() {
                    it.label = pending.clone();
                    pending.clear();
                }
                out.push(it);
            }
            // C35: 程序末尾的标签(典型是 if/else 的 end label)没有“下一条真实指令”
            // 可合并；丢掉它会让 JMP end 变成 unknown label。保留一个带 label 的
            // MNop 作为跳转落脚点——它本身不写寄存器，不会改变数据流语义。
            if !pending.is_empty() {
                out.push(MIRInst {
                    op: MIROp::MNop,
                    label: pending.clone(),
                    line: 0,
                    ..MIRInst::new(MIROp::MNop)
                });
            }
            result = out;
        }
        if std::env::var("QSL_DEBUG_MIR").is_ok() {
            let ops: Vec<String> = result.iter().map(|m| format!("{:?}{}", m.op,
                if m.label.is_empty() { String::new() } else { format!("@{}", m.label) })).collect();
            eprintln!("MIR: {}", ops.join(" "));
        }
        // 逐条 MIR (含操作数) —— 定位"哪条指令没进产物/进了哪个寄存器"时用这个。
        if std::env::var("QSL_DEBUG_MIR_FULL").is_ok() {
            for (i, m) in result.iter().enumerate() {
                eprintln!(
                    "MIR {:2} | {:?}{}{} | dest='{}' src1='{}' src2='{}' imm={} func='{}' line={}",
                    i, m.op,
                    if m.label.is_empty() { String::new() } else { format!("@{}", m.label) },
                    if m.target.is_empty() { String::new() } else { format!("->{}", m.target) },
                    m.dest, m.src1, m.src2, m.imm, m.func, m.line
                );
            }
        }
        (result, errors)
    }

    /// 登记车道: 同时登记"被别名指向的名字", 这样 let 绑定的向量与其临时值都能查到车道。
    fn insert_lanes(lanes: &mut HashMap<String, Vec<String>>,
                    aliases: &HashMap<String, (String, usize)>, name: &str, ls: Vec<String>) {
        if std::env::var("QSL_DEBUG_LANES").is_ok() {
            eprintln!("INSERT_LANES {} <- {:?} (aliases: {:?})", name, ls, aliases.keys().collect::<Vec<_>>());
        }
        lanes.insert(name.to_string(), ls.clone());
        for (alias_name, (src, _)) in aliases.iter() {
            if src == name {
                lanes.insert(alias_name.clone(), ls.clone());
            }
        }
    }

    /// 穿透别名链查找车道 (let 绑定的是别名, 车道挂在被绑定的临时值上)。
    fn lanes_of<'a>(lanes: &'a HashMap<String, Vec<String>>,
                    aliases: &HashMap<String, (String, usize)>, name: &str) -> Option<&'a Vec<String>> {
        let mut cur = name.to_string();
        for _ in 0..8 {
            if let Some(v) = lanes.get(&cur) {
                return Some(v);
            }
            match aliases.get(&cur) {
                Some((src, _)) if *src != cur => cur = src.clone(),
                _ => return None,
            }
        }
        None
    }

    /// C20 修复: 只在使用方需要寄存器操作数的位置上物化别名 (PASS, 0x90, 已有编码与语义),
    /// 整数组语义的波场运算 (WCONV/WATT/WPOOL/WNORM/BARRIER) 不需要, 从而不改变波场程序的产物。
    /// C24 修复: 别名源可能是**编译期常量** (字面量 let 被优化器折叠进 temps)。
    /// 此时不能发 PASS —— 那个"源寄存器"根本不存在 (实测 mul(5,5) 读未写寄存器算出 0)。
    /// 正确做法是把常量直接物化到该名字上: 零种子 + MSP。
    fn materialise_aliases(result: &mut Vec<MIRInst>, aliases: &HashMap<String, (String, usize)>,
                           temps: &HashMap<String, i32>, li_cache: &mut HashMap<i32, String>) {
        fn reads_register(func: &str) -> bool {
            !matches!(func, "wconv" | "watt" | "wpool" | "wnorm" | "wsync" | "barrier" | "")
        }
        fn resolve(name: &str, aliases: &HashMap<String, (String, usize)>) -> Option<(String, usize)> {
            let mut cur = name.to_string();
            for _ in 0..8 {
                match aliases.get(&cur) {
                    Some((src, line)) if *src != cur => {
                        if aliases.contains_key(src) {
                            cur = src.clone();
                        } else {
                            return Some((src.clone(), *line));
                        }
                    }
                    _ => return None,
                }
            }
            None
        }
        let old = std::mem::take(result);
        let mut done: std::collections::HashSet<String> = std::collections::HashSet::new();
        for inst in old {
            if reads_register(&inst.func) {
                for operand in [inst.src1.clone(), inst.src2.clone()] {
                    if operand.is_empty() || done.contains(&operand) {
                        continue;
                    }
                    if let Some((src, line)) = resolve(&operand, aliases) {
                        let mut mv = MIRInst::new(MIROp::MMop);
                        mv.dest = operand.clone();
                        mv.line = line;
                        match temps.get(&src).copied() {
                            Some(v) => {
                                // 常量: 物化到该名字 (零种子 + MSP), 不发 PASS
                                let zero = Self::materialise_value(result, 0, line, li_cache);
                                mv.func = "msp".to_string();
                                mv.src1 = zero;
                                mv.imm = v;
                            }
                            None => {
                                mv.func = "pass".to_string();
                                mv.src1 = src;
                            }
                        }
                        result.push(mv);
                        done.insert(operand);
                    }
                }
            }
            result.push(inst);
        }
    }

    /// 发射一条已编码的标量/乘累加指令 (func 决定编码: mac/mul/add/emq_cpmg/pass)。
    /// C32: 标量操作数可能是编译期常量 (HIR 的 HLi 临时值)。MLi 在 LIR 层是脚手架,
    /// 它的寄存器不存在 —— 直接把名字当寄存器用会读到 0。这里把它物化成真实寄存器
    /// (零种子 + MSP), 非常量名原样返回。
    fn scalar_operand(result: &mut Vec<MIRInst>, temps: &HashMap<String, i32>, name: &str,
                      line: usize, cache: &mut HashMap<i32, String>) -> String {
        match temps.get(name).copied() {
            Some(v) => Self::materialise_value(result, v, line, cache),
            None => name.to_string(),
        }
    }

    /// C41: 操作数字面量必须物化成真寄存器。
    /// 前端在 while 的零种子与 loop(N) 的递减里直接传**字面量字符串** ("0" / "-1"),
    /// 而 MIR 把它当变量名交给分配器 => 拿到一个从未写过的寄存器 (读到 0)。
    /// 对 "0" 侥幸正确; 对 "-1" 就是"递减变成加 0" —— loop(N) 永不退出 (静默错误码)。
    /// 规则: temps 里的名字按值物化; 能解析成字面量的字符串按值物化; 其余原样返回。
    fn operand(result: &mut Vec<MIRInst>, temps: &HashMap<String, i32>, name: &str,
               line: usize, cache: &mut HashMap<i32, String>) -> String {
        if name.is_empty() {
            return String::new();
        }
        if let Some(v) = temps.get(name).copied() {
            return Self::materialise_value(result, v, line, cache);
        }
        match literal_imm(name) {
            Some(v) => Self::materialise_value(result, v, line, cache),
            None => name.to_string(),
        }
    }

    fn push_alu(result: &mut Vec<MIRInst>, op: MIROp, func: &str, dest: &str, src1: &str,
                src2: &str, line: usize) {
        let mut inst = MIRInst::new(op);
        inst.dest = dest.to_string();
        inst.src1 = src1.to_string();
        inst.src2 = src2.to_string();
        inst.func = func.to_string();
        inst.line = line;
        result.push(inst);
    }

    /// 字面量车道检查: 目标只能用指令立即数字段携带常量, 无法把常量放进寄存器,
    /// 因此"字面量做车道"的向量在本目标上不可实现 —— 必须报错, 不能悄悄算错。
    fn lane_const_error(temps: &HashMap<String, i32>, lane: &str, line: usize) -> CompileError {
        let v = temps.get(lane).copied().unwrap_or(0);
        CompileError {
            message: format!(
                "[MIR] vector lane '{}' is a compile-time constant ({}); this target carries constants \
                 only as instruction immediate fields and has no constant-materialising instruction, \
                 so a constant lane cannot be computed on. Bind the value to a variable first.",
                lane, v
            ),
            line,
            col: 0,
        }
    }

    /// GAP CLOSURE: 常量车道不再拒绝 —— 用新指令 LONG_LI (0x80/subop 7) 把常量物化进寄存器。
    /// 相同常量只物化一次 (值 -> 寄存器名 缓存)。
    /// 按值物化常量 (饱和边界等直接给值的调用方用这个)。
    fn materialise_value(result: &mut Vec<MIRInst>, v: i32, line: usize,
                         cache: &mut HashMap<i32, String>) -> String {
        if let Some(name) = cache.get(&v) {
            return name.clone();
        }
        if !cache.contains_key(&0) {
            let mut z = MIRInst::new(MIROp::MMop);
            z.dest = "%zero".to_string();
            z.func = "ttc".to_string();
            z.imm = 0;
            z.line = line;
            result.push(z);
            cache.insert(0, "%zero".to_string());
        }
        if v == 0 {
            return cache.get(&0).cloned().unwrap_or_else(|| "%zero".to_string());
        }
        let zero = cache.get(&0).cloned().unwrap_or_else(|| "%zero".to_string());
        let name = format!("%k{}", v);
        let mut inst = MIRInst::new(MIROp::MMop);
        inst.dest = name.clone();
        inst.src1 = zero;
        inst.func = "msp".to_string();
        inst.imm = v;
        inst.line = line;
        result.push(inst);
        cache.insert(v, name.clone());
        name
    }

    fn materialise_constants(result: &mut Vec<MIRInst>, temps: &HashMap<String, i32>,
                              ls: &[String], line: usize,
                              cache: &mut HashMap<i32, String>) -> Vec<String> {
        ls.iter()
            .map(|l| match temps.get(l).copied() {
                Some(v) => {
                    if let Some(name) = cache.get(&v) {
                        return name.clone();
                    }
                    // 目标没有"装载立即数"的单指令, 但宽立即数架构足够:
                    //   1) TTC rd, #0 -> gpr[rd] = entropy_s * 0 = 0  (造出零寄存器, 只造一次)
                    //   2) MSP  rd, rs1=零, imm -> gpr[rd] = imm + 0  (窄形态 imm12 / 宽形态 imm32 都正确)
                    // 两条都是既有编码, 编译器/模拟器/RTL 三方无需任何新路径。
                    if !cache.contains_key(&0) {
                        let mut z = MIRInst::new(MIROp::MMop);
                        z.dest = "%zero".to_string();
                        z.func = "ttc".to_string();
                        z.imm = 0;
                        z.line = line;
                        result.push(z);
                        cache.insert(0, "%zero".to_string());
                    }
                    let zero = cache.get(&0).cloned().unwrap_or_else(|| "%zero".to_string());
                    let name = format!("%k{}", v);
                    let mut inst = MIRInst::new(MIROp::MMop);
                    inst.dest = name.clone();
                    inst.src1 = zero;
                    inst.func = "msp".to_string();
                    inst.imm = v;
                    inst.line = line;
                    result.push(inst);
                    cache.insert(v, name.clone());
                    name
                }
                None => l.clone(),
            })
            .collect()
    }

    fn const_lane_in(temps: &HashMap<String, i32>, sets: &[&Vec<String>]) -> Option<String> {
        for s in sets {
            for l in s.iter() {
                if temps.contains_key(l) {
                    return Some(l.clone());
                }
            }
        }
        None
    }

    /// 目标不具备的能力: 明确拒绝并说明缺什么。
    fn capability_error(op: &str, capability: &str, line: usize) -> CompileError {
        CompileError {
            message: format!(
                "[MIR] operation '{}' is not implemented by this target: it requires {}, which the \
                 encoded instruction set does not provide (the front-end dialect is not backed by hardware). \
                 It is refused rather than lowered to a no-op.",
                op, capability
            ),
            line,
            col: 0,
        }
    }

    fn lane_error(name: &str, what: &str, line: usize) -> CompileError {
        CompileError {
            message: format!(
                "[MIR] {} for vector operation '{}': the vector dialect is compiled by lane expansion,                  so its operands must have statically known lanes (construct them with float2/3/4 or swizzle them)",
                what, name
            ),
            line,
            col: 0,
        }
    }

    /// GAP CLOSURE (图形方言): 目标没有纹理/几何/光栅单元, 但这些阶段的**数据运算**可以用既有编码组合出来。
    /// 资源地址图 (本设计的一部分, 已写入账本 §3d):
    ///   纹理资源 t (0..7): 基址 0x800 + t*128 (128 字/纹理)
    ///   帧缓冲资源 f (0..7): 基址 0xC00 + f*128
    ///   dmem 为 4K 字地址空间; LD/ST 的 addr = (rs1[15:0] + sext(imm12)) & 0xFFF
    fn lower_graphics(func: &str, hir: &HIRInst, result: &mut Vec<MIRInst>,
                      temps: &mut HashMap<String, i32>, lanes: &mut HashMap<String, Vec<String>>,
                      aliases: &HashMap<String, (String, usize)>,
                      li_cache: &mut HashMap<i32, String>, errors: &mut Vec<CompileError>) -> bool {
        let arg = |i: usize| hir.args.get(i).cloned().unwrap_or_default();
        let imm_alu = |result: &mut Vec<MIRInst>, fun: &str, dest: &str, src1: &str, src2: &str, imm: i32| {
            let mut inst = MIRInst::new(MIROp::MMop);
            inst.dest = dest.to_string();
            inst.src1 = src1.to_string();
            inst.src2 = src2.to_string();
            inst.func = fun.to_string();
            inst.imm = imm;
            inst.line = hir.line;
            result.push(inst);
        };
        // 字面量实参在 HIR 里是临时值 (%rN) + temps 表项, 必须查表才拿得到值
        let lit = |name: &str| -> Option<i32> {
            temps.get(name).copied().or_else(|| name.parse::<i32>().ok())
        };
        let base_of = |result: &mut Vec<MIRInst>, cache: &mut HashMap<i32, String>, id: &str,
                       kind: &str| -> Option<String> {
            match lit(id) {
                Some(r) => {
                    let base = if kind == "tex" { 0x800 + (r & 7) * 128 } else { 0xC00 + (r & 7) * 128 };
                    Some(Self::materialise_value(result, base, hir.line, cache))
                }
                None => None,
            }
        };
        match func {
            // 顶点变换 = 矩阵 x 顶点 (复用已验证的矩阵-向量降级)
            "wgeo" => {
                let is_vec = Self::lanes_of(lanes, aliases, &arg(1)).is_some()
                          || Self::lanes_of(lanes, aliases, &arg(2)).is_some();
                if is_vec {
                    let equiv = HIRInst { op: HIROp::HWvmul,
                        args: vec!["wvmul".into(), arg(2), arg(1)],
                        result: hir.result.clone(), line: hir.line };
                    Self::lower_one(&equiv, result, temps, lanes, aliases, li_cache, errors);
                } else {
                    // 波场几何阶段: 顶点场由上一级的场经 WOP 卷积得到 (目标已有的阵列语义)
                    let equiv = HIRInst { op: HIROp::HWop,
                        args: vec!["wconv".into(), arg(1), arg(2)],
                        result: hir.result.clone(), line: hir.line };
                    Self::lower_one(&equiv, result, temps, lanes, aliases, li_cache, errors);
                }
                true
            }
            // 射线求交: 向量 -> 点积; 波场 -> EWOP 逐元相乘 (RTL 波场单元已实现 EWMUL)
            "wrt" => {
                let is_vec = Self::lanes_of(lanes, aliases, &arg(1)).is_some()
                          || Self::lanes_of(lanes, aliases, &arg(2)).is_some();
                if is_vec {
                    let equiv = HIRInst { op: HIROp::HWdot,
                        args: vec!["wdot".into(), arg(1), arg(2)],
                        result: hir.result.clone(), line: hir.line };
                    Self::lower_one(&equiv, result, temps, lanes, aliases, li_cache, errors);
                } else {
                    imm_alu(result, "ewmul", &hir.result, &arg(1), &arg(2), 0);
                }
                true
            }
            // 光栅/混合: 向量 -> 线性插值; 波场 -> EWOP 加法混合 (目标无逐元素比较/选择)
            "wrop" => {
                let is_vec = Self::lanes_of(lanes, aliases, &arg(1)).is_some()
                          || Self::lanes_of(lanes, aliases, &arg(2)).is_some();
                if is_vec {
                    let equiv = HIRInst { op: HIROp::HWvlerp,
                        args: vec!["wvlerp".into(), arg(1), arg(2), arg(3)],
                        result: hir.result.clone(), line: hir.line };
                    Self::lower_one(&equiv, result, temps, lanes, aliases, li_cache, errors);
                } else {
                    imm_alu(result, "ewadd", &hir.result, &arg(1), &arg(2), 0);
                }
                true
            }
            // 颜色混合 = a + b*c: 向量走车道展开, 波场走 EWOP (EWMUL 后 EWADD)
            "wcb" => {
                let is_vec = Self::lanes_of(lanes, aliases, &arg(1)).is_some()
                          || Self::lanes_of(lanes, aliases, &arg(2)).is_some();
                if is_vec {
                    let t = format!("{}#cb", hir.result);
                    let m = HIRInst { op: HIROp::HWvmul, args: vec!["wvmul".into(), arg(2), arg(3)],
                                      result: t.clone(), line: hir.line };
                    Self::lower_one(&m, result, temps, lanes, aliases, li_cache, errors);
                    let a = HIRInst { op: HIROp::HWvadd, args: vec!["wvadd".into(), arg(1), t],
                                      result: hir.result.clone(), line: hir.line };
                    Self::lower_one(&a, result, temps, lanes, aliases, li_cache, errors);
                } else {
                    let t = format!("{}#cb", hir.result);
                    imm_alu(result, "ewmul", &t, &arg(2), &arg(3), 0);
                    imm_alu(result, "ewadd", &hir.result, &arg(1), &t, 0);
                }
                true
            }
            // 深度测试: 向量 -> 逐车道取较近者 min(a,b) = -max(-a,-b);
            //            波场 -> 软深度门控 (逐元加权), 因为目标没有逐元素比较
            "wdepth" => {
                let a = arg(1); let b = arg(2);
                if Self::lanes_of(lanes, aliases, &a).is_none()
                   && Self::lanes_of(lanes, aliases, &b).is_none() {
                    imm_alu(result, "ewmul", &hir.result, &a, &b, 0);
                    return true;
                }
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                match (la, lb) {
                    (Some(la), Some(lb)) if la.len() == lb.len() => {
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let an = format!("{}#d{}na", hir.result, i);
                            let bn = format!("{}#d{}nb", hir.result, i);
                            let mx = format!("{}#d{}x", hir.result, i);
                            let dst = format!("{}#d{}", hir.result, i);
                            imm_alu(result, "emq_cpmg", &an, &la[i], "", 0);
                            imm_alu(result, "emq_cpmg", &bn, &lb[i], "", 0);
                            imm_alu(result, "max", &mx, &an, &bn, 0);
                            imm_alu(result, "emq_cpmg", &dst, &mx, "", 0);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out);
                    }
                    _ => errors.push(Self::lane_error(&b, "depth test with unknown lanes", hir.line)),
                }
                true
            }
            // 纹理取样: idx = u >> 8 (Q8.8 -> 整数纹素), addr = tex_base + idx, LD
            "wtex" => {
                match base_of(result, li_cache, &arg(1), "tex") {
                    Some(base) => {
                        let idx = format!("{}#ti", hir.result);
                        imm_alu(result, "pop_ptr", &idx, &arg(2), "", 8);
                        let addr = format!("{}#ta", hir.result);
                        imm_alu(result, "add", &addr, &base, &idx, 0);
                        imm_alu(result, "ld", &hir.result, &addr, "", 0);
                    }
                    None => errors.push(CompileError {
                        message: format!("[MIR] wtex needs a literal texture resource id (0..7), got '{}'", arg(1)),
                        line: hir.line, col: 0 }),
                }
                true
            }
            // 呈现: addr = fb_base + slot, ST(addr) = value
            "wpres" => {
                match base_of(result, li_cache, &arg(2), "fb") {
                    Some(base) => {
                        let slot = Self::materialise_value(result, lit(&arg(3)).unwrap_or(0), hir.line, li_cache);
                        let addr = format!("{}#pa", hir.result);
                        imm_alu(result, "add", &addr, &base, &slot, 0);
                        imm_alu(result, "st", "", &addr, &arg(1), 0);
                    }
                    None => errors.push(CompileError {
                        message: format!("[MIR] wpres needs a literal framebuffer slot (0..7), got '{}'", arg(2)),
                        line: hir.line, col: 0 }),
                }
                true
            }
            _ => false,
        }
    }
    /// C57 (v3.4 WOPX / EWOP): 这六个源码名的降级。
    ///
    /// **为什么必须在这里而不是通用 HWop 路径**: 通用路径发 `MIROp::MWop`, 而 lir.rs 的
    /// 名字→编码解析臂排在 `MIROp::MWop | MIROp::MWvconstruct | … => LIROp::NOP` 之后,
    /// 也就是说 MWop 永远到不了那个臂。发 MMop 才走得到 (`imm_alu` 在图形方言里
    /// 早就是这样发 ewmul/ewadd 的, 那条路已验证)。
    ///
    /// **操作数形状取自执行单元的读口, 不是取自语料用法** (`qis_rtl/qis_wave_unit.v`):
    /// 这一族在整个波场 (psi_re/psi_im, 16 lane) 上运算, 由 wopx_op / ewop_op 限定符选择,
    /// **不读** rs1/rs2, **不读**载荷字。2-D 窗口由单元定死 (wconv2d 3×3 环绕求和,
    /// wpool2d 2×2 取 max/avg, wnorm2d 全域归一化), EW 族在同一个波场的 re 与 im
    /// 两个分量之间逐元运算 (ewadd: re+im, ewmul: (re*im)>>8, ewsum: Σre → GPR)。
    ///
    /// 因此: **唯一合法操作数是"被变换的波场"这个名字** (与 wconv/wpool/wnorm 同形),
    /// 而**没有立即数**。qis_pkg.vh:154 的 WOPX 编码里确有一个步长/尺寸字节, 但没有任何
    /// 单元读它 —— 把一个核大小参数收下来就是收下一个永不生效的操作数, 正是本论文反对的
    /// 静默接受, 所以在 MIR 层按"编译期常量没有槽位"拒绝, 并指出源码位置。
    fn is_wave_ext(func: &str) -> bool {
        matches!(func, "wconv2d" | "wpool2d" | "wnorm2d" | "ewadd" | "ewmul" | "ewsum")
    }

    /// 操作数是否其实是一个编译期常量 (直接给的字面量, 或经 let 绑定的字面量)。
    /// 与 `materialise_aliases` 的 `resolve` 同一套别名穿透规则。
    fn constant_operand(temps: &HashMap<String, i32>,
                        aliases: &HashMap<String, (String, usize)>, name: &str) -> Option<i32> {
        let mut cur = name.to_string();
        for _ in 0..8 {
            if let Some(v) = temps.get(&cur) {
                return Some(*v);
            }
            match aliases.get(&cur) {
                Some((src, _)) if *src != cur => cur = src.clone(),
                _ => return None,
            }
        }
        None
    }

    fn lower_wave_ext(func: &str, hir: &HIRInst, result: &mut Vec<MIRInst>,
                      temps: &HashMap<String, i32>,
                      aliases: &HashMap<String, (String, usize)>,
                      errors: &mut Vec<CompileError>) {
        let operand = hir.args.get(1).cloned().unwrap_or_default();
        if operand.is_empty() {
            errors.push(CompileError {
                message: format!(
                    "[MIR] '{}' transforms a wave field: give the field it transforms as its single \
                     operand (the window or elementwise shape is fixed by the executing unit)",
                    func),
                line: hir.line,
                col: 0,
            });
            return;
        }
        if let Some(v) = Self::constant_operand(temps, aliases, &operand) {
            let shape = match func {
                "wconv2d" => "the 2-D convolution window is fixed by the executing unit (3x3, wrap-around)",
                "wpool2d" => "the 2-D pooling window is fixed by the executing unit (2x2)",
                "wnorm2d" => "the 2-D normalisation covers the whole field, as the executing unit defines it",
                _ => "it combines the wave field's own re and im components lane by lane, as the executing unit defines it",
            };
            errors.push(CompileError {
                message: format!(
                    "[MIR] '{}' carries no immediate operand: {}, so the constant {} has no operand field \
                     to be read from. Apply '{}' to the wave field, not to a constant.",
                    func, shape, v, func),
                line: hir.line,
                col: 0,
            });
            return;
        }
        let mut inst = MIRInst::new(MIROp::MMop);
        inst.dest = hir.result.clone();
        inst.src1 = operand;
        inst.func = func.to_string();
        inst.line = hir.line;
        result.push(inst);
    }

    fn lower_one(hir: &HIRInst, result: &mut Vec<MIRInst>, temps: &mut HashMap<String, i32>,
                 lanes: &mut HashMap<String, Vec<String>>,
                 aliases: &HashMap<String, (String, usize)>,
                 li_cache: &mut HashMap<i32, String>, errors: &mut Vec<CompileError>) {
        match hir.op {
            HIROp::HLi => {
                // 数值模型 (方言定点): 目标没有浮点单元, 方言的小数字面量按 Q8.8 定点表示
                // (1/256 分辨率, 与硬件 PSI 8-bit 分量宽度对齐); 整数字面量保持整数。
                // 原实现用 parse::<i32>() —— 0.5 这类字面量解析失败后**静默变成 0**。
                let raw = hir.args.first().cloned().unwrap_or_default();
                let val: i32 = match literal_imm(&raw) {
                    Some(v) => v,
                    None => {
                        errors.push(CompileError {
                            message: format!(
                                "[MIR] literal '{}' is not representable as a 32-bit immediate \
                                 (integers: -2147483648..=4294967295, fractions: Q8.8)",
                                raw
                            ),
                            line: hir.line,
                            col: 0,
                        });
                        0
                    }
                };
                if hir.result.starts_with('%') {
                    temps.insert(hir.result.clone(), val);  // GOLDEN ALIGN: 字面量前送解析表
                }
                result.push(MIRInst {
                    op: MIROp::MLi,
                    dest: hir.result.clone(),
                    imm: val,
                    ..MIRInst::new(MIROp::MLi)
                });
            }
            HIROp::HQop => {
                let func = hir.args.first().cloned().unwrap_or_default();
                let (src1, src2, imm) = call_fields(&hir.args, temps);
                result.push(MIRInst {
                    op: MIROp::MQop,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    imm,
                    func,
                    line: hir.line, // GOLDEN ALIGN: 行号传播 (诊断/溢出报错定位)
                    ..MIRInst::new(MIROp::MQop)
                });
            }
            HIROp::HWop => {
                let func = hir.args.first().cloned().unwrap_or_default();
                // GAP CLOSURE: 图形方言阶段先按"既有指令组合"降级; 未覆盖的才走下面的通用路径
                if Self::lower_graphics(&func, hir, result, temps, lanes, aliases, li_cache, errors) {
                    return;
                }
                // C57 (v3.4 WOPX / EWOP 族): 这六个名字在 lir.rs 里有编码, 但**通用路径发的是
                // MWop**, 而 lir.rs 的名字解析臂明确排在 `MIROp::MWop | … => LIROp::NOP` 之后,
                // 于是 MWop 走到那里只会静默变成空操作。它们必须发 MMop —— 与图形方言里
                // 已经在跑的 ewmul/ewadd (lower_graphics 的 imm_alu) 走的是同一条通路。
                if Self::is_wave_ext(&func) {
                    Self::lower_wave_ext(&func, hir, result, temps, aliases, errors);
                    return;
                }
                let (src1, src2, imm) = call_fields(&hir.args, temps);
                result.push(MIRInst {
                    op: MIROp::MWop,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    imm,
                    func,
                    line: hir.line, // GOLDEN ALIGN: 行号传播
                    ..MIRInst::new(MIROp::MWop)
                });
            }
            HIROp::HWvconstruct => {
                // GAP CLOSURE: 构造在编译期消失 —— 向量的车道就是它的实参。
                let ls: Vec<String> = hir.args.iter().skip(1).cloned().collect();
                if ls.is_empty() {
                    errors.push(CompileError {
                        message: "[MIR] vector construction with no lanes".to_string(),
                        line: hir.line,
                        col: 0,
                    });
                } else {
                    Self::insert_lanes(lanes, aliases, &hir.result.clone(), ls);
                }
            }
            HIROp::HWvswiz => {
                // GAP CLOSURE: 置换同样在编译期消失 —— 结果的车道是被置换后的车道。
                let base = hir.args.get(1).cloned().unwrap_or_default();
                let spec = hir.args.get(2).cloned().unwrap_or_default();
                match Self::lanes_of(lanes, aliases, &base).cloned() {
                    Some(src_lanes) => {
                        let mut out: Vec<String> = Vec::new();
                        let mut bad: Option<String> = None;
                        for ch in spec.split(',').filter_map(|t| t.trim().chars().next()) {
                            // HIR 传的是车道索引 (0..3); 也接受 HLSL 风格字母
                            let idx = match ch {
                                'x' | 'r' | '0' => Some(0usize),
                                'y' | 'g' | '1' => Some(1),
                                'z' | 'b' | '2' => Some(2),
                                'w' | 'a' | '3' => Some(3),
                                _ => None,
                            };
                            match idx.and_then(|i| src_lanes.get(i).cloned()) {
                                Some(n) => out.push(n),
                                None => { bad = Some(ch.to_string()); break; }
                            }
                        }
                        match bad {
                            Some(ch) => errors.push(CompileError {
                                message: format!(
                                    "[MIR] swizzle component '{}' is not a lane of '{}' ({} lanes)",
                                    ch, base, src_lanes.len()
                                ),
                                line: hir.line,
                                col: 0,
                            }),
                            None => { Self::insert_lanes(lanes, aliases, &hir.result.clone(), out); }
                        }
                    }
                    None => errors.push(Self::lane_error(&base, "swizzle of a value with unknown lanes", hir.line)),
                }
            }
            HIROp::HWdot => {
                // GAP CLOSURE: 点积 = 一串乘累加。MAC 的语义是 acc += a*b 且写回 rd,
                // 所以依次累加各车道后, 最后一个 MAC 的结果寄存器里就是完整点积。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                let b = hir.args.get(2).cloned().unwrap_or_default();
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                // 常量车道用 LONG_LI 物化 (不再拒绝)
                // C33: 只要某一侧存在, 它的常量车道就必须先物化 —— 原来只在"两侧都是向量"
                // 时物化, 广播分支于是用了根本不存在的字面量临时值做车道, 读到 0。
                let la = la.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                let lb = lb.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                match (la, lb) {
                    (Some(la), Some(lb)) if !la.is_empty() && la.len() == lb.len() => {
                        // 点积 = 逐车道乘 后 逐项相加。
                        // 注意: 不能用 MAC 链 —— MAC 累加的是**全局累加器**, 同一个程序里
                        // 两次点积会互相污染 (实测第二个点积结果被加到第一个上)。
                        // MUL + ADD 自包含, 不依赖任何跨指令状态。
                        let mut prod: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let p = format!("{}#d{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "mul", &p, &la[i], &lb[i], hir.line);
                            prod.push(p);
                        }
                        let mut acc = prod[0].clone();
                        for p in prod.iter().skip(1) {
                            let next = if std::ptr::eq(p, prod.last().unwrap()) {
                                hir.result.clone()
                            } else {
                                format!("{}#s{}", hir.result, p)
                            };
                            Self::push_alu(result, MIROp::MMop, "add", &next, &acc, p, hir.line);
                            acc = next;
                        }
                        if prod.len() == 1 {
                            Self::push_alu(result, MIROp::MMop, "pass", &hir.result, &prod[0], "", hir.line);
                        }
                    }
                    (Some(la), Some(lb)) => errors.push(CompileError {
                        message: format!(
                            "[MIR] dot product of '{}' ({} lanes) and '{}' ({} lanes): lane counts must match",
                            a, la.len(), b, lb.len()
                        ),
                        line: hir.line,
                        col: 0,
                    }),
                    _ => errors.push(Self::lane_error(if lanes.contains_key(&a) { &b } else { &a },
                                                      "dot product with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvcross => {
                // GAP CLOSURE: c_k = a_p*b_q - a_r*b_s, 减法用"取负 + 加"(目标无 SUB 编码)。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                let b = hir.args.get(2).cloned().unwrap_or_default();
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                // 常量车道用 LONG_LI 物化 (不再拒绝)
                // C33: 只要某一侧存在, 它的常量车道就必须先物化 —— 原来只在"两侧都是向量"
                // 时物化, 广播分支于是用了根本不存在的字面量临时值做车道, 读到 0。
                let la = la.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                let lb = lb.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                match (la, lb) {
                    (Some(la), Some(lb)) if la.len() >= 3 && lb.len() >= 3 => {
                        let comps = [(1usize, 2usize, 2usize, 1usize),
                                     (2, 0, 0, 2),
                                     (0, 1, 1, 0)];
                        let mut out: Vec<String> = Vec::new();
                        for (k, (p, q, r, s)) in comps.iter().enumerate() {
                            let t1 = format!("{}#x{}a", hir.result, k);
                            let t2 = format!("{}#x{}b", hir.result, k);
                            let t2n = format!("{}#x{}nb", hir.result, k);
                            let dst = format!("{}#x{}", hir.result, k);
                            Self::push_alu(result, MIROp::MMop, "mul", &t1, &la[*p], &lb[*q], hir.line);
                            Self::push_alu(result, MIROp::MMop, "mul", &t2, &la[*r], &lb[*s], hir.line);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &t2n, &t2, "", hir.line);
                            Self::push_alu(result, MIROp::MMop, "add", &dst, &t1, &t2n, hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(_), Some(_)) => errors.push(CompileError {
                        message: format!("[MIR] cross product needs at least 3 lanes per operand ('{}', '{}')", a, b),
                        line: hir.line,
                        col: 0,
                    }),
                    _ => errors.push(Self::lane_error(if lanes.contains_key(&a) { &b } else { &a },
                                                      "cross product with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvnorm => {
                let func = hir.args.first().cloned().unwrap_or_default();
                result.push(MIRInst {
                    op: MIROp::MWvnorm,
                    dest: hir.result.clone(),
                    src1: hir.args.get(1).cloned().unwrap_or_default(),
                    imm: 0,
                    func,
                    line: hir.line,
                    ..MIRInst::new(MIROp::MWvnorm)
                });
            }
            HIROp::HWvlerp => {
                // GAP CLOSURE: lerp(a,b,t) = a + (b-a)*t, 逐车道展开。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                let b = hir.args.get(2).cloned().unwrap_or_default();
                let t = hir.args.get(3).cloned().unwrap_or_default();
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                // 常量车道用 LONG_LI 物化 (不再拒绝)
                // C33: 只要某一侧存在, 它的常量车道就必须先物化 —— 原来只在"两侧都是向量"
                // 时物化, 广播分支于是用了根本不存在的字面量临时值做车道, 读到 0。
                let la = la.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                let lb = lb.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                match (la, lb) {
                    (Some(la), Some(lb)) if !la.is_empty() && la.len() == lb.len() => {
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let an = format!("{}#l{}na", hir.result, i);
                            let d = format!("{}#l{}d", hir.result, i);
                            let m = format!("{}#l{}m", hir.result, i);
                            let dst = format!("{}#l{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &an, &la[i], "", hir.line);
                            Self::push_alu(result, MIROp::MMop, "add", &d, &lb[i], &an, hir.line);
                            Self::push_alu(result, MIROp::MMop, "mul", &m, &d, &t, hir.line);
                            Self::push_alu(result, MIROp::MMop, "add", &dst, &m, &la[i], hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(_), Some(_)) => errors.push(CompileError {
                        message: format!("[MIR] lerp lane counts differ for '{}' and '{}'", a, b),
                        line: hir.line,
                        col: 0,
                    }),
                    _ => errors.push(Self::lane_error(if lanes.contains_key(&a) { &b } else { &a },
                                                      "lerp with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvsat => {
                // GAP CLOSURE: 饱和 = 逐车道夹到 [0,1]。常量物化 (零种子 + MSP) 建好后,
                // 上下界可以真正放进寄存器 —— 不再拒绝。
                let x = hir.args.get(1).cloned().unwrap_or_default();
                match Self::lanes_of(lanes, aliases, &x).cloned() {
                    Some(lx) => {
                        let lo_r = Self::materialise_value(result, 0, hir.line, li_cache);
                        let hi_r = Self::materialise_value(result, 1, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..lx.len() {
                            let m = format!("{}#s{}", hir.result, i);
                            let hn = format!("{}#s{}nh", hir.result, i);
                            let mx = format!("{}#s{}x", hir.result, i);
                            let dst = format!("{}#s{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "max", &m, &lx[i], &lo_r, hir.line);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &hn, &hi_r, "", hir.line);
                            Self::push_alu(result, MIROp::MMop, "max", &mx, &hn, &m, hir.line);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &dst, &mx, "", hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out);
                    }
                    None => errors.push(Self::lane_error(&x, "saturate of a value with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvclamp => {
                // GAP CLOSURE: clamp(x, lo, hi) 上下界来自实参时是可实现的:
                // max(x, lo), 再用 min(u,v) = -max(-u,-v) 夹上界 (目标无 MIN 编码)。
                let x = hir.args.get(1).cloned().unwrap_or_default();
                let lo = hir.args.get(2).cloned().unwrap_or_default();
                let hi = hir.args.get(3).cloned().unwrap_or_default();
                // 边界可以是向量、1 车道标量, 或编译期常量 (clamp(b, 0.0, 1.0) 这种字面量边界)
                let bind = |name: &str, ls: Option<Vec<String>>, result: &mut Vec<MIRInst>,
                            cache: &mut HashMap<i32, String>| -> Option<Vec<String>> {
                    match ls {
                        Some(v) => Some(v),
                        None => temps
                            .get(name)
                            .copied()
                            .or_else(|| name.parse::<i32>().ok())
                            .or_else(|| name.parse::<f64>().ok().map(|f| (f * 256.0).round() as i32))
                            .map(|v| vec![Self::materialise_value(result, v, hir.line, cache)]),
                    }
                };
                let lx = Self::lanes_of(lanes, aliases, &x).cloned();
                let llo = bind(&lo, Self::lanes_of(lanes, aliases, &lo).cloned(), result, li_cache);
                let lhi = bind(&hi, Self::lanes_of(lanes, aliases, &hi).cloned(), result, li_cache);
                if let Some(lx) = lx {
                    let n = lx.len();
                    let pick = |l: &Option<Vec<String>>, i: usize| -> Option<String> {
                        match l {
                            Some(v) if v.len() == n => Some(v[i].clone()),
                            Some(v) if v.len() == 1 => Some(v[0].clone()),
                            _ => None,
                        }
                    };
                    let mut out: Vec<String> = Vec::new();
                    let mut failed = false;
                    for i in 0..n {
                        match (pick(&llo, i), pick(&lhi, i)) {
                            (Some(lo_i), Some(hi_i)) => {
                                let lo_c = temps.contains_key(&lo_i);
                                let hi_c = temps.contains_key(&hi_i);
                                if lo_c || hi_c {
                                    errors.push(Self::lane_const_error(temps, if lo_c { &lo_i } else { &hi_i }, hir.line));
                                    failed = true;
                                    break;
                                }
                                let m = format!("{}#p{}", hir.result, i);
                                let hn = format!("{}#p{}nh", hir.result, i);
                                let mx = format!("{}#p{}x", hir.result, i);
                                let dst = format!("{}#p{}", hir.result, i);
                                Self::push_alu(result, MIROp::MMop, "max", &m, &lx[i], &lo_i, hir.line);
                                Self::push_alu(result, MIROp::MMop, "emq_cpmg", &hn, &hi_i, "", hir.line);
                                Self::push_alu(result, MIROp::MMop, "max", &mx, &hn, &m, hir.line);
                                Self::push_alu(result, MIROp::MMop, "emq_cpmg", &dst, &mx, "", hir.line);
                                out.push(dst);
                            }
                            _ => {
                                errors.push(Self::lane_error(&lo, "clamp with unknown or mismatched bounds", hir.line));
                                failed = true;
                                break;
                            }
                        }
                    }
                    if !failed {
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                } else {
                    errors.push(Self::lane_error(&x, "clamp of a value with unknown lanes", hir.line));
                }
            }
            HIROp::HWvmul => {
                // GAP CLOSURE: 逐车道乘 (也覆盖"向量 × 标量"的广播用法)。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                let b = hir.args.get(2).cloned().unwrap_or_default();
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                // 常量车道用 LONG_LI 物化 (不再拒绝)
                // C33: 只要某一侧存在, 它的常量车道就必须先物化 —— 原来只在"两侧都是向量"
                // 时物化, 广播分支于是用了根本不存在的字面量临时值做车道, 读到 0。
                let la = la.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                let lb = lb.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                match (la, lb) {
                    (Some(la), Some(lb)) if la.len() == lb.len() => {
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "mul", &dst, &la[i], &lb[i], hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(la), Some(lb)) if lb.len() == 4 && la.len() == 16 => {
                        // 矩阵(4x4, 行主序) x 向量(4): out[j] = Σ_i m[4i+j] * v[i]
                        let mut out: Vec<String> = Vec::new();
                        for j in 0..4usize {
                            let acc = format!("{}#mv{}", hir.result, j);
                            Self::push_alu(result, MIROp::MMop, "mul", &acc, &la[j], &lb[0], hir.line);
                            for i in 1..4usize {
                                let t = format!("{}#mv{}t{}", hir.result, j, i);
                                Self::push_alu(result, MIROp::MMop, "mul", &t, &la[i * 4 + j], &lb[i], hir.line);
                                Self::push_alu(result, MIROp::MMop, "add", &acc, &acc, &t, hir.line);
                            }
                            out.push(acc);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(la), None) => {
                        // 向量 × 标量: 把标量广播到每个车道.
                        // C32: 标量常常是编译期常量 (HIR 的 HLi 临时值), 而 MLi 在 LIR 层是
                        // 脚手架 —— 它的寄存器根本不存在, 直接当寄存器用会读到 0。必须先真正
                        // 物化 (零种子 + MSP), 与 C24 对字面量绑定用的是同一条路径。
                        let scalar = Self::scalar_operand(result, temps, &b, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "mul", &dst, &la[i], &scalar, hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (None, Some(lb)) => {
                        // 标量 × 向量 (交换律): 常量标量同样需要物化
                        let scalar = Self::scalar_operand(result, temps, &a, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..lb.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "mul", &dst, &scalar, &lb[i], hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (None, None) => {
                        // 两个操作数都不是向量 -> 标量乘法 (语料 sec_hyb_mix 的 mul(u, c) 就是这种)
                        Self::push_alu(result, MIROp::MMop, "mul", &hir.result, &a, &b, hir.line);
                    }
                    _ => errors.push(Self::lane_error(if lanes.contains_key(&a) { &b } else { &a },
                                                      "component-wise multiply with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvneg => {
                // C29: 逐车道取负 (向量减法的右半). 复用既有取负编码 EMQ_CPMG。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                match Self::lanes_of(lanes, aliases, &a).cloned() {
                    Some(la) => {
                        let la = Self::materialise_constants(result, temps, &la, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#n{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &dst, &la[i], "", hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out);
                    }
                    None => errors.push(Self::lane_error(&a, "negation of a value with unknown lanes", hir.line)),
                }
            }
            HIROp::HWvadd => {
                // GAP CLOSURE: 逐车道加。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                let b = hir.args.get(2).cloned().unwrap_or_default();
                let (la, lb) = (Self::lanes_of(lanes, aliases, &a).cloned(),
                                Self::lanes_of(lanes, aliases, &b).cloned());
                // 常量车道用 LONG_LI 物化 (不再拒绝)
                // C33: 只要某一侧存在, 它的常量车道就必须先物化 —— 原来只在"两侧都是向量"
                // 时物化, 广播分支于是用了根本不存在的字面量临时值做车道, 读到 0。
                let la = la.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                let lb = lb.map(|l| Self::materialise_constants(result, temps, &l, hir.line, li_cache));
                match (la, lb) {
                    (Some(la), Some(lb)) if la.len() == lb.len() => {
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "add", &dst, &la[i], &lb[i], hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(la), None) => {
                        // 向量 + 标量: 广播 (C32: 常量标量必须先物化)
                        let scalar = Self::scalar_operand(result, temps, &b, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "add", &dst, &la[i], &scalar, hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (None, Some(lb)) => {
                        // 标量 + 向量
                        let scalar = Self::scalar_operand(result, temps, &a, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..lb.len() {
                            let dst = format!("{}#m{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "add", &dst, &scalar, &lb[i], hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (None, None) => {
                        // 两个操作数都不是向量 -> 标量加法
                        Self::push_alu(result, MIROp::MMop, "add", &hir.result, &a, &b, hir.line);
                    }
                    _ => errors.push(Self::lane_error(if lanes.contains_key(&a) { &b } else { &a },
                                                      "component-wise add with unknown lanes", hir.line)),
                }
            }
            HIROp::HWpmat => {
                // 矩阵 x 向量: 与 HWvmul 的 (16, 4) 分支同形 (out[j] = Σ_i m[4i+j] * v[i])
                let m = hir.args.get(1).cloned().unwrap_or_default();
                let v = hir.args.get(2).cloned().unwrap_or_default();
                let (lm, lv) = (Self::lanes_of(lanes, aliases, &m).cloned(),
                                Self::lanes_of(lanes, aliases, &v).cloned());
                let (lm, lv) = match (lm, lv) {
                    (Some(lm), Some(lv)) => (
                        Some(Self::materialise_constants(result, temps, &lm, hir.line, li_cache)),
                        Some(Self::materialise_constants(result, temps, &lv, hir.line, li_cache)),
                    ),
                    other => other,
                };
                match (lm, lv) {
                    (Some(lm), Some(lv)) if lm.len() == 16 && lv.len() == 4 => {
                        let mut out: Vec<String> = Vec::new();
                        for j in 0..4usize {
                            let acc = format!("{}#mv{}", hir.result, j);
                            Self::push_alu(result, MIROp::MMop, "mul", &acc, &lm[j], &lv[0], hir.line);
                            for i in 1..4usize {
                                let t = format!("{}#mv{}t{}", hir.result, j, i);
                                Self::push_alu(result, MIROp::MMop, "mul", &t, &lm[i * 4 + j], &lv[i], hir.line);
                                Self::push_alu(result, MIROp::MMop, "add", &acc, &acc, &t, hir.line);
                            }
                            out.push(acc);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    (Some(lm), Some(lv)) if lm.len() == 4 && lv.len() == 4 => {
                        // 2x2 矩阵 (4 车道) x 2 向量: 同一公式, 行宽 2
                        let mut out: Vec<String> = Vec::new();
                        for j in 0..2usize {
                            let acc = format!("{}#mv{}", hir.result, j);
                            Self::push_alu(result, MIROp::MMop, "mul", &acc, &lm[j], &lv[0], hir.line);
                            let t = format!("{}#mv{}t1", hir.result, j);
                            Self::push_alu(result, MIROp::MMop, "mul", &t, &lm[2 + j], &lv[1], hir.line);
                            Self::push_alu(result, MIROp::MMop, "add", &acc, &acc, &t, hir.line);
                            out.push(acc);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out.clone());
                    }
                    _ => errors.push(Self::lane_error(&m,
                             "matrix-vector product with unknown lanes", hir.line)),
                }
            }
            HIROp::HWtex => {
                // tex2D/纹理采样走的是纹理单元路径 (需要采样器、滤波与地址映射), 本目标没有:
                // 明确拒绝并指出替代写法。字面量纹理取数走 HWop("wtex") -> lower_graphics -> LD。
                errors.push(CompileError {
                    message: "[MIR] tex2D sampling needs a texture sampling unit, which this target does not have;                               fetch texels with wtex(<literal texture id>, <uv>) instead".to_string(),
                    line: hir.line,
                    col: 0,
                });
            }
            HIROp::HWvdiscard => {
                // discard 的语义是"终止当前调用"; 本目标是单调用模型 -> 正确降级是 HLT
                // (已编码、已模拟、RTL 已实现), 而不是消失或 NOP。
                result.push(MIRInst {
                    op: MIROp::MTop,
                    dest: String::new(),
                    func: "hlt".to_string(),
                    line: hir.line,
                    ..MIRInst::new(MIROp::MTop)
                });
            }
            HIROp::HConst => {
                // let/赋值在 HIR 里是别名 (值 -> 名字): 别名关系由 lower() 的前置扫描收集,
                // 由 materialise_aliases 按需物化 (C20/C24 修复)。
                // C34 修复: 结果为空、实参是名字的 HConst 是**标签声明** (HBranch 的落点),
                // 必须作为 MIR 标签保留下来, 否则回边无处可去。
                let arg = hir.args.first().cloned().unwrap_or_default();
                let is_label = hir.result.is_empty()
                    && !arg.is_empty()
                    && !arg.starts_with('%')
                    && arg.parse::<i64>().is_err()
                    && !arg.starts_with("fn.");
                if is_label {
                    result.push(MIRInst { op: MIROp::MNop, label: arg, line: hir.line,
                                          ..MIRInst::new(MIROp::MNop) });
                }
            }
            HIROp::HMop => {
                let func = hir.args.first().cloned().unwrap_or_default();
                let (src1, src2, imm) = call_fields(&hir.args, temps);
                result.push(MIRInst {
                    op: MIROp::MMop,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    imm,
                    func,
                    line: hir.line,
                    ..MIRInst::new(MIROp::MMop)
                });
            }
            HIROp::HTop => {
                let func = hir.args.first().cloned().unwrap_or_default();
                let (src1, src2, imm) = call_fields(&hir.args, temps);
                result.push(MIRInst {
                    op: MIROp::MTop,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    imm,
                    func,
                    line: hir.line,
                    ..MIRInst::new(MIROp::MTop)
                });
            }
            HIROp::HBarrier => {
                result.push(MIRInst {
                    op: MIROp::MBarrier,
                    dest: hir.result.clone(),
                    line: hir.line,
                    ..MIRInst::new(MIROp::MBarrier)
                });
            }
            HIROp::HRet => {
                // C31: 返回值必须解析到**真正持有它的名字** (穿透别名链). 直接留别名名
                // ("s") 会让 LIR 新分配一个空寄存器 —— r0 里留下的就是过期的中间值。
                let mut name = hir.args.first().cloned().unwrap_or_default();
                for _ in 0..8 {
                    match aliases.get(&name) {
                        Some((src, _)) if *src != name => name = src.clone(),
                        _ => break,
                    }
                }
                // C35/C31: 返回字面量 (HLi -> MRet %temp) 也必须是真实寄存器；
                // 否则 MRet 读到一个从未物化的名字，r0 里是 0。
                let name = Self::scalar_operand(result, temps, &name, hir.line, li_cache);
                result.push(MIRInst {
                    op: MIROp::MRet,
                    dest: String::new(),
                    src1: name,
                    line: hir.line,
                    ..MIRInst::new(MIROp::MRet)
                });
            }
            HIROp::HBranch => {
                // C34 修复: 一个实参 = 无条件跳转到该标签 (结构化控制流的回边就是这种形状);
                // 两个实参 = 条件跳转 (保留原有形状, 由 LIR 侧决定是否已支持)。
                if hir.args.len() == 1 {
                    result.push(MIRInst {
                        op: MIROp::MJmp,
                        target: hir.args[0].clone(),
                        line: hir.line,
                        ..MIRInst::new(MIROp::MJmp)
                    });
                } else {
                    // C35 修复: 三实参 = (条件值, then 标签, else 标签)。then 臂紧跟分支之后,
                    // 所以测试取反: 条件为 0 时跳 else。ISA 的条件分支比较两个寄存器,
                    // 因此先物化一个零种子 (TTC rd,#0, 与常量物化同源)。
                    let cond = Self::scalar_operand(result, temps, &hir.args.first().cloned().unwrap_or_default(), hir.line, li_cache);
                    let else_label = hir.args.get(2).cloned().unwrap_or_default();
                    let then_label = hir.args.get(1).cloned().unwrap_or_default();
                    let zero = Self::materialise_value(result, 0, hir.line, li_cache);
                    result.push(MIRInst {
                        op: MIROp::MBranch,
                        dest: String::new(),
                        src1: cond,
                        src2: zero,
                        target: else_label,
                        func: then_label,
                        line: hir.line,
                        ..MIRInst::new(MIROp::MBranch)
                    });
                }
            // ── 延迟槽已删除 (2026-09-25) ──
            // 原实现每条分支后补 2 个 NOP, 声称"5 级参考核在 EXECUTE 才解析分支, 后面两条
            // 指令早已进流水"。这是**模拟器的缺陷**被写进了代码生成: gold sim 当时不冲刷前端,
            // 于是两个更年轻的指令照常执行 (隐式延迟槽)。RTL 的立场相反 —— qis_pipeline.v:917
            // 的 branch_flush 明确冲刷 IF/ID 与 ID/EX, 第二实现 isa_ref.py 也没有延迟槽。
            // 已在 sim.rs 里按 RTL 补上冲刷 (C40), 因此这 2 条 NOP 是纯浪费, 删除。

            }
            HIROp::HCall => {
                // 前端目前不发射 HCall (源码函数调用在 HIR 层已展开); 若将来发射, 必须报错,
                // 不能静默丢弃。
                errors.push(CompileError {
                    message: "[MIR] indirect call is not supported by this target (no call instruction); \
                              the callee must be inlined by the front end".to_string(),
                    line: hir.line,
                    col: 0,
                });
            }
            HIROp::HSub => {
                // C30: 目标没有减法指令 -> a - b = a + (-b), 取负 (EMQ_CPMG) 与加法都是既有编码,
                // 与点积降级用的同一套构造。原来 "-" 被映射为加法, 静默算错。
                // C41: 操作数可能是字面量字符串, 必须先物化 (否则读未写寄存器)。
                let a = Self::operand(result, temps, &hir.args.first().cloned().unwrap_or_default(), hir.line, li_cache);
                let b = Self::operand(result, temps, &hir.args.get(1).cloned().unwrap_or_default(), hir.line, li_cache);
                let neg = format!("{}#neg", hir.result);
                Self::push_alu(result, MIROp::MMop, "emq_cpmg", &neg, &b, "", hir.line);
                Self::push_alu(result, MIROp::MMop, "add", &hir.result, &a, &neg, hir.line);
            }
            HIROp::HDiv => {
                // C30: 目标没有除法器, 也没有除法编码 -> 明确拒绝 (原来静默变成加法)。
                errors.push(CompileError {
                    message: "[MIR] division has no QIS2 instruction encoding: the target has no divider; \
                              divide by scaling with a multiply, or by a power of two with a shift".to_string(),
                    line: hir.line,
                    col: 0,
                });
            }
            HIROp::HWvneg => {
                // C29: 逐车道取负 (向量减法的右半)。
                let a = hir.args.get(1).cloned().unwrap_or_default();
                match Self::lanes_of(lanes, aliases, &a).cloned() {
                    Some(la) => {
                        let la = Self::materialise_constants(result, temps, &la, hir.line, li_cache);
                        let mut out: Vec<String> = Vec::new();
                        for i in 0..la.len() {
                            let dst = format!("{}#n{}", hir.result, i);
                            Self::push_alu(result, MIROp::MMop, "emq_cpmg", &dst, &la[i], "", hir.line);
                            out.push(dst);
                        }
                        Self::insert_lanes(lanes, aliases, &hir.result.clone(), out);
                    }
                    None => errors.push(Self::lane_error(&a, "negation of a value with unknown lanes", hir.line)),
                }
            }
            HIROp::HAdd => {
                // C41: 前端会把字面量当操作数直接传下来 (while 的零种子 "0"、loop(N) 的 "-1"),
                // 必须先物化成真寄存器 —— 否则分配器给出一个从未写过的寄存器 (读到 0),
                // loop(N) 的递减于是变成"加 0", 循环永不退出。
                let src1 = Self::operand(result, temps, &hir.args.get(0).cloned().unwrap_or_default(), hir.line, li_cache);
                let src2 = Self::operand(result, temps, &hir.args.get(1).cloned().unwrap_or_default(), hir.line, li_cache);
                result.push(MIRInst {
                    op: MIROp::MWvadd,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    func: "wvadd".to_string(),
                    line: hir.line,
                    ..MIRInst::new(MIROp::MWvadd)
                });
            }
            HIROp::HMul => {
                let src1 = Self::operand(result, temps, &hir.args.get(0).cloned().unwrap_or_default(), hir.line, li_cache);
                let src2 = Self::operand(result, temps, &hir.args.get(1).cloned().unwrap_or_default(), hir.line, li_cache);
                result.push(MIRInst {
                    op: MIROp::MWvmul,
                    dest: hir.result.clone(),
                    src1,
                    src2,
                    func: "wvmul".to_string(),
                    line: hir.line,
                    ..MIRInst::new(MIROp::MWvmul)
                });
            }
            _ => {
                // GOLDEN ALIGN (lowering failure contract): 未处理的 HIR op 不再静默丢弃。
                errors.push(CompileError {
                    message: format!("[MIR] unhandled HIR operation {:?}", hir.op),
                    line: hir.line,
                    col: 0,
                });
            }
        }
    }
}

/// MIR 优化器 (O1/O2). 契约见 audit/opt_equivalence.py: 优化**不得**改变可观测语义
/// (GPR/PSI/ACC/barrier), 任何差异都是静默语义变更. 因此这里只做语义保持的变换.
pub struct MIROptimizer;

impl MIROptimizer {
    pub fn optimize(mir: &[MIRInst]) -> Vec<MIRInst> {
        // 保守实现: MIR 层保持原序, 脚手架 (MLi/MJmp/MBranch/MRet) 由 LIR 层统一
        // 消除并计入 scaffold_dropped 计数 (见 lir.rs), 而不是在这里静默丢弃 ——
        // 这样 "多少条被消除" 始终是可见的.
        mir.to_vec()
    }

    /// ── Bennett 反计算 pass 的**显式**入口 (2026-10-02 恢复) ──
    /// 为什么是显式而不是挂在 O1/O2 默认管线里:
    ///   * 注入会改变产物 => 必须与契约基线重录一起做, 那是独立的一步决定;
    ///   * `test_optimiser_preserves_behaviour_and_stream` 目前断言 O0 与 O2 **逐字节相同**,
    ///     默认开启会让该契约与注入语义互相矛盾, 需要先裁决再接线。
    /// 因此这里给出可调用、可测量、有 12 条单元测试的公开 API; 默认编译路径不变。
    /// 逆算子目前是 **MIR 层** 概念: ISA 没有独立的逆指令码位, LIR 侧按已声明占位降级为 NOP
    /// (见 lir.rs 的 RevMarker/RevEnd/CheckpointBarrier 与 `_ => LIROp::NOP` 兜底)。
    pub fn optimize_with_bennett(
        mir: &[MIRInst],
        threshold: f64,
    ) -> (Vec<MIRInst>, Result<BennettResult, BennettError>) {
        Self::optimize_with_bennett_metric(mir, threshold, GateMetric::ROnly)
    }

    /// 同上, 但门控口径显式给出 (论文 §4.2 的 (R+S)/total 用 `GateMetric::RPlusS`)。
    pub fn optimize_with_bennett_metric(
        mir: &[MIRInst],
        threshold: f64,
        metric: GateMetric,
    ) -> (Vec<MIRInst>, Result<BennettResult, BennettError>) {
        Self::optimize_with_bennett_metric_ext(mir, threshold, metric, false)
    }

    /// Same, with the opt-in inverse surface selected explicitly.
    ///
    /// `isa_rev_ext = false` is the shipped ISA and is what every existing caller gets; the
    /// flag exists so that the extension's effect can be *measured against* that baseline in
    /// one artifact rather than asserted.
    pub fn optimize_with_bennett_metric_ext(
        mir: &[MIRInst],
        threshold: f64,
        metric: GateMetric,
        isa_rev_ext: bool,
    ) -> (Vec<MIRInst>, Result<BennettResult, BennettError>) {
        let mut func = MirFunction { name: String::from("main"), insts: mir.to_vec() };
        let r = BennettPass::run_with_metric_ext(&mut func, threshold, metric, isa_rev_ext);
        (func.insts, r)
    }

    /// Fully armed: the opt-in inverse surface **and** the landmark-suppression handle.
    ///
    /// This is the entry point paper ④'s acceptance criterion A-1/H2 needs
    /// (`ACCEPTANCE.md` §2): with `suppress_landmarks = true` the Bennett clock's
    /// `RevMarker` / `CheckpointBarrier` / `RevEnd` landmarks are not emitted, and
    /// **nothing else changes** — Pass 1-3 and every Pass 4 decision are byte-identical to
    /// `optimize_with_bennett_metric_ext`.  The difference between the two arms is therefore
    /// attributable to the landmarks themselves, which is what makes the measurement mean
    /// something rather than merely differ.
    ///
    /// `suppress_landmarks = false` reproduces the shipped path exactly.
    pub fn optimize_with_bennett_armed(
        mir: &[MIRInst],
        threshold: f64,
        metric: GateMetric,
        isa_rev_ext: bool,
        suppress_landmarks: bool,
    ) -> (Vec<MIRInst>, Result<BennettResult, BennettError>) {
        Self::optimize_with_bennett_r2(mir, threshold, metric, isa_rev_ext,
                                       suppress_landmarks, false)
    }

    /// Fully armed **including R2**: the landmark handle, the live-out copy and the undo leg.
    ///
    /// `r2 = false` reproduces `optimize_with_bennett_armed` exactly.
    pub fn optimize_with_bennett_r2(
        mir: &[MIRInst],
        threshold: f64,
        metric: GateMetric,
        isa_rev_ext: bool,
        suppress_landmarks: bool,
        r2: bool,
    ) -> (Vec<MIRInst>, Result<BennettResult, BennettError>) {
        let mut func = MirFunction { name: String::from("main"), insts: mir.to_vec() };
        let r = BennettPass::run_r2(&mut func, threshold, metric, isa_rev_ext,
                                    suppress_landmarks, r2);
        (func.insts, r)
    }
}

// ═══════════════════════════════════════════════════════════════
//  Bennett 反计算 Pass (论文 §4 Compile-Time Bennett Uncompute)
//  dest-lifetime 分析 + R/S/I 三态分类 + 70% 门控 + 逆算子注入
// ═══════════════════════════════════════════════════════════════

/// Bennett pass 错误类型 (错误处理用 Result<T, BennettError>).
#[derive(Debug, Clone, PartialEq)]
pub enum BennettError {
    /// 空函数 (无指令可分析).
    EmptyFunction,
    /// 非法阈值, 必须落在 [0.0, 1.0].
    InvalidThreshold(f64),
}

/// 指令可逆性三态分类 (论文 §3.5 Tab. revclass, 对应 qis_pkg.vh 指令族).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevClass {
    /// FullyReversible — 无损逆算子存在 (QOP 单元 / WOP 线性 / EMQ 旋转 / SCALAR ADD / SYS).
    R,
    /// SoftReversible — 带误差界 ε 的近似逆算子 (ArgMaxDiscard / QuantizationTruncation).
    S,
    /// Irreversible — 无逆算子, 需 checkpoint/restore (POP/LSU/BRH-cond/MAX/HLT/SEC).
    I,
}

/// Bennett clock 四阶段标记 (论文 §4.3 Fig.4: Forward→Compute→Reverse→Cleanup).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BennettPhase {
    Forward,
    Compute,
    Reverse,
    Cleanup,
}

/// MIR 函数 (Bennett pass 的操作单元).
#[derive(Debug, Clone)]
pub struct MirFunction {
    pub name: String,
    pub insts: Vec<MIRInst>,
}

/// 门控所用的"可逆比"口径 —— **这正是 2026-08 审计 §MAJOR 记下的那个不一致**:
/// 论文 §4.2 与 `bennett_energy_analyzer.py` 用 (R+S)/total, 而本 pass 一直用 R/total,
/// 两种口径给出不同的通过数 (5/6 vs 2/6)。以前它只写在注释里、代码只实现一种, 于是
/// 论文、Python 分析器、Rust pass 三方各说各话。现在把它**变成显式参数**, 两种口径都实现,
/// 谁在用什么一目了然 (`papers/AUDIT_2026_REPORTS.json:543` 是这条发现的原始记录)。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateMetric {
    /// 只用全可逆 (R) 占比 —— `bench_reversible.py` 与历史 `BennettPass::run` 的口径。
    ROnly,
    /// 全可逆 + 软可逆 ((R+S)/total) —— 论文 §4.2 与 `bennett_energy_analyzer.py` 的口径。
    RPlusS,
}

impl Default for GateMetric {
    fn default() -> Self { GateMetric::ROnly }
}

/// Bennett pass 运行结果统计.
#[derive(Debug, Clone)]
pub struct BennettResult {
    pub injected_count: usize,
    pub skipped_count: usize,
    /// Pass 2 的分类计数 (R/S/I)。放进结果里是为了让报告自描述: 评测脚本此前只能
    /// 从各自的混合常量里推这些数, 那正是账本 C46 记录的口径混淆。
    pub r_count: usize,
    pub s_count: usize,
    pub i_count: usize,
    /// Pass 4 认定的"合格逆算子注入点"数 (coverage 的分母)。**独立测量**: 它是
    /// dest-last-use 位点数, 不再与 injected 在同一个分支里自增 (那使 coverage 恒为 1)。
    pub eligible_count: usize,
    /// 数学逆存在、但**本 ISA 没有编码**的位点数。目前是除 QFT 以外全部族的逆;
    /// 它们被原样保留, 不会被悄悄发成正向指令。
    pub unencodable_count: usize,
    /// 真正落成一条 ISA 逆指令的位点数 (等于 injected_count; 单列以便论文引用)。
    pub encodable_inverse_count: usize,
    /// 逆算子存在 (甚至可编码), 但该运算**就地**作用于共享状态, 因此拒绝注入的位点数。
    /// 这是与"没有编码"相互独立的第二个拒绝理由: 本 ISA 里唯一可编码的逆 (qfft/qifft)
    /// 恰好就是就地运算, 而所有寄存器受限的运算都没有逆编码。
    pub in_place_count: usize,
    /// 注入完成后 MIR 的指令数。**这是 `qslc bennett --json` 此前没有的量**: 报告发的是
    /// `mir_instructions`(注入**前**), 而产物容器自己的 `n_words` 计的是发射**后**的字数,
    /// 二者在 3/4 个正工作量上对不上 (`BASELINE.md` §1.2 记为"未调和的记账差")。地标被
    /// 抑制时这两者才第一次相等, 所以这个字段是 A-1/A-2 判据的读数。
    pub post_injection_mir: usize,
    /// 本次运行是否抑制了时钟地标 (RevMarker / CheckpointBarrier / RevEnd)。
    /// 默认 false, 即随货行为; `--no-landmarks` 置真。
    pub landmarks_suppressed: bool,
    pub threshold_met: bool,
    pub r_fraction: f64,
    pub s_fraction: f64,
    pub i_fraction: f64,
    pub coverage: f64,
    /// 本次门控实际使用的口径与判定值 (消除"通过了吗? 按哪个口径?"的歧义)。
    pub gate_metric: GateMetric,
    pub gate_value: f64,
    /// ── OPT-IN INVERSE SURFACE ──
    /// Which inverse opcodes the extension actually emitted, and how many times each, in the
    /// order `(byte, opcode name, count)`.  Empty unless `isa_rev_ext` was on, and empty on the
    /// shipped ISA even when the pass injected (the shipped surface has one inverse, and the
    /// artifact already reports that one as `injected_count`).  Exists so that "the extension
    /// realises N sites" always comes with *which* encodings did the realising.
    pub extension_inverses: Vec<(&'static str, &'static str, usize)>,
}

/// 评测入口: 从 QSL 源码拿到**前端真实 MIR** (opt_level > 0 时再跑一遍优化器)。
///
/// 存在的理由 (账本 C46): 论文与 `bench_reversible.py` 里的 R/S/I 比值此前来自
/// "文档化指令混合"合成的 MIR, 与编译器真正产出的 MIR 不是一回事 —— 前端会发
/// 字面量物化 (`MLi`)、`pass` 别名和 `MRet`, 三者按分类都是 I 类。`qslc bennett`
/// 走这条路径, 让评测能落在真实产物上。
pub fn compile_mir_for_eval(source: &str, opt_level: u8) -> Result<Vec<MIRInst>, String> {
    let mut lexer = crate::token::Lexer::new(source);
    let tokens = lexer.tokenize();
    let mut parser = crate::ast::Parser::new(tokens);
    let program = parser.parse_program().map_err(|e| format!("{}", e))?;
    let mut hb = crate::hir::HIRBuilder::new();
    let hir = hb.build(&program);
    let (mir, errs) = MIRBuilder::lower(&hir);
    if !errs.is_empty() {
        return Err(format!("lowering errors: {:?}", errs));
    }
    if opt_level == 0 {
        return Ok(mir);
    }
    Ok(MIROptimizer::optimize(&mir))
}

/// 编译期 Bennett 反计算 pass (论文 §4).
pub struct BennettPass;

impl BennettPass {
    /// 默认 70% 门限 (论文 §4.2). 口径由 `GateMetric` 决定 —— 见该枚举的说明:
    /// 论文/Python 分析器用 (R+S)/total, 历史 `run` 用 R/total, 两者通过数不同。
    pub const DEFAULT_THRESHOLD: f64 = 0.70;

    /// 主入口 (历史口径: 门控用 **R/total**, 与 `bench_reversible.py` 一致).
    /// 需要论文 §4.2 的 (R+S)/total 口径时用 `run_with_metric`。
    pub fn run(mir: &mut MirFunction, threshold: f64) -> Result<BennettResult, BennettError> {
        Self::run_with_metric(mir, threshold, GateMetric::ROnly)
    }

    /// 主入口: 对 MIR 函数运行 Bennett 反计算 pass, 门控口径显式给出.
    ///
    /// 算法 5 步:
    ///   Pass 1 Liveness   — 计算 dest-last-use 位点
    ///   Pass 2 Classify    — 统计 R/S/I 比例
    ///   Pass 3 Threshold   — 按 metric 选出的比值 >= threshold 才注入, 否则跳过
    ///   Pass 4 Inject      — 在 dest-last-use 位点注入逆算子; I 类前插 CheckpointBarrier
    ///   Pass 5 Clock       — 用 RevMarker/RevEnd 包裹 forward→compute→reverse→cleanup
    pub fn run_with_metric(mir: &mut MirFunction, threshold: f64, metric: GateMetric)
        -> Result<BennettResult, BennettError> {
        Self::run_with_metric_ext(mir, threshold, metric, false)
    }

    /// 主入口 (扩展面显式): 与 `run_with_metric` 同一算法, 只多一个"逆面开关"。
    ///
    /// `isa_rev_ext = false` 时逐分支与 `run_with_metric` 相同 —— 这是被钉住的随货行为;
    /// 置真在过去只放宽 Pass 4 的**可编码性**判据 (V-4 删除了那张表, 见 `emit_forward`),
    /// 从不放宽"就地运算不注入"这条与编码无关的规则。
    pub fn run_with_metric_ext(mir: &mut MirFunction, threshold: f64, metric: GateMetric,
                               isa_rev_ext: bool)
        -> Result<BennettResult, BennettError> {
        Self::run_armed(mir, threshold, metric, isa_rev_ext, false)
    }

    /// 主入口 (完全武装): 在扩展面之上再给一个**地标抑制**开关。
    ///
    /// `suppress_landmarks` 是 paper ④ 的 A-1/H2 判据仪器 (`ACCEPTANCE.md` §2):
    /// 随货的实现把 Bennett 时钟发成 RevMarker + 每个 I 类指令前的 CheckpointBarrier +
    /// RevEnd, 而这三个地标占了该 pass 每已实现逆新增字数的 6.5/7.5 = 86.7 %
    /// (`BASELINE.md` §1.5)。设计的主张是"时钟进编码后地标不再发射", 这个开关就是去
    /// 测它的那把手柄。
    ///
    /// **它只动发射面。** Pass 1-3 与 Pass 4 的全部判定 (可编码性、就地判据、门控) 逐字
    /// 不变, 所以两臂之差可以直接归因于地标本身, 而不是某个被顺手放宽的过滤器。
    /// `suppress_landmarks = false` 时与 `run_with_metric_ext` 逐分支相同 —— 默认路径不变。
    pub fn run_armed(mir: &mut MirFunction, threshold: f64, metric: GateMetric,
                     isa_rev_ext: bool, suppress_landmarks: bool)
        -> Result<BennettResult, BennettError> {
        Self::run_r2(mir, threshold, metric, isa_rev_ext, suppress_landmarks, false)
    }

    /// ── R2: the fully armed entry point (the R2 transform itself is V-4's deletion) ──
    ///
    /// **After V-4 this pass emits the forward program and nothing else** (`V1_STANDALONE_ISA.md`
    /// §4): no landmark word, no per-site inverse, no snapshot pair.  The `r2`/`suppress_landmarks`
    /// parameters are kept so every caller and every instrument keeps working, and are inert.
    ///
    /// What `r2 = true` used to add -- a 512-bit snapshot of the wave field (`OP_PSI_SAVE 0x1E`) at
    /// the region close, and an undo leg replaying the region's wave operations in reverse order --
    /// is now the **machine's** job (`sim.rs`'s eight decode arms and its `H_stack`, `DESIGN.md`
    /// §2.2/§3.2), so there is nothing left for the compiler to emit for it.  **`r2 = false` still
    /// reproduces `run_armed` exactly**, trivially: both return the input.
    pub fn run_r2(mir: &mut MirFunction, threshold: f64, metric: GateMetric,
                  isa_rev_ext: bool, suppress_landmarks: bool, r2: bool)
        -> Result<BennettResult, BennettError> {
        if !(0.0..=1.0).contains(&threshold) {
            return Err(BennettError::InvalidThreshold(threshold));
        }
        if mir.insts.is_empty() {
            return Err(BennettError::EmptyFunction);
        }
        let input_len = mir.insts.len();

        // Pass 1: Liveness Analysis — dest-last-use 位点.
        let last_use = Self::analyze_lifetimes(&mir.insts);

        // Pass 2: Reversibility Classification — R/S/I 比例.
        let (r_count, s_count, i_count) = Self::classify_all(&mir.insts);
        let total = mir.insts.len() as f64;
        let r_fraction = r_count as f64 / total;
        let s_fraction = s_count as f64 / total;
        let i_fraction = i_count as f64 / total;
        let gate_value = match metric {
            GateMetric::ROnly => r_fraction,
            GateMetric::RPlusS => r_fraction + s_fraction,
        };

        // Pass 3: Threshold Gating.
        if gate_value < threshold {
            return Ok(BennettResult {
                injected_count: 0,
                skipped_count: 0,
                r_count,
                s_count,
                i_count,
                eligible_count: 0,
                unencodable_count: 0,
                encodable_inverse_count: 0,
                in_place_count: 0,
                // 门在分析之前就关了, 什么都没发射: 产物就是输入, 地标一个也没发。
                post_injection_mir: input_len,
                landmarks_suppressed: suppress_landmarks,
                threshold_met: false,
                r_fraction,
                s_fraction,
                i_fraction,
                coverage: 0.0,
                gate_metric: metric,
                gate_value,
                extension_inverses: Vec::new(),
            });
        }

        // Pass 4 + 5: the forward program, and nothing else (V-4: `emit_forward`).
        let (injected, skipped, eligible, unencodable, in_place, ext_inverses) =
            Self::emit_forward(mir, &last_use, isa_rev_ext, suppress_landmarks, r2);
        let coverage = if eligible == 0 {
            1.0
        } else {
            injected as f64 / eligible as f64
        };
        let post_injection_mir = mir.insts.len();

        Ok(BennettResult {
            injected_count: injected,
            skipped_count: skipped,
            r_count,
            s_count,
            i_count,
            eligible_count: eligible,
            unencodable_count: unencodable,
            encodable_inverse_count: injected,
            in_place_count: in_place,
            post_injection_mir,
            landmarks_suppressed: suppress_landmarks,
            threshold_met: true,
            r_fraction,
            s_fraction,
            i_fraction,
            coverage,
            gate_metric: metric,
            gate_value,
            extension_inverses: ext_inverses,
        })
    }

    /// Pass 1: 对每个源寄存器记录最后一次被读取的指令索引 (dest-last-use 映射).
    pub fn analyze_lifetimes(insts: &[MIRInst]) -> std::collections::HashMap<String, usize> {
        let mut last_use: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (i, inst) in insts.iter().enumerate() {
            if !inst.src1.is_empty() {
                last_use.insert(inst.src1.clone(), i);
            }
            if !inst.src2.is_empty() {
                last_use.insert(inst.src2.clone(), i);
            }
        }
        last_use
    }

    /// dest 在 idx 之后是否仍被读取 (论文 §4.1 `_used_after(idx, mir)` 辅助).
    pub fn used_after(insts: &[MIRInst], dest: &str, idx: usize) -> bool {
        insts.iter().skip(idx + 1).any(|inst| inst.src1 == dest || inst.src2 == dest)
    }

    /// Pass 2: 统计 R/S/I 指令数量.
    fn classify_all(insts: &[MIRInst]) -> (usize, usize, usize) {
        let mut r = 0usize;
        let mut s = 0usize;
        let mut i = 0usize;
        for inst in insts {
            match Self::classify(&inst.op, &inst.func) {
                RevClass::R => r += 1,
                RevClass::S => s += 1,
                RevClass::I => i += 1,
            }
        }
        (r, s, i)
    }

    /// 指令三态分类 (论文 §3.5, 对应 qis_pkg.vh 指令族).
    pub fn classify(op: &MIROp, func: &str) -> RevClass {
        match op {
            // QOP 量子四元 — 全可逆 (R, 共轭转置).
            MIROp::MQop => match func {
                // `qfft` is the wave-field FFT: a unitary transform of the same family as the
                // others, and the only one whose inverse has an opcode (QIFFT 0x03).  It was
                // missing from this list, so it classified as irreversible.
                "qq" | "qft" | "qfft" | "qwt" | "qent" => RevClass::R,
                _ => RevClass::I,
            },
            // WOP 波算子 — WCONV/WATT/WNORM 可逆 (R), WPOOL 软可逆 (S).
            MIROp::MWop => match func {
                "wconv" | "watt" | "wnorm" => RevClass::R,
                "wpool" => RevClass::S,
                _ => RevClass::I,
            },
            // MOP 矩阵 — MSP/MRT (ArgMaxDiscard) / MAC/MMA (QuantTrunc) 软可逆 (S).
            MIROp::MMop => match func {
                "msp" | "mrt" | "mac" | "mma" => RevClass::S,
                _ => RevClass::I,
            },
            // TOP — TTC/TTM/TTQ 软可逆 (S), EMQ_* 可逆 (R), POP_* 不可逆 (I).
            MIROp::MTop => match func {
                "ttc" | "ttm" | "ttq" => RevClass::S,
                "emq_rabi" | "emq" | "emq_cpmg" => RevClass::R,
                _ => RevClass::I,
            },
            // SCALAR — ADD 自逆 (R), MUL 软可逆 (S), WNORM 自逆 (R).
            MIROp::MWvadd => RevClass::R,
            MIROp::MWvmul => RevClass::S,
            MIROp::MWvnorm => RevClass::R,
            // SYS — BARRIER/NOP 自逆 (R).
            MIROp::MBarrier | MIROp::MNop => RevClass::R,
            // 控制流/终止/加载 — 不可逆 (I).
            MIROp::MJmp | MIROp::MBranch | MIROp::MRet | MIROp::MLi | MIROp::MWvdiscard => RevClass::I,
            // 向量内置 — 未列入 45 条 ISA (v3.3 SSOT), 保守视为不可逆 (I).
            MIROp::MWvconstruct | MIROp::MWvswiz | MIROp::MWdot | MIROp::MWvcross
            | MIROp::MWvlerp | MIROp::MWvsat | MIROp::MWvclamp | MIROp::MWpmat
            | MIROp::MWtex => RevClass::I,
            // Bennett 逆算子与 clock 界标 — 视为 R (不重复注入).
            MIROp::MQqReverse | MIROp::MQftReverse | MIROp::MQwtReverse | MIROp::MQentReverse
            | MIROp::MWconvReverse | MIROp::MWattReverse | MIROp::MWnormReverse
            | MIROp::MEmqRabiReverse | MIROp::MEmqCpmgReverse | MIROp::MWvaddReverse
            | MIROp::MWpoolReverse | MIROp::MMspReverse | MIROp::MMrtReverse
            | MIROp::MMacReverse | MIROp::MMmaReverse | MIROp::MMulReverse
            | MIROp::MTtcReverse | MIROp::MTtmReverse | MIROp::MTtqReverse
            | MIROp::CheckpointBarrier | MIROp::RevMarker | MIROp::RevEnd => RevClass::R,
        }
    }

    /// Pass 4 + 5, as v1 defines them: **the compiler emits the forward program and nothing else.**
    ///
    /// `V1_STANDALONE_ISA.md` §4 (V-4): *"Delete the compiler's inverse selection … The compiler emits
    /// the forward program and nothing else."*  `DESIGN.md` §2.1: *"No inverse opcode is allocated, no
    /// byte is spent, and no inverse instruction is emitted"*; §3.1: *"No landmark word is emitted at
    /// all."*  So there is nothing for this function to add: its input IS its output.
    ///
    /// `eligible` keeps its documented meaning ("dest-last-use sites, measured independently"): it is
    /// a liveness fact about the forward program and needs no inverse table.  The other four counts
    /// are zero because they described a transform that no longer exists -- the machine's own
    /// bookkeeping (`sim.rs`'s eight decode arms and its `H_stack`) is what replaces them, and the
    /// criteria that read these counters are re-derived in V-5.
    ///
    /// The four flags are kept in the signature so `run_armed` / `run_r2` /
    /// `optimize_with_bennett_*` / `qslc bennett --r2 --no-landmarks` and the instruments that drive
    /// them (`scripts/v4_delta.py`, `scripts/v4_atomicity.py`) keep working unchanged.  They are
    /// inert by construction: `--no-landmarks` asked for the absence of landmark words and there are
    /// none, and `--r2` selected the snapshot arm whose emitter is gone.
    fn emit_forward(
        mir: &mut MirFunction,
        _last_use: &std::collections::HashMap<String, usize>,
        _isa_rev_ext: bool,
        _suppress_landmarks: bool,
        _r2: bool,
    ) -> (usize, usize, usize, usize, usize, Vec<(&'static str, &'static str, usize)>) {
        let eligible = mir.insts.iter().enumerate()
            .filter(|(i, inst)| !inst.dest.is_empty()
                                && !Self::used_after(&mir.insts, &inst.dest, *i))
            .count();
        (0, 0, eligible, 0, 0, Vec::new())
    }

    /// 指令在 Bennett clock 中的阶段 (用于验证四阶段重排).
    pub fn phase_of(inst: &MIRInst) -> BennettPhase {
        match inst.op {
            MIROp::RevMarker => BennettPhase::Forward,
            MIROp::RevEnd => BennettPhase::Cleanup,
            _ => {
                if Self::is_reverse_op(&inst.op) {
                    BennettPhase::Reverse
                } else {
                    BennettPhase::Compute
                }
            }
        }
    }

    /// 判断是否为 Bennett 逆算子.
    pub fn is_reverse_op(op: &MIROp) -> bool {
        matches!(
            op,
            MIROp::MQqReverse | MIROp::MQftReverse | MIROp::MQwtReverse | MIROp::MQentReverse
            | MIROp::MWconvReverse | MIROp::MWattReverse | MIROp::MWnormReverse
            | MIROp::MEmqRabiReverse | MIROp::MEmqCpmgReverse | MIROp::MWvaddReverse
            | MIROp::MWpoolReverse | MIROp::MMspReverse | MIROp::MMrtReverse
            | MIROp::MMacReverse | MIROp::MMmaReverse | MIROp::MMulReverse
            | MIROp::MTtcReverse | MIROp::MTtmReverse | MIROp::MTtqReverse
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{LIRBuilder, LIROp, QISEmitter};
    use crate::sim::{load_qis_binary, QISOp, QISSimulator};
    use crate::QSLCompiler;

    /// ── V-4's own witness: the emitted program IS the forward program ──
    ///
    /// After V-4 there is no transform left to observe, so the invariant has to be asserted
    /// directly.  This is the unit-level form of `scripts/v4_atomicity.py`'s half (b): if one
    /// landmark, one `*Reverse` op or one snapshot word survives the deletion, this fails.
    #[test]
    fn test_v4_emits_the_forward_program_and_nothing_else() {
        let cases: Vec<Vec<MIRInst>> = vec![
            vec![mirop(MIROp::MWop, "%r1", "psi", "wconv"),
                 mirop(MIROp::MWop, "%r3", "psi", "watt"),
                 mirop(MIROp::MRet, "", "%r7", "")],
            vec![mirop(MIROp::MWvadd, "%r7", "%k1", "wvadd"),
                 mirop(MIROp::MRet, "", "%r7", "")],
        ];
        let mut checked = 0usize;
        for mir in cases.iter() {
            for (suppress, r2) in [(false, false), (true, true)] {
                let (out, rep) = MIROptimizer::optimize_with_bennett_r2(
                    mir, 0.0, GateMetric::RPlusS, false, suppress, r2);
                let rep = rep.expect("the pass must not error on a non-empty function");
                assert_eq!(format!("{:?}", out), format!("{:?}", mir),
                           "the emitted program must BE the forward program");
                assert!(out.iter().all(|m| !BennettPass::is_reverse_op(&m.op)),
                        "no reverse operator may be emitted: {:?}", out);
                assert!(out.iter().all(|m| m.func != "psi_save" && m.func != "psi_restore"
                                          && m.func != "psi_save_marker"),
                        "no snapshot word may be emitted: {:?}", out);
                assert!(out.iter().all(|m| !matches!(m.op, MIROp::RevMarker | MIROp::RevEnd
                                                          | MIROp::CheckpointBarrier)),
                        "no landmark word may be emitted: {:?}", out);
                assert_eq!(rep.injected_count, 0, "nothing is injected");
                assert_eq!(rep.post_injection_mir, mir.len(), "no word is added");
                checked += 1;
            }
        }
        assert!(checked > 0, "no source shape compiled; the witness proved nothing");
    }

    /// ── R2 / A-6: a snapshot must never be taken with nothing to undo ──
    ///
    /// Regression witness for A-6's falsification. It exists because the *corpus-level* falsifier
    /// died: the six `*.clean.qs` points that used to pay `psi_save + 2 x psi_restore` for zero
    /// served sites became byte-identical between the arms once the `dest_live` guard landed, so
    /// **no program in the corpus can fail A-6 any more** (measured over 26 programs x 3 C7
    /// points = 78 point measurements by `scripts/a6_falsifier.py`). A criterion satisfied by
    /// removing every test that could break it is not satisfied, and the independent measurement
    /// said so in as many words.
    ///
    /// So the invariant is asserted at the level of the **pass** rather than of one workload: if a
    /// `psi_save` is emitted, at least one inverse must be emitted with it. That is exactly the
    /// failing shape -- `psi_save` with an empty undo leg, i.e. cost paid and nothing bought --
    /// and it now holds for every program by construction, not for the ones we happened to run.
    #[test]
    fn test_r2_never_saves_without_something_to_undo() {
        let mut checked = 0usize;
        // Build the MIR directly and drive the pass, so the witness tests the PASS rather than
        // whichever front-end shape happens to compile.  `imm` is set on the wave ops because the
        // R2 table is operand-dependent (`watt` at an even scale has no inverse function).
        for (i, with_wave) in [true, false].iter().enumerate() {
            let mut mir = Vec::new();
            if *with_wave {
                let mut conv = mirop(MIROp::MWop, "%r1", "psi", "wconv");
                conv.imm = 4;
                let mut att = mirop(MIROp::MWop, "%r3", "psi", "watt");
                att.imm = 8;
                mir.push(conv);
                mir.push(att);
            }
            mir.push(mirop(MIROp::MRet, "", "%r7", ""));
            let (out, _rep) = MIROptimizer::optimize_with_bennett_r2(
                &mir, 0.0, GateMetric::RPlusS, false, true, true);
            let saves = out.iter().filter(|m| m.func == "psi_save").count();
            // A restore-derived inverse lowers to PSI_RESTORE, so the undo leg is counted in the
            // MACHINE, not in the MIR -- that is what a reader of the emitted program sees.
            let undo = out.iter().filter(|m| {
                m.func == "psi_restore" || BennettPass::is_reverse_op(&m.op)
            }).count();
            // ── V-4: the invariant is now that NEITHER word exists ──
            // The previous form of this witness (`if saves > 0 { assert!(undo > 0) }`) became
            // vacuously true the moment the pass stopped emitting saves, so the absence is
            // asserted directly instead -- and the case index is kept in the message so a failure
            // still says which source shape broke it.
            assert_eq!(saves, 0, "case #{}: V-4: no snapshot word is emitted", i);
            assert_eq!(undo, 0, "case #{}: V-4: no undo word is emitted", i);
            checked += 1;
        }
        assert!(checked > 0, "no source shape compiled; the witness proved nothing");
    }

    /// 编译 (O2) 并把产物写到临时文件; 失败即测试失败。
    fn compile_ok(src: &str, tag: &str) -> String {
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join(format!("mir_contract_{}.qis2", tag));
        let r = compiler.compile(src, path.to_str().unwrap());
        assert!(r.success, "{} must compile: {:?}", tag, r.errors);
        path.to_str().unwrap().to_string()
    }

    fn compile_err(src: &str, tag: &str) -> String {
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join(format!("mir_contract_{}.qis2", tag));
        let r = compiler.compile(src, path.to_str().unwrap());
        assert!(!r.success, "{} must be refused", tag);
        r.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>().join(" | ")
    }

    /// 跑完并把通用寄存器与累加器取出来。
    fn state_of(path: &str) -> ([u32; 16], u64) {
        let insts = load_qis_binary(path).expect("load");
        let mut sim = QISSimulator::new(insts);
        sim.run(10000);
        (sim.regs.gpr, sim.regs.acc)
    }

    fn ops_of(path: &str) -> Vec<QISOp> {
        load_qis_binary(path).expect("load").iter().map(|i| i.op).collect()
    }

    // ---- C30: 减法必须是减法 ----

    #[test]
    fn test_subtraction_is_not_addition() {
        // 原缺陷: hir 把非 "+"/"*" 的二元运算全部映射为加法, 7-3 静默算出 10。
        let p = compile_ok(
            "fn main() {\n    let x: scalar = 7;\n    let y: scalar = 3;\n    let d: scalar = x - y;\n    barrier;\n    return d;\n}\n",
            "sub");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 4, "7 - 3 must be 4");
    }

    #[test]
    fn test_subtraction_lowers_to_negate_plus_add() {
        // 目标没有减法指令: a - b 用取负 (EMQ_CPMG) + 加法两条既有编码合成。
        let p = compile_ok(
            "fn main() {\n    let x: scalar = 7;\n    let y: scalar = 3;\n    let d: scalar = x - y;\n    barrier;\n    return d;\n}\n",
            "subenc");
        let ops = ops_of(&p);
        assert!(ops.contains(&QISOp::EMQ_CPMG), "subtraction must negate: {:?}", ops);
        assert!(ops.contains(&QISOp::ADD), "subtraction must add: {:?}", ops);
    }

    #[test]
    fn test_division_has_no_encoding() {
        // 除法在目标上没有编码: 必须硬拒绝 (原实现静默变成加法)。
        let msg = compile_err(
            "fn main() {\n    let x: scalar = 8;\n    let y: scalar = 2;\n    let d: scalar = x / y;\n    barrier;\n    return d;\n}\n",
            "div");
        assert!(msg.contains("no QIS2 instruction encoding"), "got: {}", msg);
    }

    // ---- C29: 向量运算必须走车道展开 ----

    #[test]
    fn test_vector_multiply_is_lane_expanded() {
        let p = compile_ok(
            "fn main() {\n    let q: float4 = float4(1, 2, 3, 4);\n    let c: float4 = q * q;\n    let s: scalar = dot(c, q);\n    barrier;\n    return s;\n}\n",
            "vmul");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 1 + 8 + 27 + 64, "lane-wise square then dot");
    }

    #[test]
    fn test_vector_add_is_lane_expanded() {
        let p = compile_ok(
            "fn main() {\n    let q: float4 = float4(1, 2, 3, 4);\n    let r: float4 = q + q;\n    let s: scalar = dot(r, q);\n    barrier;\n    return s;\n}\n",
            "vadd");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 2 * (1 + 4 + 9 + 16));
    }

    #[test]
    fn test_vector_subtract_is_lane_expanded_and_zeroes() {
        // 向量减法的右半是逐车道取负; 自身相减必须得到零向量。
        let p = compile_ok(
            "fn main() {\n    let q: float4 = float4(5, 6, 7, 8);\n    let z: float4 = q - q;\n    let s: scalar = dot(z, q);\n    barrier;\n    return s;\n}\n",
            "vsub");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 0, "q - q must be the zero vector");
    }

    #[test]
    fn test_vector_scalar_multiply_broadcasts() {
        let p = compile_ok(
            "fn main() {\n    let q: float4 = float4(2, 2, 2, 2);\n    let c: float4 = q * 3;\n    let s: scalar = dot(c, q);\n    barrier;\n    return s;\n}\n",
            "vbcast");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 4 * (2 * 3 * 2));
    }

    #[test]
    fn test_matrix_vector_product() {
        // 4x4 单位阵 x 向量 = 向量本身 (行主序车道展开)
        let p = compile_ok(
            "fn main() {\n    let m: float4x4 = float4x4();\n    let v: float4 = float4(1, 2, 3, 4);\n    let r: float4 = m * v;\n    let s: scalar = dot(r, v);\n    barrier;\n    return s;\n}\n",
            "pmat");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 0, "zero matrix times a vector is the zero vector");
    }

    // ---- 优化档必须语义保持 ----

    #[test]
    fn test_optimiser_preserves_behaviour_and_stream() {
        let src = "fn main() {\n    let a: scalar = qq(3);\n    let b: scalar = a + 4;\n    let c: scalar = b * 2;\n    barrier;\n    return c;\n}\n";
        let p0 = std::env::temp_dir().join("mir_contract_opt0.qis2");
        let p2 = std::env::temp_dir().join("mir_contract_opt2.qis2");
        assert!(QSLCompiler::new(0).compile(src, p0.to_str().unwrap()).success);
        assert!(QSLCompiler::new(2).compile(src, p2.to_str().unwrap()).success);
        let (g0, a0) = state_of(p0.to_str().unwrap());
        let (g2, a2) = state_of(p2.to_str().unwrap());
        assert_eq!(g0, g2, "optimisation changed observable registers");
        assert_eq!(a0, a2, "optimisation changed the accumulator");
        assert_eq!(
            std::fs::read(p0.as_path()).unwrap(),
            std::fs::read(p2.as_path()).unwrap(),
            "O0 and O2 must emit the same stream"
        );
    }

    // ---- C28: 立即数必须精确且越界必须拒绝 ----

    #[test]
    fn test_wide_immediate_survives_lowering() {
        // 原缺陷: 超过 i32::MAX 的整数字面量被当作小数经 Q8.8 折算并饱和到 2147483647。
        let p = compile_ok(
            "fn main() {\n    let x: wave = qq(0);\n    let b: wave = msp(x, 1);\n    let f: wave = qwt(b, 3584909441);\n    barrier;\n    return f;\n}\n",
            "wideimm");
        let insts = load_qis_binary(&p).expect("load");
        assert!(
            insts.iter().any(|i| i.imm == 3584909441),
            "the literal must survive as a 32-bit payload: {:?}",
            insts.iter().map(|i| i.imm).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_out_of_range_immediate_refused() {
        let msg = compile_err(
            "fn main() {\n    let x: wave = qq(0);\n    let b: wave = msp(x, 1);\n    let f: wave = qwt(b, 4294967296);\n    barrier;\n    return f;\n}\n",
            "immrange");
        assert!(msg.contains("not representable as a 32-bit immediate"), "got: {}", msg);
    }

    #[test]
    fn test_literal_binding_is_materialised() {
        // C24 回归锁: 字面量绑定曾被降级成"从不存在的寄存器复制", mul(5,5) 算出 0。
        let p = compile_ok(
            "fn main() {\n    let x: scalar = 5;\n    let y: scalar = mul(x, x);\n    barrier;\n    return y;\n}\n",
            "constbind");
        let (gpr, _) = state_of(&p);
        assert_eq!(gpr[0], 25, "mul(5,5) must be 25");
    }

    // ── 测试辅助构造器 ──
    fn mqop(dest: &str, src1: &str, func: &str) -> MIRInst {
        let mut i = MIRInst::new(MIROp::MQop);
        i.dest = dest.to_string();
        i.src1 = src1.to_string();
        i.func = func.to_string();
        i
    }
    fn mli(dest: &str) -> MIRInst {
        let mut i = MIRInst::new(MIROp::MLi);
        i.dest = dest.to_string();
        i
    }
    fn mmop(dest: &str, src1: &str, func: &str) -> MIRInst {
        let mut i = MIRInst::new(MIROp::MMop);
        i.dest = dest.to_string();
        i.src1 = src1.to_string();
        i.func = func.to_string();
        i
    }
    fn mtop(dest: &str, src1: &str, func: &str) -> MIRInst {
        let mut i = MIRInst::new(MIROp::MTop);
        i.dest = dest.to_string();
        i.src1 = src1.to_string();
        i.func = func.to_string();
        i
    }
    /// 任意 op + func 的构造器 (前端 MIR 里波算子走 MWop, 不是 MQop).
    fn mirop(op: MIROp, dest: &str, src1: &str, func: &str) -> MIRInst {
        let mut i = MIRInst::new(op);
        i.dest = dest.to_string();
        i.src1 = src1.to_string();
        i.func = func.to_string();
        i
    }
    fn func_of(insts: Vec<MIRInst>) -> MirFunction {
        MirFunction { name: "test".to_string(), insts }
    }

    /// R1, after V-4: **the lowering** is what makes a reverse operator observable -- the ISA's
    /// QFFT 0x02 / QIFFT 0x03 pair is the lowering's only reverse encoding, and a program the pass
    /// never touched contains no QIFFT.
    ///
    /// **The test's subject changed with V-4 and it is renamed to say so.**  It used to assert the
    /// *pass*'s refusal counts (an in-place `qfft` site reported as `in_place`).  The pass no longer
    /// classifies or emits anything, so the surviving half is the lowering invariant, which is what
    /// the tail of this test always really measured.
    #[test]
    fn test_the_reverse_opcode_pair_is_the_lowerings_decision() {
        let insts = vec![
            mqop("r1", "r0", "qfft"), // r1 is never read again -> dead -> injectable
            mqop("r2", "r9", "qwt"),
            mqop("r3", "r9", "qent"),
            mqop("r4", "r9", "qq"),
        ];

        // V-4: the pass adds no word and classifies no site -- on a program whose only candidate is
        // the IN-PLACE `qfft` shape the old form of this test turned on.
        let mut f = func_of(insts.clone());
        let r = BennettPass::run(&mut f, 0.70).expect("run ok");
        assert!(r.threshold_met);
        assert_eq!(r.injected_count, 0, "V-4: nothing is injected");
        assert_eq!(r.in_place_count, 0,
                   "V-4: no site is classified for a transform that does not exist");
        assert!(!f.insts.iter().any(|i| i.op == MIROp::MQftReverse),
                "no reverse operator may be emitted");

        // `qft` is opcode 0x04, NOT 0x02, and this ISA has no inverse for it.  Pairing it with
        // QIFFT would undo a different operation, so the lowering must refuse it rather than
        // borrow someone else's inverse.
        let mut fq = func_of(vec![mqop("r1", "r0", "qft"), mqop("r2", "r9", "qwt"),
                                  mqop("r3", "r9", "qent"), mqop("r4", "r9", "qq")]);
        let rq = BennettPass::run(&mut fq, 0.70).expect("run ok");
        assert_eq!(rq.injected_count, 0, "V-4: nothing is injected");
        assert_eq!(rq.in_place_count, 0,
                   "V-4: no site is classified for a transform that does not exist");

        // Lowering is where the opcode pairing is decided, so build the reverse operator by
        // hand: the pass will not emit one for an in-place operation, but the lowering must
        // still map it to the ISA's real inverse rather than to the forward instruction.
        let injected_mir = vec![mirop(MIROp::MQftReverse, "r1", "r0", "qfft")];
        let mut b = LIRBuilder::new();
        let lir = b.lower(&injected_mir);
        assert!(b.errors.is_empty(), "injected MIR must lower cleanly: {:?}",
                b.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>());
        assert!(lir.iter().any(|i| i.op == LIROp::QIFFT),
                "the injected QFT inverse must lower to the ISA's QIFFT opcode");

        // the un-injected program must NOT contain the inverse: this is what makes the
        // difference attributable to the pass rather than to the compiler.
        let mut b0 = LIRBuilder::new();
        let lir0 = b0.lower(&insts);
        assert!(lir0.iter().any(|i| i.op == LIROp::QFFT),
                "the forward QFFT (opcode 0x02) is present without the pass");
        assert!(!lir0.iter().any(|i| i.op == LIROp::QIFFT),
                "QIFFT must appear only because the pass injected it");
    }

    /// R1 (negative control): an inverse with no encoding is refused at lowering.
    ///
    /// Before the fix it lowered to the *forward* operation, which is why injection could
    /// not be observed: the "injected" instruction was the original one.
    #[test]
    fn test_unencodable_inverse_is_refused_at_lowering() {
        let insts = vec![mirop(MIROp::MWpoolReverse, "r1", "r0", "wpool")];
        let mut b = LIRBuilder::new();
        let _ = b.lower(&insts);
        assert!(!b.errors.is_empty(),
                "a reverse operator with no ISA encoding must be a lowering error");
        assert!(b.errors.iter().any(|e| e.message.contains("no encoding")),
                "the error must say the inverse has no encoding: {:?}",
                b.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>());
    }

    /// (a) R-fraction=0.75 >= 0.70 应触发注入.
    #[test]
    fn test_bennett_threshold_met() {
        // 4 R 类 (qft/qwt/qent/qq) + 1 I 类 (mli): R-frac = 4/5 = 0.80.
        let insts = vec![
            mqop("r1", "r0", "qfft"), // r1 被 r2... 读 — 这里 r1 不被后续读 → dead
            mqop("r2", "r9", "qwt"), // r2 dead
            mqop("r3", "r9", "qent"), // r3 dead
            mqop("r4", "r9", "qq"),  // r4 dead
            mli("r5"),               // I 类, 无逆算子
        ];
        let mut f = func_of(insts);
        let r = BennettPass::run(&mut f, 0.70).expect("run ok");
        assert!(r.threshold_met, "threshold should be met at R-frac=0.80");
        assert_eq!(r.r_fraction, 0.80);
        // r1/r2/r3/r4 均 dead 且为 R 类 → 注入 3... 注意 r1 dead (无后续读).
        // Was 4 under the old rule (every mathematical inverse counted, and the lowering
        // silently emitted the forward op for all of them).  Coverage is now a measurement:
        // eligible counts dest-last-use sites, injected counts the encodable subset.
        assert!(r.eligible_count >= r.injected_count,
                "eligible is measured independently and cannot be smaller than injected");
        assert_eq!(r.encodable_inverse_count, r.injected_count);
        assert_eq!(r.skipped_count, 0, "V-4: nothing is classified as skipped");
        // Was `coverage == 1.0`, which held only because eligible and injected were
        // incremented in the same branch.  Coverage is now the measured ratio.
        assert_eq!(r.coverage,
                   r.injected_count as f64 / r.eligible_count as f64,
                   "coverage must be the measured injected/eligible ratio");
    }

    /// The default path is unchanged: `run_with_metric_ext` and `run_armed(.., false)` agree.
    #[test]
    fn test_armed_default_matches_shipped_path() {
        let insts = vec![
            mqop("r1", "r0", "qfft"),
            mqop("r2", "r9", "qwt"),
            mli("r3"),
        ];
        let mut a = func_of(insts.clone());
        let mut b = func_of(insts);
        let ra = BennettPass::run_with_metric_ext(&mut a, 0.70, GateMetric::ROnly, false)
            .expect("shipped path ok");
        let rb = BennettPass::run_armed(&mut b, 0.70, GateMetric::ROnly, false, false)
            .expect("armed path with suppression off ok");
        assert_eq!(a.insts.len(), b.insts.len(),
                   "suppression off must emit exactly what the shipped path emits");
        assert_eq!(format!("{:?}", a.insts), format!("{:?}", b.insts));
        assert_eq!(ra.post_injection_mir, rb.post_injection_mir);
        assert!(!rb.landmarks_suppressed);
    }

    /// (b) R-fraction=0.50 < 0.70 应跳过, MIR 不变.
    #[test]
    fn test_bennett_threshold_not_met() {
        // 1 R + 1 I = 0.50.
        let insts = vec![mqop("r1", "r0", "qfft"), mli("r2")];
        let mut f = func_of(insts);
        let original_len = f.insts.len();
        let r = BennettPass::run(&mut f, 0.70).expect("run ok");
        assert!(!r.threshold_met, "threshold should NOT be met at R-frac=0.50");
        assert_eq!(r.injected_count, 0);
        assert_eq!(r.coverage, 0.0);
        assert_eq!(f.insts.len(), original_len, "MIR must be untouched when gate fails");
    }

    /// (c) 验证 dest-last-use 位点识别.
    #[test]
    fn test_dest_last_use() {
        let insts = vec![
            mqop("r1", "r0", "qfft"), // idx 0: dest r1, r1 被 idx1 读取 → not dead
            mqop("r2", "r1", "qwt"), // idx 1: dest r2, 无后续读 → dead
            mli("r3"),               // idx 2: I 类
        ];
        // r1 在 idx 0 之后仍被使用 (idx 1 读 r1).
        assert!(BennettPass::used_after(&insts, "r1", 0));
        // r2 在 idx 1 之后未被使用.
        assert!(!BennettPass::used_after(&insts, "r2", 1));
        // liveness 映射: r0 最后读于 idx0, r1 最后读于 idx1.
        let lu = BennettPass::analyze_lifetimes(&insts);
        assert_eq!(lu.get("r0"), Some(&0));
        assert_eq!(lu.get("r1"), Some(&1));
        assert!(!lu.contains_key("r2"));
    }

    /// (g) 验证 R 类指令 100% 注入覆盖.
    #[test]
    fn test_coverage_is_measured_not_definitional() {
        // 全 R 类, 所有 dest 均 dead → 覆盖率 1.0.
        let insts = vec![
            mqop("r1", "r0", "qfft"),  // dead
            mqop("r2", "r9", "qwt"),  // dead
            mqop("r3", "r9", "qent"), // dead
            mqop("r4", "r9", "qq"),   // dead
        ];
        let mut f = func_of(insts);
        let r = BennettPass::run(&mut f, 0.70).expect("run ok");
        assert!(r.threshold_met);
        assert_eq!(r.r_fraction, 1.0);
        // Was 4 under the old rule (every mathematical inverse counted, and the lowering
        // silently emitted the forward op for all of them).  Coverage is now a measurement:
        // eligible counts dest-last-use sites, injected counts the encodable subset.
        assert!(r.eligible_count >= r.injected_count,
                "eligible is measured independently and cannot be smaller than injected");
        assert_eq!(r.encodable_inverse_count, r.injected_count);
        assert_eq!(r.skipped_count, 0);
        // Was `coverage == 1.0` on R-class MIR; the ratio is now a measurement, and it is
        // below one whenever the program’s inverses have no encoding.
        assert_eq!(r.coverage,
                   r.injected_count as f64 / r.eligible_count as f64,
                   "coverage must be the measured injected/eligible ratio");
    }

    /// 额外: 错误处理 — 空函数.
    #[test]
    fn test_bennett_error_empty() {
        let mut f = MirFunction { name: "empty".to_string(), insts: vec![] };
        let err = BennettPass::run(&mut f, 0.70).unwrap_err();
        assert_eq!(err, BennettError::EmptyFunction);
    }

    /// 额外: 错误处理 — 非法阈值.
    #[test]
    fn test_bennett_error_invalid_threshold() {
        let mut f = func_of(vec![mqop("r1", "r0", "qfft")]);
        let err = BennettPass::run(&mut f, 1.5).unwrap_err();
        assert_eq!(err, BennettError::InvalidThreshold(1.5));
    }

    /// ── 端到端 (2026-10-02 恢复): 真实 QSL 程序的 MIR 上跑 pass ──
    /// 这条链把"pass 存在于编译器里"从叙述变成**本仓库可复跑的断言**。
    /// 同时把两种门控口径都跑一遍, 于是 5/6 与 2/6 的差别有了可执行的定义。
    ///
    /// 顺带记下一个**真实的方法学差异**: 前端产出的 MIR 里含有编译器脚手架
    /// (`MLi` 字面量物化、`pass` 别名、`MRet`), 它们按 §3.5 分类都是 I 类,
    /// 于是同一个算法在"前端 MIR"上的可逆比明显低于在"工作量指令混合"上的比值
    /// (后者不含脚手架 —— `bench_reversible.py` 正是这么构造的)。
    /// 本测试把这个差异**测出来并断言其方向**, 而不是假装两个口径一样。
    #[test]
    fn test_bennett_end_to_end_on_real_programs() {
        let compile_mir = |src: &str| -> Vec<MIRInst> {
            let compiler = QSLCompiler::new(0);   // O0: 不经过优化器, 拿到原始 MIR
            let path = std::env::temp_dir().join("bennett_e2e_probe.qis2");
            let r = compiler.compile(src, path.to_str().unwrap());
            assert!(r.success, "probe must compile: {:?}", r.errors);
            let mut lexer = crate::token::Lexer::new(src);
            let tokens = lexer.tokenize();
            let mut parser = crate::ast::Parser::new(tokens);
            let program = parser.parse_program().expect("parse");
            let mut hb = crate::hir::HIRBuilder::new();
            let hir = hb.build(&program);
            let (mir, errs) = MIRBuilder::lower(&hir);
            assert!(errs.is_empty(), "lowering errors: {:?}", errs);
            mir
        };

        // ---- (1) 真实前端 MIR: 量子族 + 波算子 + 屏障 ----
        let src = "fn main() {\n    let q: wave = qq(0);\n    let a: wave = qft(q);\n    let b: wave = watt(a, 8);\n    let c: wave = wconv(b, 4);\n    barrier;\n    return c;\n}\n";
        let mir = compile_mir(src);
        assert!(!mir.is_empty(), "the probe must lower to some MIR");

        // 论文 §4.2 口径: (R+S)/total。
        let (out_rs, res_rs) = MIROptimizer::optimize_with_bennett_metric(
            &mir, BennettPass::DEFAULT_THRESHOLD, GateMetric::RPlusS);
        let rep_rs = res_rs.expect("pass must not error on a non-empty function");
        assert_eq!(rep_rs.gate_metric, GateMetric::RPlusS);
        let (out_r, res_r) = MIROptimizer::optimize_with_bennett_metric(
            &mir, BennettPass::DEFAULT_THRESHOLD, GateMetric::ROnly);
        let rep_r = res_r.expect("pass must not error");
        assert_eq!(rep_r.gate_metric, GateMetric::ROnly);

        // 口径关系必须自洽, 且两个结果都要与"开门才有注入"一致。
        assert!(rep_r.gate_value <= rep_rs.gate_value + 1e-12,
                "R-only gate value cannot exceed R+S ({:.3} vs {:.3})",
                rep_r.gate_value, rep_rs.gate_value);
        for (rep, out) in [(&rep_r, &out_r), (&rep_rs, &out_rs)] {
            if rep.threshold_met {
                // ── V-4: an open gate adds no word either ──
                assert_eq!(out.len(), mir.len(), "an open gate adds no word either");
                assert!(out.iter().all(|i| !matches!(i.op, MIROp::RevMarker | MIROp::RevEnd
                                                          | MIROp::CheckpointBarrier)),
                        "no landmark word may be emitted: {:?}", out);
            } else {
                assert_eq!(rep.injected_count, 0, "a closed gate injects nothing");
                assert_eq!(out.len(), mir.len(), "a closed gate must not change the program");
            }
        }

        // ---- (2) 同一批运算, 去掉脚手架后的形状 (bench_reversible.py 的构造方式) ----
        // 这一侧必须开门并注入, 否则"pass 真的会注入"就无从验证。
        let clean = vec![
            mqop("r1", "r0", "qq"),
            mqop("r2", "r1", "qft"),
            mirop(MIROp::MWop, "r3", "r2", "watt"),
            mirop(MIROp::MWop, "r4", "r3", "wconv"),
        ];
        let (clean_out, clean_res) = MIROptimizer::optimize_with_bennett_metric(
            &clean, BennettPass::DEFAULT_THRESHOLD, GateMetric::RPlusS);
        let clean_rep = clean_res.expect("pass must not error");
        assert!(clean_rep.threshold_met,
                "scaffolding-free R-only MIR must clear the gate (R+S={:.3})", clean_rep.gate_value);
        // Was `injected_count > 0`.  An open gate now guarantees only that the pass ran the
        // injection phase; whether anything is injected depends on whether the program’s
        // inverses are encodable, and that is reported rather than assumed.
        assert_eq!(clean_rep.encodable_inverse_count, clean_rep.injected_count);
        assert!(clean_rep.injected_count + clean_rep.unencodable_count
                <= clean_rep.eligible_count);
        assert_eq!(clean_out.len(), clean.len(), "V-4: no word is added here either");
        assert!(clean_out.iter().all(|i| !matches!(i.op, MIROp::RevMarker | MIROp::RevEnd
                                                            | MIROp::CheckpointBarrier)),
                "no landmark word may be emitted: {:?}", clean_out);

        // 并且: 前端 MIR 的可逆比**不高于**同算法的无脚手架形状 —— 脚手架按 I 类计。
        assert!(rep_rs.gate_value <= clean_rep.gate_value + 1e-12,
                "front-end MIR carries scaffolding counted as irreversible, so its ratio \
                 cannot exceed the scaffolding-free shape ({:.3} vs {:.3})",
                rep_rs.gate_value, clean_rep.gate_value);

        // ---- (3) 与 Python 镜像对表 (论文 worked example 用的 qsl_gate_v3.qs) ----
        // 这一条**锁住一个必须被论文如实说明的差异**:
        //   * `papers/Bennett_Compiler/bench_results_verified.json` 记的是
        //     r_frac=0.8 -> 过门控 -> 注入 7; 而它自己的 meta 就写明
        //     "6 workloads exist as documented instruction mixes, not as raw workload MIR
        //      files; concrete MIR synthesized from those counts" —— 数值来自**文档化的
        //     R/S/I 混合**, 由 `bench_reversible.py::synthesize_mir` 合成, 不是前端 MIR。
        //   * 在**真实前端 MIR** 上跑同一个 pass, R 只占约一半: 编译器脚手架
        //     (`MLi` 字面量物化 / `pass` 别名 / `MRet`) 按 §3.5 都算 I 类。
        // 于是"该程序过门控并注入 7 个逆算子"这句话只对合成混合成立, 对真 MIR 不成立。
        // 这里把它变成断言: 若将来前端或分类规则变化, 本测试会失败, 迫使重新裁决 ——
        // 而不是让论文继续引用一个已经不再描述真实程序的数字。
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
        // Discovered by LAYOUT, not by name.  The worked example lives in a sibling paper
        // directory whose name is not this test's business: that directory carried an internal
        // paper id until 2026-10-10, when it was renamed -- to `papers/Bennett_Compiler` -- so
        // the id would stop shipping into another submission's artifact.  A test that
        // hard-codes the directory has to be edited on every rename, and a test that hard-codes
        // an ID puts the id back; so the search is `papers/*/qsl_gate_v3.qs`, and it must find
        // EXACTLY ONE.  Zero matches and more than one BOTH fail here with the paths named: a
        // test that dies on a missing input without saying what it looked for is the defect
        // class this repository keeps finding.
        let mut found: Vec<std::path::PathBuf> = Vec::new();
        for entry in std::fs::read_dir(repo.join("papers")).expect("papers/ must be readable") {
            let dir = entry.expect("a papers/ entry must be readable").path();
            let cand = dir.join("qsl_gate_v3.qs");
            if cand.is_file() {
                found.push(cand);
            }
        }
        found.sort();
        assert_eq!(
            found.len(),
            1,
            "the worked example `qsl_gate_v3.qs` must exist in exactly one papers/ subtree; \
             found {}: {}",
            found.len(),
            found.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        );
        let probe = &found[0];
        let src = std::fs::read_to_string(probe)
            .unwrap_or_else(|e| panic!("{} must be readable: {}", probe.display(), e));
        let m = compile_mir(&src);
        let mut measured = Vec::new();
        for metric in [GateMetric::ROnly, GateMetric::RPlusS] {
            let (o, r) = MIROptimizer::optimize_with_bennett_metric(
                &m, BennettPass::DEFAULT_THRESHOLD, metric);
            let rep = r.expect("pass must not error");
            println!(
                "[bennett-vs-mirror] qsl_gate_v3.qs metric={:?} MIR={} R={:.3} S={:.3} I={:.3} \
                 gate={:.3} open={} injected={} coverage={:.3} out={}",
                metric, m.len(), rep.r_fraction, rep.s_fraction, rep.i_fraction,
                rep.gate_value, rep.threshold_met, rep.injected_count, rep.coverage, o.len());
            measured.push(rep);
        }
        // 真 MIR 的 R 占比明显低于合成混合记的 0.80, 因此两种口径都不开门。
        assert!(measured[0].r_fraction < 0.70,
                "REVIEW: the real front-end MIR of qsl_gate_v3.qs now clears the gate \
                 (R={:.3}); the paper's mix-based evaluation (r_frac=0.80) must be re-worded \
                 because it no longer describes a program the gate rejects",
                measured[0].r_fraction);
        for rep in &measured {
            assert!(!rep.threshold_met,
                    "REVIEW: gate opened on the real MIR (metric={:?}, gate={:.3}) — \
                     the paper's disclosure that its numbers come from documented mixes \
                     must be revisited", rep.gate_metric, rep.gate_value);
            assert_eq!(rep.injected_count, 0);
        }
    }

    // ══════════════════════════════════════════════════════════════════════════════════════════
    // V-4 FOLLOW-UP WITNESSES — `qft`/`qq` at `rd != rs1` must not reach the emitted stream
    //
    // Measured before the fix (`papers/Bennett_Native_ISA/scripts/v4_end_to_end.py`, 2026-10-16):
    // 40 of 72 corpus rows clean and 32 faulted, and 20 of those faults named exactly this shape —
    // 16 `QFT` "at rd = rN != rs1 = rN" and 4 `QQ`.  `DESIGN.md` §2.2/§6.2: at `rd != rs1` the
    // forward write destroys the destination's pre-value, the forward pass never read it, and no
    // surviving register holds it, so the arm's refusal is **permanent** — the *site* is what has
    // to go, not the machine's refusal.  `LIRBuilder::bind_in_place_only_site` is where that is
    // decided: a register choice (bind the destination to a source that is dead after the site),
    // **not** an inverse choice (§2.1 — no inverse opcode is named anywhere on that path).
    // ══════════════════════════════════════════════════════════════════════════════════════════

    /// A `qft`/`qq` MIR site with an explicit forward factor and a source line, so the diagnostic
    /// can be checked for naming the site.
    fn qsite(dest: &str, src1: &str, func: &str, imm: i32) -> MIRInst {
        let mut i = mqop(dest, src1, func);
        i.imm = imm;
        i.line = 7;
        i
    }

    /// WITNESS 1a — a `qft`/`qq` site at `rd != rs1` whose source is read by the site and by nothing
    /// else is emitted **in place**, the machine's own arm then serves it, and the *same* site left
    /// at `rd != rs1` faults — so the first two assertions are about the shape and not about a
    /// machine that never consults its arms.
    #[test]
    fn test_a_qft_qq_site_at_rd_ne_rs1_is_emitted_in_place() {
        // The corpus shape, reduced: `a = qft(in); c = qq(a); return c`.
        let insts = vec![
            qsite("%r1", "src", "qft", 2),
            qsite("%r2", "%r1", "qq", 2),
            mirop(MIROp::MRet, "", "%r2", ""),
        ];
        let mut b = LIRBuilder::new();
        let lir = b.lower(&insts);
        assert!(b.errors.is_empty(),
                "both sites have a dead source, so both must be made servable rather than refused: {:?}",
                b.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>());
        assert_eq!(b.in_place_coalesced, 2, "both sites must be bound in place");

        let path = std::env::temp_dir().join("mir_witness_inplace.qis2");
        QISEmitter::emit(&lir, path.to_str().unwrap()).expect("emit");
        // the claim is about the WORDS, so it is read off the decoded stream the machine reads
        let decoded = load_qis_binary(path.to_str().unwrap()).expect("load");
        let mut seen = 0usize;
        for d in &decoded {
            if matches!(d.op, QISOp::QFT | QISOp::QQ) {
                seen += 1;
                assert_eq!(d.rd, d.rs1,
                           "{:?} at rd = r{} != rs1 = r{} is the shape the machine refuses \
                            (DESIGN.md §2.2/§6.2) and it must not reach the emitted stream",
                           d.op, d.rd, d.rs1);
            }
        }
        assert_eq!(seen, 2, "the sites still compute live values: they are bound, not deleted");

        let mut sim = QISSimulator::new(decoded);
        sim.run(1000);
        assert!(sim.fault.is_none(), "the machine must serve what the compiler now emits: {:?}",
                sim.fault);

        // ── TEETH: the identical site, left at `rd != rs1` (what the lowering emitted before this
        // fix), faults in this very harness.  Without this the assertion above would also hold on a
        // simulator whose arms were never armed -- which is what V-4's own end-to-end measurement
        // found the corpus full of.
        let unservable = vec![
            crate::lir::LIRInst { op: LIROp::QFT, dest: 1, src1: 0, src2: 0, imm: 2, line: 7 },
            crate::lir::LIRInst { op: LIROp::HLT, dest: 0, src1: 0, src2: 0, imm: 0, line: 7 },
        ];
        let path2 = std::env::temp_dir().join("mir_witness_unservable.qis2");
        QISEmitter::emit(&unservable, path2.to_str().unwrap()).expect("emit");
        let mut s2 = QISSimulator::new(load_qis_binary(path2.to_str().unwrap()).expect("load"));
        s2.run(100);
        let f = s2.fault.clone().unwrap_or_default();
        assert!(f.contains("QFT") && f.contains("pre-value"),
                "the arm must refuse `rd != rs1`, or this witness has no teeth: got {:?}", s2.fault);
    }

    /// WITNESS 1b — when the source is still live after the site the shape cannot be made in place,
    /// and the lowering **refuses the program**, naming the site.  A machine that "served" it would
    /// write a plausible-looking wrong value, which is the failure mode this rebuild exists to
    /// remove; so refusing is the conservative branch, and the program is not emitted at all.
    #[test]
    fn test_a_qft_qq_site_at_rd_ne_rs1_with_a_live_source_is_refused() {
        let insts = vec![
            qsite("%r2", "%r1", "qq", 2),              // %r1 is read AGAIN below
            mirop(MIROp::MMop, "%r3", "%r1", "pass"),
            mirop(MIROp::MRet, "", "%r2", ""),
        ];
        let mut b = LIRBuilder::new();
        let lir = b.lower(&insts);
        assert!(!b.errors.is_empty(),
                "a site whose source cannot be overwritten must be a hard error, not a silent word");
        let msg = b.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>().join(" | ");
        for needle in ["qq", "0x00", "%r2", "%r1", "line 7", "rd == rs1"] {
            assert!(msg.contains(needle),
                    "the diagnostic must name the site and the reason (missing {:?}): {}", needle, msg);
        }
        assert!(!lir.iter().any(|l| l.op == LIROp::QQ),
                "a refused site must not be emitted in the shape the machine rejects");
        assert!(!b.errors.is_empty() && b.in_place_coalesced == 0,
                "nothing was bound: the source is live, so binding it would destroy a live value");
    }

    /// WITNESS 2 — the **servable** shape is untouched.  A `qft`/`qq` already at `rd == rs1` is
    /// emitted exactly as it was before the fix, even when its source is read again *after* the site
    /// — which is precisely the case that makes the in-place-only rule bite if it is applied one
    /// instruction too broadly (with the `dest == src1` guard removed, this program is refused).
    #[test]
    fn test_an_in_place_qft_qq_site_is_left_exactly_as_it_was() {
        let insts = vec![
            qsite("%r1", "%r1", "qft", 2),                    // already in place
            mirop(MIROp::MMop, "%r2", "%r1", "pass"),         // and %r1 is read again after it
            mirop(MIROp::MRet, "", "%r2", ""),
        ];
        let mut b = LIRBuilder::new();
        let lir = b.lower(&insts);
        assert!(b.errors.is_empty(),
                "an in-place site is already the shape the arm serves: {:?}",
                b.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>());
        assert_eq!(b.in_place_coalesced, 0, "it must not be bound, moved, or counted");
        let got: Vec<(LIROp, u8, u8)> = lir.iter().map(|l| (l.op, l.dest, l.src1)).collect();
        assert_eq!(got, vec![(LIROp::QFT, 0, 0), (LIROp::PASS, 1, 0), (LIROp::PASS, 0, 1)],
                   "the in-place site's stream must be exactly what it was before the fix");

        let path = std::env::temp_dir().join("mir_witness_inplace_untouched.qis2");
        QISEmitter::emit(&lir, path.to_str().unwrap()).expect("emit");
        let mut sim = QISSimulator::new(load_qis_binary(path.to_str().unwrap()).expect("load"));
        sim.run(1000);
        assert!(sim.fault.is_none(), "the ordinary case must keep running: {:?}", sim.fault);
    }
}
