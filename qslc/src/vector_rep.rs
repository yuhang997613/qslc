//! 向量表征识别 (vector-representation identification).
//!
//! QSL 里的向量值有两种可能的**表征方式**, 工具链必须能对任意一份产物说清它用的是哪一种,
//! 而不是让这件事留在暗处:
//!
//! * [`VectorRepresentation::StaticLanes`] —— 编译器在**编译期**把向量逐车道展开成一串
//!   标量寄存器操作 (`lir.rs` 把 `MWvadd` 降成 `ADD`, `MWvmul` 降成 `MUL`, 等等)。
//!   产物里不存在"向量寄存器"这个概念, 每个车道就是一条普通指令。
//! * [`VectorRepresentation::DynamicRegisterFile`] —— 运行时存在一个 4 车道浮点向量寄存器堆
//!   (`sim::RegFile::vreg`), 由一族专门的向量运算读写。`sim.rs` 为它实现了
//!   [`DYNAMIC_VECTOR_OPS`] 里的 14 个执行函数。
//!
//! **被识别出来的现状**: ISA 没有给这 14 个运算分配任何操作码 —— `qis_rtl/qis_pkg.vh`
//! 定义了 73 个 `OP_*`, 其中没有 WV 族 (0x80 起是 GWIDE 宽发射, 0xC0 是 WOPX, 0xD0 是 EWOP,
//! 0xE0 是 MOPX, 0xF0 起是 SYS)。因此 `DynamicRegisterFile` 这条路径在本 ISA 上**不可达**,
//! `vreg` 恒为初值。这不是"向量支持完成了", 而是"动态向量表征没有被接入指令集" ——
//! 本模块的作用就是把这句话变成可查询、可断言、可被论文引用的一个事实。
//!
//! 一旦将来给 WV 族分配了操作码, [`identify`] 会自动把 `representation` 翻成
//! `DynamicRegisterFile` 并报告 `dynamic_ops_reachable == true` —— 无需改动识别逻辑。

use crate::sim::DecodedInst;

/// `sim.rs` 里已实现、但当前 ISA **没有操作码**的 14 个动态向量运算 (执行函数名)。
pub const DYNAMIC_VECTOR_OPS: [&str; 14] = [
    "wvadd", "wvmul", "wvdot", "wvcross", "wvnorm", "wvsmad", "wvclamp",
    "wvsat", "wvlerp", "wvload", "wvstore", "wvswiz", "wvatran", "wvout",
];

/// 逐车道展开会产生的标量操作 —— 用来给"静态展开"一个可观测的规模。
const LANE_EXPANDED_OPS: [&str; 6] = ["add", "mul", "max", "wnorm", "msp", "pass"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorRepresentation {
    /// 编译期逐车道展开; 产物里只有标量指令。
    StaticLanes,
    /// 运行时的 4 车道向量寄存器堆。
    DynamicRegisterFile,
}

impl VectorRepresentation {
    pub fn as_str(&self) -> &'static str {
        match self {
            VectorRepresentation::StaticLanes => "static-lanes",
            VectorRepresentation::DynamicRegisterFile => "dynamic-register-file",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorReport {
    /// 这份产物使用的向量表征方式。
    pub representation: VectorRepresentation,
    /// 解码流里出现的动态向量运算条数。
    pub dynamic_ops_seen: usize,
    /// ISA 当前**能否**编码动态向量运算。false 时 `dynamic_ops_seen` 必然为 0,
    /// 且 `DynamicRegisterFile` 不可达 —— 这是被识别出来的缺口, 不是假设。
    pub dynamic_ops_reachable: bool,
    /// 逐车道展开产生的标量操作条数 (静态表征的规模)。
    pub lane_expanded_scalar_ops: usize,
    /// 运行后动态向量寄存器堆是否真的被写过 (见 [`identify_after_run`])。
    pub vreg_touched: Option<bool>,
}

impl VectorReport {
    /// 单行摘要, 供 `qslc sim --dump` 与对拍脚本打印。
    pub fn summary(&self) -> String {
        format!(
            "vec-rep={} dynamic_ops={} reachable={} lane_scalars={}{}",
            self.representation.as_str(),
            self.dynamic_ops_seen,
            self.dynamic_ops_reachable,
            self.lane_expanded_scalar_ops,
            match self.vreg_touched {
                Some(t) => format!(" vreg_touched={}", t),
                None => String::new(),
            }
        )
    }
}

/// ISA 是否给动态向量族分配了操作码。判定依据是**解码器认识的名字**:
/// 只要有一条指令被解码成 `DYNAMIC_VECTOR_OPS` 里的运算, 就说明可达。
fn is_dynamic_vector_op(name: &str) -> bool {
    DYNAMIC_VECTOR_OPS.contains(&name)
}

/// 从解码流识别向量表征方式。
pub fn identify(insts: &[DecodedInst]) -> VectorReport {
    let mut dynamic_ops_seen = 0usize;
    let mut lane_scalars = 0usize;
    for inst in insts {
        // `QISOp` 的助记符由 `disasm` 产出 (如 "add r2, r1, r0 #0"); 取首 token。
        let text = inst.op.disasm(inst.rd, inst.rs1, inst.rs2, inst.imm);
        let name = text.split_whitespace().next().unwrap_or("");
        if is_dynamic_vector_op(name) {
            dynamic_ops_seen += 1;
        } else if LANE_EXPANDED_OPS.contains(&name) {
            lane_scalars += 1;
        }
    }
    VectorReport {
        representation: if dynamic_ops_seen > 0 {
            VectorRepresentation::DynamicRegisterFile
        } else {
            VectorRepresentation::StaticLanes
        },
        dynamic_ops_seen,
        // 被识别出来的事实: 没有任何操作码能解码成动态向量运算。
        dynamic_ops_reachable: dynamic_ops_seen > 0,
        lane_expanded_scalar_ops: lane_scalars,
        vreg_touched: None,
    }
}

/// 识别解码流, 并用**运行结果**补上运行时 corroboration。
///
/// 注意措辞: `vreg_touched` 是佐证而不是判据。一个把所有车道都写成 `0.0` 的动态向量运算
/// 与"从未写过"在终态上不可分; 判定始终以 `dynamic_ops_seen` 为准。
pub fn identify_after_run(insts: &[DecodedInst], vreg_is_initial: bool) -> VectorReport {
    let mut r = identify(insts);
    r.vreg_touched = Some(!vreg_is_initial);
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{load_qis_binary, DecodedInst, QISOp};
    use crate::QSLCompiler;

    fn inst(op: QISOp, rd: u8, rs1: u8) -> DecodedInst {
        DecodedInst { op, rd, rs1, rs2: 0, imm: 0, addr: 0 }
    }

    #[test]
    fn dynamic_family_is_registered_and_has_no_opcode() {
        assert_eq!(DYNAMIC_VECTOR_OPS.len(), 14);
        // 没有任何 QISOp 变体的名字落在动态向量族里 => 该族没有被接入指令集。
        let all = [
            QISOp::ADD, QISOp::MUL, QISOp::MAX, QISOp::WNORM, QISOp::MSP, QISOp::PASS,
            QISOp::WCONV, QISOp::WPOOL, QISOp::WATT, QISOp::EWADD, QISOp::EWMUL,
        ];
        for op in all {
            let text = op.disasm(0, 0, 0, 0);
            let name = text.split_whitespace().next().unwrap_or("");
            assert!(!is_dynamic_vector_op(name),
                    "{} must not be a dynamic-vector op", name);
        }
    }

    #[test]
    fn a_lane_expanded_program_is_identified_as_static() {
        let prog = vec![
            inst(QISOp::MSP, 1, 0),
            inst(QISOp::ADD, 2, 1),      // lane 0..3 of a vector add, expanded
            inst(QISOp::ADD, 3, 1),
            inst(QISOp::ADD, 4, 1),
            inst(QISOp::ADD, 5, 1),
            inst(QISOp::MUL, 6, 2),
        ];
        let r = identify(&prog);
        assert_eq!(r.representation, VectorRepresentation::StaticLanes);
        assert_eq!(r.dynamic_ops_seen, 0);
        assert!(!r.dynamic_ops_reachable);
        // 1 条 MSP + 4 条 ADD (一个 4 车道向量加被展开) + 1 条 MUL = 6
        assert_eq!(r.lane_expanded_scalar_ops, 6);
        assert!(r.summary().contains("vec-rep=static-lanes"));
    }

    #[test]
    fn the_compiler_never_requires_the_dynamic_register_file() {
        // 真实产物: 一个含向量运算的 QSL 程序编译出来的流里, 动态向量运算必须是 0 条。
        let src = "fn main() { let a: wave = qq(1); let b: wave = watt(a, 3); return b; }";
        let tmp = std::env::temp_dir().join("vec_rep_probe.qis2");
        let compiler = crate::QSLCompiler::new(0);
        let res = compiler.compile(src, tmp.to_str().unwrap());
        assert!(res.success, "probe must compile: {:?}", res.errors);
        let insts = load_qis_binary(tmp.to_str().unwrap()).expect("load");
        let r = identify(&insts);
        assert_eq!(r.representation, VectorRepresentation::StaticLanes,
                   "compiler output must not depend on the dynamic vector register file");
        assert_eq!(r.dynamic_ops_seen, 0);
        assert!(!r.dynamic_ops_reachable);
    }
}
