pub mod domain_fsm;
pub mod error;
pub mod token;
pub mod ast;
pub mod hir;
pub mod mir;
pub mod lir;
pub mod sim;
pub mod vector_rep;
// ── the retreat network (A-4) ──
//
// Added by the parent at the retreat workstream's request (`raw/RETREAT_HOOK_NEEDED.md` §1):
// nothing in Rust compiles a `.rs` file that no `mod` declaration names, so without this line
// `retreat.rs` and its 14 tests do not exist as far as the toolchain is concerned.  The module is
// **default-off by construction** -- it is reachable only from a caller that asks for it, and the
// pass does not call it (see the note in `raw/RETREAT_HOOK_NEEDED.md` §2, which the parent
// declined for a measured reason).
pub mod retreat;

use error::{CompileError, CompileResult};
use token::{Lexer, TokenType};
use ast::Parser;
use hir::HIRBuilder;
use mir::{MIRBuilder, MIROptimizer};
use lir::{LIRBuilder, QISEmitter};
use std::time::Instant;

pub struct QSLCompiler {
    opt_level: u8,
    /// GAP CLOSURE: 目标无法编码的运算一律记为"已声明缺口"(NOP + 摘要上报), 此行为无条件(账本 C18 的语言决策); 本字段已无人读取, 生效的开关是 CLI 的 --strict-encoding。
    allow_encoding_gaps: bool,
    /// ── OPT-IN INVERSE SURFACE (`--isa rev-ext`) ──
    /// Off by default.  Off means the shipped ISA: the same opcodes stay unknown, the same
    /// reverse operators are refused, and the emitted stream is byte-identical to what this
    /// compiler produced before the extension existed.
    ///
    /// This governs the **emitter** only.  It does not select the QFFT/QIFFT rotation table:
    /// the simulator's corrected sixteen-entry table is its default and the frozen v3.4
    /// constants are the explicit opt-out (`qslc sim --isa v3.4`, `sim::with_qfft_table_v34`),
    /// because that table is a defect of the delivered definition rather than part of a proposal
    /// that no silicon implements.
    isa_rev_ext: bool,
}

impl QSLCompiler {
    pub fn new(opt_level: u8) -> Self {
        QSLCompiler { opt_level, allow_encoding_gaps: false, isa_rev_ext: false }
    }

    pub fn with_encoding_gap_policy(mut self, allow: bool) -> Self {  // 无效果: 见上方 allow_encoding_gaps
        self.allow_encoding_gaps = allow;
        self
    }

    /// Select the opt-in inverse surface.  Default off; see `lir::LIRBuilder::isa_rev_ext`.
    pub fn with_isa_rev_ext(mut self, on: bool) -> Self {
        self.isa_rev_ext = on;
        self
    }

    pub fn compile(&self, source: &str, filename: &str) -> CompileResult {
        let mut result = CompileResult::new();
        let t0 = Instant::now();

        // 1. Lex
        let mut lexer = Lexer::new(source);
        let tokens = lexer.tokenize();

        // GOLDEN ALIGN (Lexer failure contract): 词法层错误 -> 硬失败, 不进入解析。
        // 先收集词法错误, 但不立即返回: 属性校验在同一遍里跑完, 用户一次性拿到全部诊断。
        result.errors = lexer.take_errors();

        // GOLDEN ALIGN (attribute failure contract): 未知属性名 / 孤立 '@' -> 硬失败。
        // 原缺陷: parse_attributes 只认 builtin 与 stage 白名单, 白名单外的属性名被静默丢弃,
        // 程序照常编译并产出与"没写这个属性"逐字节相同的二进制。
        for t in &tokens {
            if t.typ == TokenType::Attr && !Parser::is_known_attribute(&t.value) {
                result.errors.push(CompileError {
                    message: format!("unknown attribute '@{}'", t.value),
                    line: t.line,
                    col: t.col,
                });
            }
        }
        if !result.errors.is_empty() {
            result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return result;
        }

        // 2. Parse
        let mut parser = Parser::new(tokens);
        let program = match parser.parse_program() {
            Ok(p) => p,
            Err(e) => {
                result.errors.push(e);
                result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return result;
            }
        };

        // 3. HIR
        let mut hir_builder = HIRBuilder::new();
        let hir = hir_builder.build(&program);
        result.hir_count = hir.len();
        if !hir_builder.errors.is_empty() {
            // GOLDEN ALIGN (Phase 1): HIR 语义错误 (未声明标识符/未知调用) -> 硬失败
            result.errors = hir_builder.errors;
            result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return result;
        }

        // 4. MIR + Optimize
        let (mut mir, mir_errors) = MIRBuilder::lower(&hir);
        if !mir_errors.is_empty() {
            // GOLDEN ALIGN (lowering failure contract): 降级阶段的静默丢弃 -> 硬失败
            result.errors = mir_errors;
            result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return result;
        }
        if self.opt_level >= 1 {
            mir = MIROptimizer::optimize(&mir);
        }
        result.mir_count = mir.len();

        // 5. LIR + Register Alloc
        let mut lir_builder = LIRBuilder::new();
        lir_builder.allow_encoding_gaps = self.allow_encoding_gaps;
        lir_builder.isa_rev_ext = self.isa_rev_ext;
        let lir = lir_builder.lower(&mir);
        result.lir_count = lir.len();
        result.encoding_gaps = lir_builder.encoding_gaps.clone();
        if !lir_builder.errors.is_empty() {
            // GOLDEN ALIGN (Phase 1): LIR 语义错误 (未知 op/寄存器溢出) -> 硬失败
            result.errors = lir_builder.errors;
            result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return result;
        }

        // 6. Emit QIS2 binary
        // GOLDEN ALIGN (write failure contract): 写盘失败 = 编译失败, 必须带诊断返回。
        // 原缺陷: write_err 被算出来后从未使用 (死代码), 写盘失败仍然 result.success = true。
        let binary = match QISEmitter::emit(&lir, filename) {
            Ok(b) => b,
            Err(e) => {
                result.errors.push(CompileError {
                    message: format!("cannot write output binary '{}': {}", filename, e),
                    line: 0,
                    col: 0,
                });
                result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
                return result;
            }
        };
        result.binary = binary;
        result.binary_size = result.binary.len();

        result.success = true;
        result.compile_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        result
    }

    pub fn compile_file(&self, filepath: &str, output: &str) -> CompileResult {
        let source = match std::fs::read_to_string(filepath) {
            Ok(s) => s,
            Err(e) => {
                let mut result = CompileResult::new();
                result.errors.push(CompileError {
                    message: format!("Cannot read file: {}", e),
                    line: 0,
                    col: 0,
                });
                return result;
            }
        };
        self.compile(&source, output)
    }
}

// -- Test Programs --

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_PROGRAMS: &[(&str, &str)] = &[
        ("hello_wave",
         "let x: wave = wconv(4);\nlet y: wave = watt(8);\nlet z: wave = wpool(2);\nbarrier;\nreturn z;\n"),
        ("quantum_pipeline",
         "let psi: wave = qq(0);\nlet fft: wave = qft(psi);\nlet result: wave = qwt(fft);\nbarrier;\nreturn result;\n"),
        ("moe_routing",
         "let experts: wave = msp(4, 8);\nlet routes: wave = mrt(experts);\nlet output: wave = mac(routes, 64);\nbarrier;\nreturn output;\n"),
        ("if_else_branch",
         "let threshold: scalar = 128;\nif (threshold) {\n    let high: wave = wconv(5);\n    return high;\n} else {\n    let low: wave = wpool(2);\n    return low;\n}\n"),
        ("loop_unroll",
         "let i: scalar = 0;\nloop {\n    let x: wave = wconv(3);\n    let y: wave = wpool(1);\n    let i = i + 1;\n}\nbarrier;\n"),
        ("pipe_chain",
         "let data: wave = wconv(4);\ndata |> watt(8) |> wpool(2) |> wnorm();\nbarrier;\n"),
        ("full_stack",
         "let psi: wave;\npsi = qq(0);\nlet conv: wave = wconv(psi, 4);\nlet attn: wave = watt(conv, 8);\nlet pooled: wave = wpool(attn, 2);\nlet exper: wave = msp(pooled, 4);\nlet route: wave = mrt(exper);\nbarrier;\nlet tunnel: wave = ttc(route);\nreturn tunnel;\n"),
        ("sec_hybrid_core",
         "let a: scalar = 12345;\nlet k: scalar = 1000003;\nlet h: scalar = sec_hmac(a, k);\nlet g: scalar = sec_intent(a, 3);\nlet f: scalar = sec_filter(a, 1000000);\nlet q: scalar = pqc_kem(a, 7);\nlet s: scalar = pqc_sign(a, 5);\nlet d: scalar = qkd_detect(50);\nlet x: scalar = hyb_hadd(a, 100);\nlet y: scalar = hyb_hmul(a, 100);\nlet z: scalar = hyb_hmac(a, 100);\nlet p: scalar = hyb_hpack(a);\nlet u: scalar = hyb_hunpack(a);\nlet l: scalar = hyb_h2log(a);\nbarrier;\nreturn l;\n"),
        // SEC/HYBRID 用例扩展 (2026-09-06): 依赖链 / 对数链 / 混合交错 (真实语料多样性)
        ("sec_ops_chain",
         "let w: scalar = 777;
let k: scalar = 55555;
let h: scalar = sec_hmac(w, k);
let i: scalar = sec_intent(h, k);
let f: scalar = sec_filter(h, k);
let q: scalar = pqc_kem(i, f);
let s: scalar = pqc_sign(q, h);
let d: scalar = qkd_detect(s);
barrier;
return d;"),
        ("hyb_log_chain",
         "let a: scalar = 4096;
let b: scalar = 200;
let la: scalar = hyb_h2log(a);
let lb: scalar = hyb_h2log(b);
let prod: scalar = hyb_hmul(la, lb);
let acc1: scalar = hyb_hmac(prod, a);
let pk: scalar = hyb_hpack(a);
let up: scalar = hyb_hunpack(pk);
barrier;
return acc1;"),
        ("sec_hyb_mix",
         "let a: scalar = 3333;
let b: scalar = 44;
let c: scalar = 999;
let h: scalar = sec_hmac(a, b);
let x: scalar = hyb_hadd(h, c);
let y: scalar = hyb_hmul(x, b);
let g: scalar = sec_intent(y, a);
let z: scalar = hyb_hmac(g, x);
let p: scalar = hyb_hpack(z);
let u: scalar = hyb_hunpack(p);
let m: scalar = mul(u, c);
let s: scalar = sec_filter(m, b);
let l: scalar = hyb_h2log(s);
barrier;
return l;"),
    ];

    #[test]
    fn test_all_programs() {
        let compiler = QSLCompiler::new(2);
        let mut pass = 0;
        let mut fail = 0;

        for (name, prog) in TEST_PROGRAMS {
            let result = compiler.compile(prog, &format!("test_{}.qis2", name));
            if result.success {
                println!("  PASS: {} -> {} bytes, {} LIR insts", name, result.binary_size, result.lir_count);
                pass += 1;
            } else {
                println!("  FAIL: {} -> {:?}", name, result.errors);
                fail += 1;
            }
        }

        println!("Results: PASS={} FAIL={}", pass, fail);
        assert_eq!(fail, 0, "{} tests failed", fail);
    }

    /// 45/45 闭环 (2026-09): SEC/HYBRID 发射面 — 编译 → 解码含全部 12 新 op + 仿真 smoke.
    #[test]
    fn test_sec_hybrid_emission_and_sim() {
        let compiler = QSLCompiler::new(2);
        let src = TEST_PROGRAMS.iter().find(|(n, _)| *n == "sec_hybrid_core").map(|(_, s)| *s).unwrap();
        let out = std::env::temp_dir().join("qslc_sec_hyb_core.qis2");
        let out_s = out.to_str().unwrap().to_string();
        let result = compiler.compile(src, &out_s);
        assert!(result.success, "SEC/HYB compile failed: {:?}", result.errors);
        println!("  PASS: sec_hybrid_core -> {} bytes, {} LIR insts", result.binary_size, result.lir_count);
        let insts = sim::load_qis_binary(&out_s).expect("load qis2");
        let joined: Vec<String> = insts.iter().map(|i| format!("{:?}", i.op)).collect();
        let joined = joined.join(",");
        for need in ["SEC_HMAC", "SEC_INTENT", "SEC_FILTER", "PQC_KEM", "PQC_SIGN", "QKD_DETECT",
                      "HYB_HADD", "HYB_HMUL", "HYB_HMAC", "HYB_H2LOG", "HYB_HPACK", "HYB_HUNPACK"] {
            assert!(joined.contains(need), "missing {} in ops: {}", need, joined);
        }
        assert!(sim::run_simulation(&out_s, 10000, false, None).is_ok(), "sim run failed");
        let _ = std::fs::remove_file(&out_s);
    }

    /// 45/45 闭环 (2026-09): 12 条新指令数值黄金断言 (与 scripts/qis45_closure_check.py 共享常量).
    #[test]
    fn test_sec_hybrid_golden_values() {
        use sim::{DecodedInst, QISOp, QISSimulator};
        let run_one = |op: QISOp, rd: u8, rs1: u8, rs2: u8, gpr_seed: &[(u8, u32)], expected: u32| {
            let insts = vec![
                DecodedInst { op, rd, rs1, rs2, imm: 0, addr: 0 },
                DecodedInst { op: QISOp::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0, addr: 1 },
            ];
            let mut sim = QISSimulator::new(insts);
            for &(r, v) in gpr_seed {
                sim.regs.gpr[r as usize] = v;
            }
            sim.run(64);
            assert_eq!(sim.regs.gpr[rd as usize], expected, "op {:?}", op);
        };
        let a = 12345u32;            // gpr1
        let b_hmac = 1000003u32;     // gpr2
        let b_kem = 7u32;            // gpr3
        let b_sign = 5u32;           // gpr4
        let a_qkd = 50u32;           // gpr5
        let b_hyb = 100u32;          // gpr6
        let b_filter = 1000000u32;   // gpr7
        run_one(QISOp::SEC_HMAC, 8, 1, 2, &[(1, a), (2, b_hmac)], 3619523947);
        run_one(QISOp::SEC_INTENT, 8, 1, 2, &[(1, a), (2, b_hmac)], 1);
        run_one(QISOp::SEC_FILTER, 8, 1, 7, &[(1, a), (7, b_filter)], 0);
        run_one(QISOp::PQC_KEM, 8, 1, 3, &[(1, a), (3, b_kem)], 7);
        run_one(QISOp::PQC_SIGN, 8, 1, 4, &[(1, a), (4, b_sign)], 0);
        run_one(QISOp::QKD_DETECT, 8, 5, 0, &[(5, a_qkd)], 10);
        run_one(QISOp::HYB_HADD, 8, 1, 6, &[(1, a), (6, b_hyb)], 12461);
        run_one(QISOp::HYB_HMUL, 8, 1, 6, &[(1, a), (6, b_hyb)], 145412);
        run_one(QISOp::HYB_HMAC, 8, 1, 6, &[(1, a), (6, b_hyb)], 12461);
        run_one(QISOp::HYB_HPACK, 8, 1, 0, &[(1, a)], 43);
        run_one(QISOp::HYB_HUNPACK, 8, 1, 0, &[(1, a)], 11);
        run_one(QISOp::HYB_H2LOG, 8, 1, 0, &[(1, a)], 56334);
        run_one(QISOp::HYB_H2LOG, 9, 1, 0, &[(1, 1)], 2048);
        run_one(QISOp::HYB_H2LOG, 9, 1, 0, &[(1, 0)], 0);
        println!("  PASS: sec_hybrid_golden_values (14 cases)");
    }

    /// GOLDEN ALIGN (Phase 1): 断言编译失败且错误文本含 needle 之一 (B 类回归锁).
    fn compile_expect_fail(compiler: &QSLCompiler, source: &str, needles: &[&str]) {
        let result = compiler.compile(source, "expect_fail.qis2");
        assert!(!result.success, "expected compile failure, got success (bytes={})", result.binary_size);
        let joined: String = result.errors.iter().map(|e| e.message.clone()).collect::<Vec<_>>().join(" | ");
        assert!(
            needles.iter().any(|n| joined.contains(n)),
            "expected error containing one of {:?}, got: {}",
            needles,
            joined
        );
        println!("  PASS(expect-fail): {}", needles[0]);
    }

    #[test]
    fn test_vector_types_decl() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
let v2: float2 = float2(1.0, 2.0);
let v3: float3 = float3(1.0, 2.0, 3.0);
let v4: float4 = float4(1.0, 0.0, 0.0, 1.0);
let m4: float4x4 = float4x4();
barrier;
"#;
        let result = compiler.compile(source, "test_vec_types.qis2");
        assert!(result.success, "Vector types decl failed: {:?}", result.errors);
        println!("  PASS: vector_types_decl -> {} bytes", result.binary_size);
    }

    #[test]
    fn test_vector_swizzle() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
let color: float4 = float4(1.0, 0.0, 0.0, 1.0);
let rgb = color.rgb;
let pos: float4 = float4(0.0, 0.0, 0.0, 1.0);
let xy = pos.xy;
let uv: float2 = float2(0.5, 0.5);
let st = uv.st;
barrier;
"#;
        let result = compiler.compile(source, "test_swizzle.qis2");
        assert!(result.success, "Vector swizzle failed: {:?}", result.errors);
        println!("  PASS: vector_swizzle -> {} bytes", result.binary_size);
    }

    #[test]
    fn test_vector_builtins() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
let a: float4 = float4(1.0, 0.0, 0.0, 0.0);
let b: float4 = float4(0.0, 1.0, 0.0, 0.0);
let d: scalar = dot(a, b);
let c: float3 = cross(float3(1.0,0.0,0.0), float3(0.0,1.0,0.0));
let n: float4 = normalize(a);
let l: float4 = lerp(a, b, 0.5);
let s: float4 = saturate(a);
let cl: float4 = clamp(b, 0.0, 1.0);
let m: float4 = mul(a, b);
barrier;
"#;
        let result = compiler.compile(source, "test_builtins.qis2");
        assert!(result.success, "Vector builtins failed: {:?}", result.errors);
        println!("  PASS: vector_builtins -> {} bytes", result.binary_size);
    }

    #[test]
    fn test_sample_texture() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
let albedo: Texture2D;
let samp: SamplerState;
let uv: float2 = float2(0.5, 0.5);
let col: float4 = tex2D(albedo, uv);
barrier;
"#;
        // 契约: 纹理采样需要纹理单元与本目标不存在的地址映射 -> 拒绝, 不得降级为 NOP
        compile_expect_fail(&compiler, source, &["texture sampling unit"]);
    }

    #[test]
    fn test_vertex_shader() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
@vertex fn vs_main(@builtin(position) pos: float4, @builtin(uv) uv: float2) -> float4 {
    let out: float4 = pos;
    return out;
}
"#;
        let result = compiler.compile(source, "test_vs.qis2");
        assert!(result.success, "Vertex shader failed: {:?}", result.errors);
        println!("  PASS: vertex_shader -> {} bytes", result.binary_size);
    }

    #[test]
    fn test_fragment_shader() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
@fragment fn fs_main(@builtin(uv) uv: float2) -> float4 {
    let color: float4 = float4(uv.x, uv.y, 0.0, 1.0);
    return color;
}
"#;
        // 契约: @builtin(uv) 的车道来自光栅化输入; 本目标没有光栅化器 -> 缺车道必须报错
        compile_expect_fail(&compiler, source, &["unknown lanes"]);
    }

    #[test]
    fn test_matmul() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
let m: float4x4;
let v: float4 = float4(0.0, 0.0, 0.0, 1.0);
let transformed: float4 = mul(m, v);
barrier;
"#;
        let result = compiler.compile(source, "test_matmul.qis2");
        assert!(result.success, "Matmul failed: {:?}", result.errors);
        println!("  PASS: matmul -> {} bytes", result.binary_size);
    }

    #[test]
    fn test_discard() {
        let compiler = QSLCompiler::new(1);
        let source = r#"
@fragment fn fs_discard() -> float4 {
    let col: float4 = float4(1, 0, 0, 1);
    discard;
    return col;
}
"#;
        // discard 的语义是"终止当前调用", 本目标是单调用模型 -> 正确降级是 HLT (已编码/已模拟/RTL 已实现)
        let path = std::env::temp_dir().join("test_discard_contract.qis2");
        let result = compiler.compile(source, path.to_str().unwrap());
        assert!(result.success, "discard must lower (not refuse): {:?}", result.errors);
        let insts = crate::sim::load_qis_binary(path.to_str().unwrap()).expect("load");
        assert!(
            insts.iter().any(|i| i.op == crate::sim::QISOp::HLT),
            "discard must emit an HLT; got {} instructions",
            insts.len()
        );
        println!("  PASS: discard -> HLT ({} instructions)", insts.len());
    }

    // ---- GOLDEN ALIGN (Phase 1): B 类语义丢失回归锁 ----
    #[test]
    fn test_undeclared_identifier_rejected() {
        // 引用未声明标识符 (nn_rabi_emitted 模式) -> 硬失败 'undeclared identifier'
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let c0: wave;
    c0 = mrt(q0);
    barrier;
    return 0;
}
";
        compile_expect_fail(&compiler, source, &["undeclared identifier 'q0'"]);
    }

    #[test]
    fn test_unknown_call_rejected() {
        // 无任何前端映射的调用 -> 硬失败 'unsupported operation'
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let x: wave = qq(0);
    x = frobnicate(x);
    barrier;
    return x;
}
";
        compile_expect_fail(&compiler, source, &["unsupported operation 'frobnicate'"]);
    }

    #[test]
    fn test_register_overflow_rejected() {
        // 真实寄存器溢出: 17 个变量同时存活 (>16 GPR 上限) -> 硬失败 'register overflow'
        let compiler = QSLCompiler::new(2);
        let mut src = String::from("fn main() {
");
        for k in 0..17 {
            src.push_str(&format!("    let a{}: wave = qq(0);
", k));
        }
        for k in 0..17 {
            src.push_str(&format!("    let d{}: wave = wconv(a{});
", k, k));
        }
        for k in 0..17 {
            src.push_str(&format!("    let e{}: wave = wpool(a{});
", k, k));
        }
        src.push_str("    barrier;
    return e16;
}
");
        compile_expect_fail(&compiler, &src, &["register overflow (max 16 GPRs)"]);
    }

    // ---- GOLDEN ALIGN (Phase 2): 分层失败契约回归锁 ----
    // 每个用例都对应一个"曾经被静默接受"的输入:
    // 修复前编译器返回 success 并产出与干净程序逐字节相同的二进制。

    #[test]
    fn test_lexer_unknown_character_rejected() {
        // D7: 词法层静默吞掉未识别字符 (@ # $ ? 曾全部被丢弃)
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let a: wave = wconv(4); #
    return a;
}
";
        compile_expect_fail(&compiler, source, &["unexpected character '#'"]);
    }

    #[test]
    fn test_lexer_unterminated_string_rejected() {
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let a: wave = \"never closed;
    return a;
}
";
        compile_expect_fail(&compiler, source, &["unterminated string literal"]);
    }

    #[test]
    fn test_lexer_unterminated_block_comment_rejected() {
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    /* never closed
    let a: wave;
    return a;
}
";
        compile_expect_fail(&compiler, source, &["unterminated block comment"]);
    }

    #[test]
    fn test_unknown_attribute_rejected() {
        // 属性白名单外的名字曾被 parse_attributes 静默丢弃
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    @foo
    let a: wave;
    return a;
}
";
        compile_expect_fail(&compiler, source, &["unknown attribute '@foo'"]);
    }

    #[test]
    fn test_bare_attribute_rejected() {
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let a: wave; @
    return a;
}
";
        compile_expect_fail(&compiler, source, &["unknown attribute '@'"]);
    }

    #[test]
    fn test_all_layer_diagnostics_reported_in_one_pass() {
        // 词法错误与属性错误必须一次性全部报出 (修复中途曾因提前 return 只报第一层)
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let a: wave; @
    let b: wave = wconv(4); $
    return a;
}
";
        compile_expect_fail(&compiler, source,
            &["unknown attribute '@'", "unexpected character '$'"]);
    }

    #[test]
    fn test_lexical_contract_positive_control() {
        // 反向控制: 契约不得把合法程序判死, 且**波场指令流**必须与契约引入时一致。
        // 基线沿革 (每一次都由具体缺陷修复驱动, 不是"数字对不上就改数字"):
        //   85  B = post-C20: mrt(attn) 真的读寄存器, 所以 let 别名必须物化 (+4 = PASS)
        //   93  B = C36/C37 落地: MLi/MRet 不再是"脚手架"
        //          +4 = MRet %r7 -> PASS r0, r7   返回值第一次真的落进 r0 (C31/C37)
        //          +4 = MRet(空)  -> PASS r0, r0   函数尾声, 严格 no-op
        // 死常量消除把三个"字面量临时值"的 MLi 全部删掉 (它们从未被任何指令读),
        // 否则每条会以 LONG_LI (2 字) 发射, 白涨 24 字节。已登记为已裁决变更。
        let compiler = QSLCompiler::new(2);
        let source = "fn main() {
    let psi: wave;
    let conv: wave;
    let attn: wave;
    let pool: wave;

    psi = wconv(4);
    conv = watt(psi, 8);
    attn = wpool(conv, 2);
    pool = mrt(attn);

    barrier;
    return pool;
}
";
        let out = "control.qis2";
        let result = compiler.compile(source, out);
        assert!(result.success, "legal program must compile: {:?}", result.errors);
        assert_eq!(result.binary_size, 93, "binary size changed vs the adjudicated baseline");
        // 更强的不变量: 波场那条链的指令序列一字不改 (字节数变化只允许来自返回路径)。
        let insts = crate::sim::load_qis_binary(out).expect("load control.qis2");
        use crate::sim::QISOp as O;
        let ops: Vec<O> = insts.iter().map(|i| i.op).collect();
        assert_eq!(
            &ops[..6],
            &[O::WCONV, O::WATT, O::WPOOL, O::PASS, O::MRT, O::BARRIER],
            "the wave-field stream must not change (C20 contract); got {:?}", ops
        );
        // 返回路径契约: 尾声必须把返回值写进 r0 (C31/C37)
        assert!(
            insts.iter().any(|i| i.op == O::PASS && i.rd == 0),
            "the return value must land in r0; got {:?}", ops
        );
    }

    #[test]
    fn test_wrong_arity_rejected() {
        // 参数个数曾被完全忽略: 0 参 -> 空心指令; 4 参 -> 第 4 个静默丢弃
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    let a: wave;
    a = wconv();
    barrier;
    return a;
}
", &["wrong number of arguments for 'wconv'"]);
    }

    #[test]
    fn test_extra_arity_rejected() {
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    let a: wave = wconv(4, 5, 6, 7);
    return a;
}
", &["wrong number of arguments for 'wconv'"]);
    }

    #[test]
    fn test_branch_mnemonic_not_callable() {
        // beq(a, b) 作调用曾被降级成操作数错位的 MBranch 且编译成功
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    let a: wave = wconv(4);
    let b: wave = wpool(a, 2);
    beq(a, b);
    return b;
}
", &["is a branch mnemonic"]);
    }

    #[test]
    fn test_malformed_builtin_attribute_rejected() {
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    @builtin(bogus_semantic)
    let a: wave;
    return a;
}
", &["malformed @builtin(...) semantic"]);
    }

    #[test]
    fn test_non_ident_call_target_rejected() {
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    let a: wave = wconv(4);
    let b: wave = (a + a)(3);
    return b;
}
", &["call target must be an identifier"]);
    }

    #[test]
    fn test_unimplementable_inputs_refused_precisely() {
        // 目标实现不了的东西仍然拒绝 —— 但要带明确诊断 (纹理资源必须是字面量 id)
        let compiler = QSLCompiler::new(2);
        compile_expect_fail(&compiler,
            "fn main() {
    let r: scalar = qq(0);
    let t: wave = wtex(r, 0);
    return t;
}
", &["literal texture resource id"]);
    }

    #[test]
    fn test_graphics_pipeline_lowers_to_existing_encodings() {
        // GAP CLOSURE: 十个图形阶段全部降级为既有编码 (纹理取数 LD, 呈现 ST, 波场级 EWOP)
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join("graphics_pipeline_contract.qis2");
        let r = compiler.compile(
            "fn main() {
    let t0: wave = wtex(0, 0);
    let g0: wave = wgeo(0, 1);
    let a0: wave = watt(t0, 4);
    let c0: wave = wconv(g0, 8);
    let r0: wave = wrt(t0, c0);
    let col: wave = wrop(a0, r0, 0);
    let d0: wave = wdepth(col, r0, 3);
    let fb: wave = wcb(col, d0, 15);
    wsync();
    wpres(fb, 0);
    return fb;
}
", path.to_str().unwrap());
        assert!(r.success, "graphics pipeline must compile: {:?}", r.errors);
        assert!(r.encoding_gaps.is_empty(), "no gaps expected, got {:?}", r.encoding_gaps);
        let insts = crate::sim::load_qis_binary(path.to_str().unwrap()).expect("load");
        let has = |op: crate::sim::QISOp| insts.iter().any(|i| i.op == op);
        use crate::sim::QISOp as O;
        assert!(has(O::LD) && has(O::ST), "texture fetch and present must be memory ops");
        assert!(has(O::EWMUL) && has(O::EWADD), "wave-field stages must use the EWOP family");
        assert!(has(O::BARRIER), "wsync must lower to the barrier primitive");
        println!("  PASS: graphics pipeline -> {} instructions, all encodings existing", insts.len());
    }

    #[test]
    fn test_unwritable_output_reported() {
        // 原缺陷: 写盘失败被 let _ = 吞掉, 编译器仍报"编译成功"
        let compiler = QSLCompiler::new(2);
        let r = compiler.compile(
            "fn main() {
    let a: wave = wconv(4);
    return a;
}
", "no_such_dir_qslc_contract/out.qis2");
        assert!(!r.success, "write failure must not report success");
        assert!(r.errors.iter().any(|e| e.message.contains("cannot write output binary")),
            "expected a write diagnostic, got {:?}", r.errors);
    }
    #[test]
    fn test_e8_bounded_while_iterates_three_times() {
        // E8 判据 (2026-09-25 规划第 5 步): 有界迭代 while 的回边必须真的执行 3 趟 (i: 3 -> 0)。
        // 回边次数 = 仿真轨迹里 pc **回退** 的次数: 本程序唯一的回退点就是循环回边
        // (退出用的是 BEQ 前向跳转, 不计入)。依赖 C36 (常量真的进寄存器) 与 C37 (分支真的发射)。
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join("qslc_e8_while.qis2");
        let out = path.to_str().unwrap();
        let src = "fn main() {\n    let i: scalar = 3;\n    let acc: scalar = 0;\n    while (i) {\n        let acc = acc + 1;\n        let i = i - 1;\n    }\n    barrier;\n    return acc;\n}\n";
        let r = compiler.compile(src, out);
        assert!(r.success, "while must compile: {:?}", r.errors);
        let insts = crate::sim::load_qis_binary(out).expect("load");
        let mut sim = crate::sim::QISSimulator::new(insts);
        // ── V-4: THE SWITCH IS DISARMED HERE, AND THE REASON IS A MEASURED FINDING ──
        //
        // `QISSimulator::new` is the load path and V-4 half (a) arms the machine's bookkeeping
        // there, so a loaded program now records undo state on every arm-covered word.  On THIS
        // program that is fatal before the program can finish: the `ADD` arm pushes an entry (0 bits
        // wide) for each `acc + 1` / `i - 1`, the stack holds 8, and the ninth push **refuses**.
        //
        // MEASURED, with the arms armed by the load (`scripts/v4_arms_on_corpus.py`, this program
        // carried verbatim as its nineteenth row): `sim --dump` exits **1**, prints no `Status:`
        // line, and reports
        //   "ADD 0x94's arm at the top of the undo-state stack (depth 8 of 8): the entry is 0 bits
        //    wide but the stack is full, so the backward walk would have no record that this
        //    instruction needs undoing".
        // The same sweep faults **9 of 19** real programs this way or through the `QFT`/`QQ`
        // refusals of `DESIGN.md` §6.2.  That is reported in the V-4 hand-off, not absorbed here.
        //
        // This test's subject is **E8, the COMPILER's loop codegen** (the back edge is taken three
        // times and `acc` lands in `gpr[0]`), so it runs in the configuration E8 and every other
        // pinned number in this tree were measured in: the arms disarmed, which the loader used to do
        // for it and now has to be asked for explicitly.  `sim.rs`'s
        // `test_v4_a_real_program_round_trips_through_the_load_path` is the arms-ON end-to-end
        // witness, on a program that can carry the switch.
        sim.regs.arm_bookkeeping = false;
        sim.run(4000);
        let back_edges = sim.trace.windows(2).filter(|w| w[1].pc < w[0].pc).count();
        assert_eq!(back_edges, 3, "the loop back edge must be taken exactly 3 times");
        assert_eq!(sim.regs.gpr[0], 3, "acc must be 3 after three iterations");
    }

    #[test]
    fn test_c41_literal_operands_are_materialised() {
        // C41: 前端把字面量当操作数传下来 (while 的零种子 "0"), MIR 必须把它物化成真寄存器。
        // 判据: 产物里不得出现"读一个从未被写过的寄存器" —— 结构上检查零种子确实被写出来。
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join("qslc_c41_zero_seed.qis2");
        let out = path.to_str().unwrap();
        let src = "fn main() {\n    let i: scalar = 3;\n    let acc: scalar = 0;\n    while (i) {\n        let acc = acc + 1;\n        let i = i - 1;\n    }\n    return acc;\n}\n";
        assert!(compiler.compile(src, out).success);
        let insts = crate::sim::load_qis_binary(out).expect("load");
        use crate::sim::QISOp as O;
        // 零寄存器由 TTC rd,#0 造出 (gpr[rd] = entropy_s * 0 = 0), 且该 rd 必须真被后续指令读到。
        let zero_rd = insts.iter().find(|i| i.op == O::TTC).map(|i| i.rd);
        assert!(zero_rd.is_some(), "the zero seed must be materialised");
        let zr = zero_rd.unwrap();
        assert!(
            insts.iter().any(|i| i.op != O::TTC && (i.rs1 == zr || i.rs2 == zr)),
            "the materialised zero register must actually be read"
        );
    }

    #[test]
    fn test_c35_if_else_executes_taken_branch() {
        // C35 闭环: if/else 必须真的发条件分支并走对 then。
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join("qslc_c35_if_else.qis2");
        let src = "fn main() {\n    let c: scalar = 1;\n    if (c) {\n        return 7;\n    } else {\n        return 9;\n    }\n}\n";
        let r = compiler.compile(src, path.to_str().unwrap());
        assert!(r.success, "if/else must compile: {:?}", r.errors);
        let insts = crate::sim::load_qis_binary(path.to_str().unwrap()).expect("load");
        assert!(insts.iter().any(|i| i.op == crate::sim::QISOp::BEQ
                                  || i.op == crate::sim::QISOp::BNE),
                "conditional branch must be emitted, got {:?}",
                insts.iter().map(|i| i.op).collect::<Vec<_>>());
        let mut sim = crate::sim::QISSimulator::new(insts);
        sim.run(256);
        assert_eq!(sim.regs.gpr[0], 7, "taken then arm must return 7");
    }

    #[test]
    fn test_c35_if_else_false_arm_is_reachable() {
        // 反向对照: 条件为 0 时必须走 else，而不是一律 fall-through。
        let compiler = QSLCompiler::new(2);
        let path = std::env::temp_dir().join("qslc_c35_if_else_false.qis2");
        let src = "fn main() {\n    let c: scalar = 0;\n    if (c) {\n        return 7;\n    } else {\n        return 9;\n    }\n}\n";
        let r = compiler.compile(src, path.to_str().unwrap());
        assert!(r.success, "if/else must compile: {:?}", r.errors);
        let insts = crate::sim::load_qis_binary(path.to_str().unwrap()).expect("load");
        let mut sim = crate::sim::QISSimulator::new(insts);
        sim.run(256);
        assert_eq!(sim.regs.gpr[0], 9, "false condition must return else arm 9");
    }



    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2 END TO END: can a PROGRAM reach WSHIFT / WDOT / XACC?
    //
    //  The unit tests in `sim` prove the executors compute. The build proves the variants are named.
    //  Neither proves a program can reach them -- and "a variant that exists and cannot be reached" is
    //  exactly the failure this work set out to remove. So this compiles source, LOADS THE BYTES BACK,
    //  and asserts the decoded stream contains what the source asked for.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2 END TO END: can a PROGRAM reach WSHIFT / WDOT / XACC?
    //
    //  The unit tests in `sim` prove the executors compute. The build proves the variants are named.
    //  Neither proves a program can reach them -- and "a variant that exists and cannot be reached" is
    //  exactly the failure this work set out to remove. So this compiles source, LOADS THE BYTES BACK,
    //  and asserts the decoded stream contains what the source asked for.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2 END TO END: can a PROGRAM reach WSHIFT / WDOT / XACC?
    //
    //  The unit tests in `sim` prove the executors compute. The build proves the variants are named.
    //  Neither proves a program can reach them -- and "a variant that exists and cannot be reached" is
    //  exactly the failure this work set out to remove. So this compiles source, LOADS THE BYTES BACK,
    //  and asserts the decoded stream contains what the source asked for.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2 END TO END: can a PROGRAM reach WSHIFT / WDOT / XACC?
    //
    //  The unit tests in `sim` prove the executors compute. The build proves the variants are named.
    //  Neither proves a program can reach them -- and "a variant that exists and cannot be reached" is
    //  exactly the failure this work set out to remove. So this compiles source, LOADS THE BYTES BACK,
    //  and asserts the decoded stream contains what the source asked for.


    // ══════════════════════════════════════════════════════════════════════════════════════════════
    //  ROUTE A2 END TO END: can a PROGRAM reach WSHIFT / WDOT / XACC?
    //
    //  The unit tests in `sim` prove the executors compute. The build proves the variants are named.
    //  Neither proves a program can reach them -- and "a variant that exists and cannot be reached" is
    //  exactly the failure this work set out to remove. So this compiles source, LOADS THE BYTES BACK,
    //  and asserts the decoded stream contains what the source asked for.
    // ══════════════════════════════════════════════════════════════════════════════════════════════

    #[test]
    fn route_a2_program_reaches_the_bytes() {
        use crate::sim::{DecodedInst as DI, QISOp as OP, QISSimulator};
        let out = std::env::temp_dir().join("route_a2_e2e.qis2");
        let out_s = out.to_str().unwrap().to_string();
        let compiler = QSLCompiler::new(1);
        // A program that exercises all three. `wshift` is the new opcode (0x11); `wdot` and `xacc`
        // are the two the RTL already implements and the compiler could not previously name. NOTE the source
        // spelling is wsum, not wdot: the compiler already owns wdot for its own two-operand
        // vector dot product, and the ISA ops get unambiguous source names.
        let src = "let a: wave = wconv(4);
let b: wave = wshift(3);
let c: wave = wsum(2);
let d: scalar = xacc(0);
barrier;
return d;";
        let result = compiler.compile(src, &out_s);
        assert!(result.success, "route-A2 program failed to compile: {:?}", result.errors);

        let insts = sim::load_qis_binary(&out_s).expect("the emitted bytes must load back");
        let ops: Vec<OP> = insts.iter().map(|i| i.op).collect();
        let has = |o: OP| ops.iter().any(|x| *x == o);
        assert!(has(OP::WSHIFT), "WSHIFT did not survive into the byte stream; got {:?}", ops);
        assert!(has(OP::WDOT), "WDOT did not survive into the byte stream; got {:?}", ops);
        assert!(has(OP::XACC), "XACC did not survive into the byte stream; got {:?}", ops);

        // ROUND TRIP: the compiler's own disassembly must name what it emitted. A `lir_op_name` arm
        // that disagrees with the lowering table would otherwise pass every test above.
        let named = insts.iter().any(|i| i.op.disasm(i.rd, i.rs1, i.rs2, i.imm).contains("wshift"));
        assert!(named, "disassembly does not name wshift; disasm/name tables disagree");

        // and the decoded WSHIFT must still ROTATE, not merely decode.
        //
        // `step()` IS A PIPELINE STAGE, NOT AN INSTRUCTION. Its body is 104 lines that fetch, decode,
        // execute and write back on SUCCESSIVE calls, so ONE call does not retire one instruction. The
        // first version of this test asserted the rotation after a single `step()` and failed -- that
        // was the TEST being wrong, and the direct-call unit tests could not have revealed it because
        // they bypass the pipeline.
        //
        // So this drives the pipeline to quiescence and asserts on the RESULT. It also asserts that
        // EXACTLY ONE instruction retired: without that, a stage that applied the rotation twice would
        // restore the field and look identical to no rotation at all.
        let mut s = QISSimulator::new(vec![DI { op: OP::WSHIFT, rd: 0, rs1: 0, rs2: 0, imm: 3, addr: 0 }]);
        for l in 0..16usize {
            s.regs.psi_re[l] = (l as u16) + 1;
        }
        let before = s.regs.psi_re;
        let mut expect = [0u16; 16];
        for l in 0..16usize {
            expect[l] = before[(l + 3) % 16];
        }
        s.run(64);
        assert_eq!(s.regs.psi_re, expect,
                   "after the pipeline retires a WSHIFT the field must be rotated by exactly 3");
        assert_eq!(s.inst_retired, 1, "exactly one instruction must have retired");
        let _ = std::fs::remove_file(&out_s);
    }

}
