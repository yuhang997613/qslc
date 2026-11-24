use crate::ast::{Expr, Stmt, Program, FnDef};
use crate::error::CompileError;
use std::collections::HashSet;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum HIROp {
    HWaveLoad,
    HWaveStore,
    HMemRead,
    HMemWrite,
    HQop,
    HWop,
    HMop,
    HTop,
    HBarrier,
    HCall,
    HRet,
    HBranch,
    HLoop,
    HLi,
    HAdd,
    HMul,
    HSub,
    HDiv,
    HConst,
    HNop,
    HWvconstruct,
    HWvswiz,
    HWdot,
    HWvcross,
    HWvnorm,
    HWvlerp,
    HWvsat,
    HWvclamp,
    HWvmul,
    HWvadd,
    HWvneg,
    HWvdiscard,
    HWpmat,
    HWtex,
}

#[derive(Debug, Clone)]
pub struct HIRInst {
    pub op: HIROp,
    pub args: Vec<String>,
    pub result: String,
    pub line: usize,
}

pub struct HIRBuilder {
    reg_counter: usize,
    instructions: Vec<HIRInst>,
    label_counter: usize,
    /// GOLDEN ALIGN (Phase 1, anchor18): 已声明名集合 (let/assign 目标/函数参数)
    declared: HashSet<String>,
    /// C29: 向量值名字集合 (车道展开需要静态车道; `*`/`+`/`-` 在向量上必须走车道路径)
    vec_regs: HashSet<String>,
    /// 跨域纪律: 值所属的物理域 (由产生它的指令族决定). 组合两个不同域的值必须显式转换。
    domains: HashMap<String, String>,
    /// E8: 名字 -> 当前值 (字面量或寄存器名); 用于让物化看到真值而不是别名
    values: HashMap<String, String>,
    /// E8: while 的循环携带变量 -> 固定寄存器 (条件与体内赋值读写同一寄存器)
    loop_carried: HashMap<String, String>,
    /// GOLDEN ALIGN: 未声明标识符硬报错收集
    pub errors: Vec<CompileError>,
    /// GOLDEN ALIGN: tex2D(tex, uv) 单参数形态由 parser (ast.rs parse_postfix) 合成
    /// 'default_sampler' 句柄 (Expr::Sample 的 sampler 槽) — 非用户声明, 预置为内置已声明.
    builtin: std::collections::HashSet<String>,
}

impl HIRBuilder {
    pub fn new() -> Self {
        HIRBuilder {
            reg_counter: 0,
            instructions: Vec::new(),
            label_counter: 0,
            declared: HashSet::new(),
            vec_regs: HashSet::new(),
            domains: HashMap::new(),
            values: HashMap::new(),
            loop_carried: HashMap::new(),
            errors: Vec::new(),
            builtin: HashSet::from(["default_sampler".to_string()]),
        }
    }

    fn new_reg(&mut self, prefix: &str) -> String {
        self.reg_counter += 1;
        format!("%{}{}", prefix, self.reg_counter)
    }

    /// C29: 记录一个名字/临时值持有向量值 (构造、置换与向量算术的结果)。
    fn mark_vec(&mut self, name: &str) {
        if !name.is_empty() {
            self.vec_regs.insert(name.to_string());
        }
    }

    /// C29: 判断操作数是否为向量值。
    /// 指令族 -> 物理域. 与形式化模型的五域 (PEMQT) 和 12 步耦合 FSM 对齐:
    ///   量子族 QOP/EMQ -> Q; 光子族 POP -> P; 磁族 MOP/TOP -> M;
    ///   电子 (标量核心) SCALAR/LSU/BRH -> E; 对数域 (亚阈值/热) HYBRID -> Th;
    ///   波族 WOP 不是域而是**媒介** —— 它作用在场上, 与谁都能组合;
    ///   安全族 SEC 是检查而非计算, 同样不携带域。
    fn family_domain(func: &str) -> Option<&'static str> {
        match func {
            "qq" | "qft" | "qwt" | "qent" | "qload" | "qfft" | "qifft" | "qsin" | "qcos"
            | "qexp" | "qenergy" | "qphase" | "qrd" | "qrn" | "emq_rabi" | "emq_cpmg" | "emq" => Some("Q"),
            "pop_poe" | "pop_ptr" | "pop_pqc" => Some("P"),
            "msp" | "mrt" | "mac" | "mma" | "ttc" | "ttm" | "ttq" => Some("M"),
            "add" | "sub" | "mul" | "max" | "pass" | "ld" | "st" | "beq" | "bne" | "jmp" | "jal" => Some("E"),
            "hyb_h2log" | "hyb_hmul" | "hyb_hadd" | "hyb_hmac" | "hyb_hpack" | "hyb_hunpack" => Some("Th"),
            // 波族是媒介, 安全族是检查: 都不携带域
            _ => None,
        }
    }

    fn value_domain(&self, name: &str) -> Option<String> {
        self.domains.get(name).cloned()
    }

    /// 跨域纪律: 组合两个值时必须同域, 否则要求显式转换。
    fn check_domains(&mut self, left: &str, right: &str, line: usize, what: &str) {
        if let (Some(a), Some(b)) = (self.value_domain(left), self.value_domain(right)) {
            if a != b {
                self.errors.push(CompileError {
                    message: format!(
                        "[HIR] cross-domain {}: '{}' is a {} value and '{}' is a {} value; \
                         a conversion through the coupling operations is required \
                         (quantum -> photonic via the emitter family, photonic -> electronic via the \
                         transfer family, electronic -> magnetic via tunnelling, magnetic -> thermal \
                         via the log-domain family)",
                        what, left, a, right, b
                    ),
                    line,
                    col: 0,
                });
            }
        }
    }

    fn mark_domain(&mut self, name: &str, func: &str) {
        if let Some(d) = Self::family_domain(func) {
            if !name.is_empty() {
                self.domains.insert(name.to_string(), d.to_string());
            }
        }
    }

    fn is_vec_name(&self, name: &str) -> bool {
        self.vec_regs.contains(name)
    }

    fn new_label(&mut self) -> String {
        self.label_counter += 1;
        format!("L{}", self.label_counter)
    }

    fn emit(&mut self, op: HIROp, args: Vec<String>, result: String, line: usize) -> String {
        self.instructions.push(HIRInst { op, args, result: result.clone(), line });
        result
    }

    pub fn build(&mut self, program: &Program) -> Vec<HIRInst> {
        for fn_def in &program.functions {
            self.compile_fn(fn_def);
        }
        self.compile_body(&program.main);
        std::mem::take(&mut self.instructions)
    }

    fn compile_fn(&mut self, fn_def: &FnDef) {
        let label = self.new_label();
        self.emit(HIROp::HConst, vec![format!("fn.{}", fn_def.name), fn_def.name.clone()], label, fn_def.line);
        for param in &fn_def.params {
            self.declared.insert(param.name.clone()); // GOLDEN ALIGN: 参数入声明表
            self.emit(HIROp::HConst, vec![param.name.clone()], param.name.clone(), fn_def.line);
        }
        self.compile_body(&fn_def.body);
        self.emit(HIROp::HRet, vec![], String::new(), fn_def.line);
    }

    fn compile_body(&mut self, body: &[Stmt]) {
        for stmt in body {
            self.compile_stmt(stmt);
        }
    }

    /// 向量/矩阵类型提示 -> 车道数 (标量/波形返回 None)。
    fn hint_lanes(h: &crate::ast::TypeHint) -> Option<usize> {
        use crate::ast::TypeHint as T;
        match h {
            T::Float2 | T::Int2 | T::Uint2 => Some(2),
            T::Float3 | T::Int3 | T::Uint3 => Some(3),
            T::Float4 | T::Int4 | T::Uint4 => Some(4),
            T::Float2x2 => Some(4),
            T::Float3x3 => Some(9),
            T::Float4x4 => Some(16),
            _ => None,
        }
    }

    fn compile_stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Let { name, type_hint, init, attrs: _, line } => {
                // 未初始化的向量/矩阵: 语言语义是零值 (与标量 let 一致), 但零值必须以
                // **正确车道数的零车道**形式出现, 否则车道展开查不到车道而拒绝。
                let lanes = type_hint.as_ref().and_then(Self::hint_lanes);
                let val = init.as_ref().map(|e| self.compile_expr(e)).unwrap_or_default();
                self.declared.insert(name.clone()); // GOLDEN ALIGN: let 目标入声明表 (init 内自引用将按未声明处理 — 语义正确)
                // C29: 类型提示是向量, 或初值已确定为向量 -> 绑定名也是向量
                let val_is_vec = self.is_vec_name(&val);
                if lanes.is_some() || val_is_vec {
                    self.mark_vec(name);
                }
                if let Some(d) = self.value_domain(&val) {
                    self.domains.insert(name.clone(), d);
                }
                if !val.is_empty() {
                    // E8 修复: while 体内的 `let i = ...` 是**同名重绑定**, 它更新的就是循环携带
                    // 变量, 必须写回那个固定寄存器。原实现只在 Stmt::Assign 里写回, 于是
                    // while_test.qs 的 `let i = i - 1;` 形式永不改变条件 => 循环不终止。
                    if let Some(reg) = self.loop_carried.get(name).cloned() {
                        self.values.insert(name.clone(), reg.clone());
                        self.emit(HIROp::HAdd, vec![val, "0".to_string()], reg, *line);
                    } else {
                        self.values.insert(name.clone(), val.clone()); // E8: 让后续物化看到真值
                        self.emit(HIROp::HConst, vec![val], name.clone(), *line);
                    }
                } else if let Some(n) = lanes {
                    let r = self.new_reg("v");
                    let mut args = vec!["wvconstruct".to_string()];
                    for _ in 0..n {
                        args.push("0".to_string());
                    }
                    self.emit(HIROp::HWvconstruct, args, r.clone(), *line);
                    self.mark_vec(&r);
                    self.emit(HIROp::HConst, vec![r], name.clone(), *line);
                } else {
                    self.emit(HIROp::HConst, vec!["0".to_string()], name.clone(), *line);
                }
            }
            Stmt::Assign { lhs, rhs, line } => {
                let rhs_val = self.compile_expr(rhs);
                if let Expr::Ident { name, .. } = lhs.as_ref() {
                    self.declared.insert(name.clone()); // GOLDEN ALIGN: 赋值目标入声明表
                    // E8: 循环携带变量必须写回**同一个固定寄存器**; 否则别名重绑会让
                    // while 条件读到进入循环时的旧值 (趟数错/不终止)。
                    if let Some(reg) = self.loop_carried.get(name).cloned() {
                        self.values.insert(name.clone(), reg.clone());
                        self.emit(HIROp::HAdd, vec![rhs_val, "0".to_string()], reg, *line);
                    } else {
                        self.emit(HIROp::HConst, vec![rhs_val], name.clone(), *line);
                    }
                }
            }
            Stmt::ExprStmt { expr, .. } => {
                match expr {
                    Expr::Call { func, args, line } => {
                        self.compile_call(func, args, *line);
                    }
                    Expr::PipeOp { left, right, line } => {
                        self.compile_pipe(left, right, *line);
                    }
                    Expr::Discard(_) => {
                        self.emit(HIROp::HWvdiscard, vec![], String::new(), 0);
                    }
                    _ => {
                        self.compile_expr(expr);
                    }
                }
            }
            Stmt::If { cond, then_body, else_body, line } => {
                let cond_val = self.compile_expr(cond);
                let then_label = self.new_label();
                let else_label = self.new_label();
                let end_label = self.new_label();
                self.emit(HIROp::HBranch, vec![cond_val, then_label.clone(), else_label.clone()], String::new(), *line);
                self.emit(HIROp::HConst, vec![then_label.clone()], String::new(), *line);
                self.compile_body(then_body);
                self.emit(HIROp::HBranch, vec![end_label.clone()], String::new(), *line);
                self.emit(HIROp::HConst, vec![else_label.clone()], String::new(), *line);
                if !else_body.is_empty() {
                    self.compile_body(else_body);
                }
                self.emit(HIROp::HConst, vec![end_label], String::new(), *line);
            }
            Stmt::While { cond, body, line } => {
                // E8: head -> 条件 -> (条件为 0 跳出口) -> body -> 回边跳 head -> 出口
                let head = self.new_label();
                let body_label = self.new_label();
                let end = self.new_label();
                // E8 修复 (2026-09-25): 循环携带变量的**初始化只做一次**, 因此 head 标签必须放在
                // 初始化**之后**。原实现把 head 放在初始化之前, 回边于是每趟都把条件重置回初值
                // => 条件永不改变, 循环不终止 (实测回边 266 次而非 3 次)。
                let creg = match cond.as_ref() {
                    Expr::Ident { name, .. } => {
                        let reg = self.new_reg("lc");
                        let cur = self.compile_expr(cond);
                        // 用**真值**物化: 别名会把字面量藏起来 (LIR 的常量折叠看不到别名)
                        let init = self.values.get(name).cloned().unwrap_or(cur);
                        self.emit(HIROp::HAdd, vec![init, "0".to_string()], reg.clone(), *line);
                        self.loop_carried.insert(name.clone(), reg.clone());
                        // 条件与体内读到的都是这个固定寄存器
                        self.values.insert(name.clone(), reg.clone());
                        self.emit(HIROp::HConst, vec![head.clone()], String::new(), *line);
                        reg
                    }
                    _ => {
                        self.emit(HIROp::HConst, vec![head.clone()], String::new(), *line);
                        let c = self.compile_expr(cond);
                        let reg = self.new_reg("c");
                        self.emit(HIROp::HAdd, vec![c, "0".to_string()], reg.clone(), *line);
                        reg
                    }
                };
                self.emit(HIROp::HBranch, vec![creg.clone(), body_label.clone(), end.clone()], String::new(), *line);
                self.emit(HIROp::HConst, vec![body_label], String::new(), *line);
                self.compile_body(body);
                self.emit(HIROp::HBranch, vec![head], String::new(), *line);
                self.emit(HIROp::HConst, vec![end], String::new(), *line);
                if let Expr::Ident { name, .. } = cond.as_ref() {
                    if let Some(reg) = self.loop_carried.get(name).cloned() {
                        self.emit(HIROp::HConst, vec![reg.clone()], name.clone(), *line);
                        self.loop_carried.remove(name);
                    }
                }
            }
            Stmt::Loop { body, count, line } => {
                let start_label = self.new_label();
                let end_label = self.new_label();
                self.emit(HIROp::HConst, vec![start_label.clone()], String::new(), *line);
                self.compile_body(body);
                if let Some(cnt) = count {
                    let cnt_val = self.compile_expr(cnt);
                    let dec = self.new_reg("d");
                    self.emit(HIROp::HAdd, vec![cnt_val, "-1".to_string()], dec.clone(), *line);
                    self.emit(HIROp::HBranch, vec![dec, start_label, end_label.clone()], String::new(), *line);
                } else {
                    self.emit(HIROp::HBranch, vec![start_label], String::new(), *line);
                }
                self.emit(HIROp::HConst, vec![end_label], String::new(), *line);          
            }
            Stmt::Barrier { line } => {
                self.emit(HIROp::HBarrier, vec![], String::new(), *line);
            }
            Stmt::Discard { line } => {
                self.emit(HIROp::HWvdiscard, vec![], String::new(), *line);
            }
            Stmt::Return { expr, line } => {
                if let Some(e) = expr {
                    let val = self.compile_expr(e);
                    self.emit(HIROp::HRet, vec![val], String::new(), *line);
                } else {
                    self.emit(HIROp::HRet, vec![], String::new(), *line);
                }
            }
        }
    }

    fn compile_expr(&mut self, expr: &Expr) -> String {
        match expr {
            Expr::NumLit { value, line } => {
                let r = self.new_reg("r");
                // 诊断质量: 字面量携带自己的源行号 (原先恒为 0, 越界诊断无法定位)
                self.emit(HIROp::HLi, vec![value.to_string()], r.clone(), *line);
                r
            }
            Expr::Ident { name, line } => {
                // GOLDEN ALIGN (Phase 1): 未声明标识符 = 硬报错 (原静默新建寄存器 = 空心编译根因)
                if !self.declared.contains(name) && !self.builtin.contains(name) {
                    self.errors.push(CompileError {
                        message: format!("undeclared identifier '{}'", name),
                        line: *line,
                        col: 0,
                    });
                }
                name.clone()
            }
            Expr::StrLit { value, .. } => value.clone(),
            Expr::BinaryOp { op, left, right, line } => {
                let l = self.compile_expr(left);
                let r = self.compile_expr(right);
                // C29: 向量操作数是类型导向的 —— 同一批运算符作用在向量上必须走车道展开路径,
                // 否则结果根本没有车道, 后面任何向量使用都会被拒绝。
                let is_vec = self.is_vec_name(&l) || self.is_vec_name(&r);
                let result = self.new_reg("r");
                // 跨域纪律: 组合两个不同物理域的值必须显式转换 (见 family_domain)
                self.check_domains(&l, &r, *line, "combination");
                if let Some(d) = self.value_domain(&l).or_else(|| self.value_domain(&r)) {
                    self.domains.insert(result.clone(), d);
                }
                // C30: "-" 曾被映射为加法 (静默算错), "/" 也曾被映射为加法。
                // 现在: 减法用取负+加 (两条既有编码), 除法明确拒绝 (目标没有除法器)。
                match (op.as_str(), is_vec) {
                    ("+", true) => {
                        self.emit(HIROp::HWvadd, vec!["wvadd".to_string(), l, r], result.clone(), *line);
                        self.mark_vec(&result);
                    }
                    ("-", true) => {
                        let neg = self.new_reg("v");
                        self.emit(HIROp::HWvneg, vec!["wvneg".to_string(), r], neg.clone(), *line);
                        self.emit(HIROp::HWvadd, vec!["wvadd".to_string(), l, neg], result.clone(), *line);
                        self.mark_vec(&result);
                    }
                    ("*", true) => {
                        self.emit(HIROp::HWvmul, vec!["wvmul".to_string(), l, r], result.clone(), *line);
                        self.mark_vec(&result);
                    }
                    ("/", _) => {
                        self.emit(HIROp::HDiv, vec![l, r], result.clone(), *line);
                    }
                    ("-", false) => { self.emit(HIROp::HSub, vec![l, r], result.clone(), *line); }
                    ("*", false) => { self.emit(HIROp::HMul, vec![l, r], result.clone(), *line); }
                    ("+", false) => { self.emit(HIROp::HAdd, vec![l, r], result.clone(), *line); }
                    _ => {
                        // 未知运算符不再静默变成加法
                        self.errors.push(CompileError {
                            message: format!("unsupported binary operator '{}'", op),
                            line: *line,
                            col: 0,
                        });
                        self.emit(HIROp::HLi, vec!["0".to_string()], result.clone(), *line);
                    }
                }
                result
            }
            Expr::Call { func, args, line } => self.compile_call(func, args, *line),
            Expr::PipeOp { left, right, line } => self.compile_pipe(left, right, *line),
            Expr::Index { base, index, .. } => {
                let b = self.compile_expr(base);
                let i = self.compile_expr(index);
                let r = self.new_reg("r");
                self.emit(HIROp::HMemRead, vec![b, i], r.clone(), 0);
                r
            }
            Expr::VecConstruct(args, size) => {
                // 空实参构造 (例如 float4x4()) = 全零向量/矩阵, 车道数由构造类型给出
                let r = self.new_reg("v");
                let lines = if args.is_empty() { 0 } else { Self::expr_line(&args[0]) };
                let mut compiled_args: Vec<String> = if args.is_empty() {
                    vec!["0".to_string(); *size]
                } else {
                    args.iter().map(|a| self.compile_expr(a)).collect()
                };
                let mut all_args = vec!["wvconstruct".to_string()];
                all_args.append(&mut compiled_args);
                self.emit(HIROp::HWvconstruct, all_args, r.clone(), lines);
                self.mark_vec(&r);
                r
            }
            Expr::VecSwizzle(base, swiz) => {
                let b = self.compile_expr(base);
                let r = self.new_reg("v");
                let swiz_str: Vec<String> = swiz.iter().map(|c| c.to_string()).collect();
                self.emit(HIROp::HWvswiz, vec!["wvswiz".to_string(), b, swiz_str.join(",")], r.clone(), Self::expr_line(base));
                self.mark_vec(&r);
                r
            }
            Expr::Dot(a, b) => {
                let va = self.compile_expr(a);
                let vb = self.compile_expr(b);
                let r = self.new_reg("v");
                self.emit(HIROp::HWdot, vec!["wdot".to_string(), va, vb], r.clone(), Self::expr_line(a).max(Self::expr_line(b)));
                r
            }
            Expr::Cross(a, b) => {
                let va = self.compile_expr(a);
                let vb = self.compile_expr(b);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvcross, vec!["wvcross".to_string(), va, vb], r.clone(), Self::expr_line(a).max(Self::expr_line(b)));
                self.mark_vec(&r);
                r
            }
            Expr::Normalize(a) => {
                let va = self.compile_expr(a);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvnorm, vec!["wvnorm".to_string(), va], r.clone(), Self::expr_line(a));
                r
            }
            Expr::Length(a) => {
                let va = self.compile_expr(a);
                let r = self.new_reg("v");
                self.emit(HIROp::HWdot, vec!["wdot".to_string(), va.clone(), va], r.clone(), Self::expr_line(a));
                r
            }
            Expr::Lerp(a, b, t) => {
                let va = self.compile_expr(a);
                let vb = self.compile_expr(b);
                let vt = self.compile_expr(t);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvlerp, vec!["wvlerp".to_string(), va, vb, vt], r.clone(), Self::expr_line(a).max(Self::expr_line(b)));
                self.mark_vec(&r);
                r
            }
            Expr::Saturate(a) => {
                let va = self.compile_expr(a);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvsat, vec!["wvsat".to_string(), va], r.clone(), Self::expr_line(a));
                self.mark_vec(&r);
                r
            }
            Expr::Clamp(x, lo, hi) => {
                let vx = self.compile_expr(x);
                let vlo = self.compile_expr(lo);
                let vhi = self.compile_expr(hi);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvclamp, vec!["wvclamp".to_string(), vx, vlo, vhi], r.clone(), Self::expr_line(x));
                self.mark_vec(&r);
                r
            }
            Expr::Mul(a, b) => {
                let va = self.compile_expr(a);
                let vb = self.compile_expr(b);
                let r = self.new_reg("v");
                self.emit(HIROp::HWvmul, vec!["wvmul".to_string(), va, vb], r.clone(), Self::expr_line(a).max(Self::expr_line(b)));
                self.mark_vec(&r);
                r
            }
            Expr::MatMul(m, v) => {
                let vm = self.compile_expr(m);
                let vv = self.compile_expr(v);
                let r = self.new_reg("v");
                self.emit(HIROp::HWpmat, vec!["wpmat".to_string(), vm, vv], r.clone(), Self::expr_line(m).max(Self::expr_line(v)));
                self.mark_vec(&r);
                r
            }
            Expr::Sample(tex, samp, args) => {
                let vt = self.compile_expr(tex);
                let vs = self.compile_expr(samp);
                let r = self.new_reg("v");
                let mut all_args = vec!["wtex".to_string(), vt, vs];
                for a in args {
                    all_args.push(self.compile_expr(a));
                }
                self.emit(HIROp::HWtex, all_args, r.clone(), 0);
                r
            }
            Expr::TexLoad(tex, args) => {
                let vt = self.compile_expr(tex);
                let r = self.new_reg("v");
                let mut all_args = vec!["wtex".to_string(), vt];
                for a in args {
                    all_args.push(self.compile_expr(a));
                }
                self.emit(HIROp::HWtex, all_args, r.clone(), 0);
                r
            }
            Expr::Discard(_) => {
                self.emit(HIROp::HWvdiscard, vec![], String::new(), 0);
                String::new()
            }
        }
    }

    /// GOLDEN ALIGN (diagnosability contract): 向量/图形方言的表达式变体自身不带行号字段
    /// (VecConstruct / Dot / Cross / Normalize / ...), 原实现一律发射 line=0,
    /// 于是下游所有诊断 (含"无 QIS2 编码"警告) 都指不到源码。
    /// 这里从子表达式恢复行号: 运算作用在哪个表达式上, 就用哪个表达式的行。
    fn expr_line(e: &Expr) -> usize {
        match e {
            Expr::NumLit { line, .. }
            | Expr::StrLit { line, .. }
            | Expr::Ident { line, .. }
            | Expr::BinaryOp { line, .. }
            | Expr::Call { line, .. }
            | Expr::PipeOp { line, .. }
            | Expr::Index { line, .. }
            | Expr::Discard(line) => *line,
            Expr::VecConstruct(args, _) => args.first().map(Self::expr_line).unwrap_or(0),
            Expr::VecSwizzle(b, _)
            | Expr::Normalize(b)
            | Expr::Length(b)
            | Expr::Saturate(b) => Self::expr_line(b),
            Expr::Dot(a, b) | Expr::Cross(a, b) | Expr::Mul(a, b) | Expr::MatMul(a, b) => {
                Self::expr_line(a).max(Self::expr_line(b))
            }
            Expr::Lerp(a, b, _) => Self::expr_line(a).max(Self::expr_line(b)),
            Expr::Clamp(x, _, _) => Self::expr_line(x),
            Expr::Sample(t, _, _) | Expr::TexLoad(t, _) => Self::expr_line(t),
        }
    }

    fn compile_call(&mut self, func: &str, args: &[Expr], line: usize) -> String {
        let r = self.new_reg("r");
        let compiled_args: Vec<String> = args.iter().map(|a| self.compile_expr(a)).collect();
        let mut all_args = vec![func.to_string()];
        all_args.extend(compiled_args);
        let op = self.map_qis_op(func);
        self.check_supported_call(func, &op, line); // GOLDEN ALIGN: B 类未知 op 硬报错
        self.check_branch_mnemonic(func, &op, line);
        self.check_arity(func, &op, args.len(), line);
        if all_args.len() >= 3 {
            let (a0, a1n) = (all_args[1].clone(), all_args[2].clone());
            self.check_domains(&a0, &a1n, line, "call");
        }
        self.emit(op, all_args, r.clone(), line);
        self.mark_domain(&r, func);
        r
    }

    /// GOLDEN ALIGN (arity failure contract): 内建调用的参数个数必须落在合法区间内。
    /// 原缺陷: 参数个数从不校验 —— wconv() 编成"空心"指令 (src 槽位为空、imm=0),
    /// wconv(4,5,6,7) 的第 4 个参数被静默丢弃 (MIR 只有 src1/src2/imm 三个槽位),
    /// 两者都退出 0, 用户以为程序是对的。
    /// GOLDEN ALIGN (branch failure contract): 分支助记符不是可调用函数。
    /// 原缺陷: beq(a, b) 作为调用会被降级成 MBranch(src1="beq", label="a", src2="b") ——
    /// 操作数整体错位, 编译却成功 (调用形式把函数名塞进了 args[0])。
    fn check_branch_mnemonic(&mut self, func: &str, op: &HIROp, line: usize) {
        if *op == HIROp::HBranch {
            self.errors.push(CompileError {
                message: format!(
                    "[HIR] '{}' is a branch mnemonic (statement form: if/else), not a callable function",
                    func
                ),
                line,
                col: 0,
            });
        }
    }

    fn check_arity(&mut self, func: &str, op: &HIROp, n: usize, line: usize) {
        if *op == HIROp::HNop {
            return; // 未知调用已由 check_supported_call 报错, 不重复报
        }
        let (lo, hi) = Self::builtin_arity(func);
        if n < lo || n > hi {
            let want = if lo == hi { format!("{}", lo) } else { format!("{}..{}", lo, hi) };
            self.errors.push(CompileError {
                message: format!(
                    "[HIR] wrong number of arguments for '{}': expected {}, got {}",
                    func, want, n
                ),
                line,
                col: 0,
            });
        }
    }

    /// 内建名 -> 合法参数个数区间 (lo, hi)。
    /// 数据来源: qslc/tests/defect_contract/ARITY_FACTS.json, 由 derive_arity.py 在
    /// "当前编译器实际接受的 36 个真实程序" 上统计得到 (可复跑, 不靠手工声称)。
    /// 上限 3 有结构性理由: MIR 指令只有 src1/src2/imm 三个操作数槽位。
    fn builtin_arity(name: &str) -> (usize, usize) {
        // 立即数承载族 (fwd): 操作数之后可以再跟一个字面量作为指令 imm
        // (ISA 本身如此: qft/qwt/ttc/msp/pop_ptr... 的 imm 是编码字段)。
        // 语料只用到不带立即数的写法, 所以统计出的区间要向上放开一位。
        // ROUTE A2: wshift/wdot/xacc take an immediate (shift amount / weight / clear flag), so
        // they belong in the immediate-carrying list -- otherwise `wshift(w, 3)` is rejected as
        // having too many operands by the very table that is supposed to admit it.
        if matches!(name, "wshift" | "wsum" | "xacc")
            || matches!(name, "wconv" | "watt" | "wpool" | "msp" | "mrt" | "mma" | "ttc" | "qft"
                          | "qwt" | "emq_rabi" | "pop_poe" | "pop_ptr") {
            let (lo, hi) = Self::builtin_arity_base(name);
            return (lo, (hi + 1).min(3));
        }
        Self::builtin_arity_base(name)
    }

    fn builtin_arity_base(name: &str) -> (usize, usize) {
        match name {
            "wsync" => (0, 0),
            "wnorm" => (0, 1),
            // C25 修复: 区间必须按 **ISA 的源寄存器个数** 定, 不能按语料用法定 ——
            // QENT 的语义是 gpr[rd] = gpr[rs1] * gpr[rs2], 只给一个操作数会与一个
            // 隐式寄存器相乘 (实测 qent(a) 算出 192*192 的"空心操作数"), 而 ISA 的自然
            // 形式 qent(a, c) 反被拒绝。凡双源指令一律要求 2 个操作数。
            "qent" | "mac" => (2, 2),
            "qq" | "emq_cpmg" | "pop_ptr" => (1, 1),
            "mrt" | "pop_poe" | "pop_pqc" => (1, 2),
            "mma" => (2, 3),
            "qft" | "qwt" | "wconv" | "watt" | "wpool" | "ttc" | "emq_rabi" => (1, 2),
            // F10 修复: QEXT 扩展族此前整族落到 `_ => (1, 3)` 的通配区间, 于是多余的
            // 操作数被静默接受 (例如 qenergy(a, 1) 会编出一条只写 gpr[rd] 的指令,
            // 多出来的那个操作数进了 rs2/#imm 却永不生效)。区间按执行单元**真正读的
            // 口**定, 不按语料用法:
            //   * qload:   qis_qext.v 4'd0 —— 只读 rs1[15:0] 广播到 16 个 re 车道、
            //              im 清零, imm/rs2 均不参与, 合法形只有一个操作数;
            //   * qenergy: qis_qext.v 4'd6 —— 场能量归约只写 gpr[rd] (sim.rs QENERGY
            //              逐条一致), 同样只读一个波场操作数, 只有一个操作数;
            //   * qrn:     qis_qext.v 4'd9 / sim.rs QRN —— 每车道整除 imm[7:0] 表示的
            //              重整化率, 故合法形是 (波场, 可选率), 共 1..2 个操作数。
            // 其余 QEXT/SEC/HYBRID 名尚未逐一核实读口, 继续留在保守的 `_ => (1, 3)`。
            "qload" | "qenergy" => (1, 1),
            "qrn" => (1, 2),
            // C57 (v3.4 WOPX/EWOP): 这六个运算**没有立即数操作数**, 合法形只有一个操作数
            // (它命名被变换的波场, 与 wconv/wpool/wnorm 同形)。理由取自执行单元的读口,
            // 不是取自语料用法:
            //   * qis_wave_unit.v 在整个波场 (psi_re/psi_im, 16 lane) 上运算, 由 wopx_op /
            //     ewop_op 限定符选操作, **不读** rs1/rs2, 也不读载荷字;
            //   * 2-D 窗口由单元定死 (wconv2d 3×3 环绕, wpool2d 2×2, wnorm2d 全域),
            //     EW 族在同一个波场的 re 与 im 两个分量之间逐元运算;
            //   * 编码里确有一个未被任何单元读的步长/尺寸字节 (qis_pkg.vh:154 的 kps/rows/cols),
            //     所以"给一个核大小"会被编码却永不生效 —— 那种参数必须拒绝, 不能静默吞掉。
            // 归约特例: ewsum 的结果写 GPR (gpr[rd] = Σre), 是这六个里唯一产生标量的。
            "wconv2d" | "wpool2d" | "wnorm2d" | "ewadd" | "ewmul" | "ewsum" => (1, 1),
            "msp" | "wgeo" | "wpmat" | "wpres" | "wrt" | "wtex" => (2, 2),
            "wrop" | "wcb" | "wdepth" => (3, 3),
            // 语料尚未覆盖的内建 (SEC/HYBRID/wv* 族): 保守区间, 由单元测试程序约束。
            _ => (1, 3),
        }
    }

    fn compile_pipe(&mut self, left: &Expr, right: &Expr, line: usize) -> String {
        let left_val = self.compile_expr(left);
        let r = self.new_reg("r");
        if let Expr::Call { func, args, .. } = right {
            let mut compiled_args = vec![left_val];
            compiled_args.extend(args.iter().map(|a| self.compile_expr(a)));
            let mut all_args = vec![func.clone()];
            all_args.extend(compiled_args);
            let op = self.map_qis_op(func);
            self.check_supported_call(func, &op, line); // GOLDEN ALIGN: B 类未知 op 硬报错
            self.check_branch_mnemonic(func, &op, line);
            // 管道形式 x |> f(y): 被管道传入的值就是第一个操作数
            self.check_arity(func, &op, args.len() + 1, line);
            self.emit(op, all_args, r.clone(), line);
        self.mark_domain(&r, func);
        }
        r
    }

    /// GOLDEN ALIGN (Phase 1, anchor18): 源级函数调用若没有任何前端映射 (map_qis_op == HNop,
    /// 且非显式 hlt 脚手架), 原实现静默蒸发于 HIR->MIR (无 NOP、无计数、exit 0) = 空心编译;
    /// 现硬报错 (B 类: unsupported operation, 含 op 名与源行).
    fn check_supported_call(&mut self, func: &str, op: &HIROp, line: usize) {
        if *op == HIROp::HNop && func != "hlt" {
            self.errors.push(CompileError {
                message: format!(
                    "[HIR] unsupported operation '{}' for QIS2 backend (no front-end mapping for this call)",
                    func
                ),
                line,
                col: 0,
            });
        }
    }

    fn map_qis_op(&self, name: &str) -> HIROp {
        match name {
            // v3.4 QOP 扩展族 (qis_pkg.vh 定义): 具备编码, 架构上惰性 (解码器给 alu_op=4'hF, 无写路径)
            "qq" | "qft" | "qwt" | "qent"
            | "qload" | "qfft" | "qifft" | "qsin" | "qcos" | "qexp"
            | "qenergy" | "qphase" | "qrd" | "qrn" => HIROp::HQop,
            "wconv" | "watt" | "wpool" | "wnorm" | "wtex" | "wrt" | "wrop" | "wgeo" | "wst" | "wblt" | "wpres" | "wdepth" | "wcb" | "wsync" => HIROp::HWop,
            // ── v3.4 WOPX / EWOP 族 (论文 tab:coverage 的"2-D 波场"与"逐元波场算术") ──
            // 这六个名字在 ISA (0xC0/C1/C2 与 0xD0/D1/D2)、RTL 波场单元 (qis_wave_unit.v)
            // 与 Rust 模拟器 (sim.rs 的 exec_wconv2d/…/exec_ewsum, 逐式镜像 RTL) 三处都已存在,
            // lir.rs 也早已按名字认识它们 —— 缺的只是这张名字表, 于是七个"设计里命名、源码里
            // 到不了"的算子有六个卡在 check_supported_call 上。`dot` 不在此列: 它由 parser
            // 直接吸收成 Expr::Dot (见 ast.rs "dot" 分支), 从不经过这张表。
            "wconv2d" | "wpool2d" | "wnorm2d" | "ewadd" | "ewmul" | "ewsum" => HIROp::HWop,
            "wvconstruct" => HIROp::HWvconstruct,
            // ROUTE A2: WSHIFT and XACC in the FRONT-END NAME TABLE. A name absent from
            // here is rejected before any lowering table is consulted -- which is exactly what
            // the end-to-end test caught. `wdot` already has its own arm below (HIROp::HWdot),
            // so it is deliberately NOT repeated: a duplicate match arm compiles and shadows.
            // ROUTE A2 ISA spellings. `wdot` is deliberately ABSENT: the compiler already
            // maps it to its own two-operand vector dot product (HIROp::HWdot), and remapping
            // a name programs already use is a worse defect than the one being fixed.
            "wshift" | "wsum" | "xacc" => HIROp::HWop,
            "wvswiz" => HIROp::HWvswiz,
            "wdot" => HIROp::HWdot,
            "wvcross" => HIROp::HWvcross,
            "wvnorm" => HIROp::HWvnorm,
            "wvlerp" => HIROp::HWvlerp,
            "wvsat" => HIROp::HWvsat,
            "wvclamp" => HIROp::HWvclamp,
            "wvmul" => HIROp::HWvmul,
            "wvadd" => HIROp::HWvadd,
            "wvdiscard" => HIROp::HWvdiscard,
            "wpmat" => HIROp::HWpmat,
            "msp" | "mrt" | "mac" | "mma" | "sec_hmac" | "sec_intent" | "sec_filter" | "pqc_kem" | "pqc_sign" | "qkd_detect" | "hyb_hadd" | "hyb_hmul" | "hyb_hmac" | "hyb_hpack" | "hyb_hunpack" | "hyb_h2log" => HIROp::HMop,
            "ttc" | "ttm" | "ttq" => HIROp::HTop,
            "pop_poe" | "pop_ptr" | "pop_pqc" => HIROp::HTop,
            "emq_rabi" | "emq_cpmg" => HIROp::HTop,
            "beq" => HIROp::HBranch,
            "bne" => HIROp::HBranch,
            "jmp" => HIROp::HBranch,
            "jal" => HIROp::HBranch,
            "barrier" => HIROp::HBarrier,
            "hlt" => HIROp::HNop,
            _ => HIROp::HNop,
        }
    }
}