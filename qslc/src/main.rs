use qslc::QSLCompiler;
use std::env;

const DEMO_QSL: &str = r#"
// WeaveSummer QSL Demo Program
// B1 Rust Compiler Auto-Compile

fn main() {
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
"#;

fn print_usage() {
    println!("qslc — QSL → QIS Production Compiler (Rust)");
    println!("Usage:");
    println!("  qslc compile <input.qs> [-o output.qis2] [-O<N>]  Compile QSL to QIS2");
    println!("      --strict-encoding   无 QIS2 编码的运算一律硬失败 (自本版起为默认行为)");
    println!("      --allow-encoding-gaps  显式接受缺口: 无编码运算降级为 NOP 并在摘要中列出 (默认拒绝)");
    println!("  qslc sim <input.qis2> [--dump] [--vcd out.vcd]     Simulate QIS2 binary");
    println!("  qslc run <input.qs> [-o out.qis2] [--dump]          Compile + Simulate");
    println!("  qslc bennett <input.qs> [--metric r|rs] [--threshold T] [--json]");
    println!("                [--emit-mir out.mir] [--emit-qis2 out.qis2] [--no-landmarks] [--r2]");
    println!("                                                      Run the reversible pass on the");
    println!("                                                      compiler's REAL MIR and report it");
    println!("  qslc --test                                        Run compiler tests");
    println!("  qslc --simtest                                      Run simulator tests");
    println!("  qslc --demo                                        Write and compile demo");
    println!("  qslc --help                                        Show this help");
    println!();
    println!("  --isa rev-ext   OPT-IN, DEFAULT OFF.  Enable the proposed inverse surface: the four");
    println!("                  inverse encodings OP_SUB 0x93, OP_QFT_INV 0x96, OP_WSCALE_INV 0x15");
    println!("                  and OP_UNPOOL 0x19, plus the state the two opcode-plus-state ones");
    println!("                  read.  Without this switch the toolchain is the shipped ISA and");
    println!("                  every stream is byte-identical.");
    println!("  --isa v3.4      OPT-OUT, THE ONLY WAY TO GET THE FROZEN TABLE.  Run qfft/qifft on");
    println!("                  the frozen v3.4 twiddle constants -- the eight-point set whose");
    println!("                  three-bit twiddle functions leave indices 8..15 unrotated -- instead");
    println!("                  of the corrected sixteen-entry table the ISA's QFFT clause states.");
    println!("                  The corrected table is the DEFAULT and needs no switch; this exists");
    println!("                  so that a recorded v3.4 result stays reproducible.");
    println!("  --no-landmarks  OPT-IN, DEFAULT OFF, `bennett` ONLY.  Suppress the emission of the");
    println!("                  Bennett clock's three landmark kinds (RevMarker, CheckpointBarrier,");
    println!("                  RevEnd).  Those landmarks are 26 of the 30 words the pass adds over");
    println!("                  four realised inverses -- 86.7 % of its cost -- and they are what");
    println!("                  paper (4)'s design claims to remove by carrying the clock in the");
    println!("                  encoding.  The switch changes NOTHING ELSE: liveness, R/S/I, the");
    println!("                  gate, the encodability table and the in-place test are identical");
    println!("                  between the two arms, so a difference is attributable to the");
    println!("                  landmarks.  It is the instrument for criterion A-1/H2.");
    println!("  --r2            OPT-IN, DEFAULT OFF, `bennett` ONLY.  Paper (4)'s R2 arm: at a");
    println!("                  region's close, take a 512-bit snapshot of the wave field");
    println!("                  (OP_PSI_SAVE 0x1E) and replay the region's wave inverses in");
    println!("                  REVERSE order, so the field returns to the snapshot while the");
    println!("                  region's live-out survives in the copy.  The snapshot is not");
    println!("                  optional: 8 of the 10 genuinely-live sites' live-out IS the shared");
    println!("                  field and no LIROp is a field copy, so undo without it destroys the");
    println!("                  returned value.  Charged under M1: 1 opcode byte (0x1F) + 1 word");
    println!("                  per region close.");
}

/// ── THE CLOCK-LANDMARK SUPPRESSION HANDLE (`--no-landmarks`) ──
///
/// Opt-in, default off.  The shipped Bennett pass emits its clock as instructions:
/// `RevMarker` at the head, a `CheckpointBarrier` before each I-class instruction, and `RevEnd`
/// at the tail.  Those three landmarks are **86.7 % of what the pass costs** — 26 of the 30
/// words it adds over four realised inverses (`BASELINE.md` §1.5) — and they are the exact cost
/// paper ④'s design claims to remove by carrying the clock in the encoding.
///
/// This switch is the instrument for that claim (`ACCEPTANCE.md` criterion **A-1 / H2**).  It
/// suppresses the *emission* of the three landmark kinds and changes **nothing else**: the
/// liveness pass, the R/S/I classification, the gate, the encodability table and the in-place
/// test are byte-identical between the two arms.  That is what lets a difference between the arms
/// be attributed to the landmarks rather than to some filter that was quietly relaxed alongside
/// them.
///
/// Default off means every existing caller, every pinned number and every committed artifact is
/// unaffected.
fn no_landmarks(args: &[String]) -> bool {
    args.iter().any(|a| a == "--no-landmarks")
}

/// ── R2: THE LIVE-OUT COPY AND THE UNDO LEG (`bennett --r2`) ──
///
/// Opt-in, default off. Paper ④'s R2 arm: at a region's close it takes a 512-bit snapshot of the
/// wave field (`OP_PSI_SAVE 0x1E`) and then replays the region's wave inverses in **reverse order**,
/// so the field returns to the snapshot while the region's live-out survives in the copy.
///
/// **Why the copy is not optional, measured rather than assumed** (`raw/r2_feasibility.json`):
/// every wave op writes one shared field in place, a wave value's name is not a private copy, 8 of
/// the 10 genuinely-live sites' live-out IS that field, and **0 of 78** `LIROp` variants is a field
/// copy. Reverse-order undo without the copy destroys the value the function is about to return, so
/// `DESIGN.md` §5.3's "no instruction, no byte, no bit" cannot stand.
///
/// **Charged under M1:** one opcode byte (`0x1F` for the restore; `0x1E` is the save) plus one word
/// per region close.
///
/// Default off means every existing caller, every pinned number and every committed artifact is
/// unaffected.
fn r2_enabled(args: &[String]) -> bool {
    args.iter().any(|a| a == "--r2")
}

/// ── THE OPT-IN INVERSE SURFACE (`--isa rev-ext`) ──
/// Default off.  It is a *proposal*: four encodings no silicon implements plus the state two of
/// them read.  An explicit switch is what makes it measurable against the shipped ISA instead of
/// silently replacing it.  It does not select the QFFT table -- see `isa_table_v34`.
fn isa_rev_ext(args: &[String]) -> bool {
    match args.iter().position(|a| a == "--isa").and_then(|i| args.get(i + 1)) {
        Some(v) => v == "rev-ext",
        None => false,
    }
}

/// ── THE EXPLICIT OPT-OUT FROM THE DELIVERED QFFT DEFINITION (`--isa v3.4`) ──
/// The corrected sixteen-entry table is the default, because it is what the delivered definition
/// says `qfft`/`qifft` compute and a toolchain whose default disagrees with its own definition is
/// not a conforming artifact.  This switch restores the frozen v3.4 constants, which is the only
/// way to reach them, so that a recorded v3.4 result can still be reproduced.
fn isa_table_v34(args: &[String]) -> bool {
    matches!(args.iter().position(|a| a == "--isa").and_then(|i| args.get(i + 1))
                 .map(|s| s.as_str()),
             Some("v3.4"))
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 || args.contains(&"--help".to_string()) {
        print_usage();
        return;
    }

    // Handle --test
    if args.contains(&"--test".to_string()) {
        run_tests();
        return;
    }

    // Handle --simtest
    if args.contains(&"--simtest".to_string()) {
        qslc::sim::run_sim_tests();
        return;
    }

    // Handle --demo
    if args.contains(&"--demo".to_string()) {
        run_demo(&args);
        return;
    }

    // Subcommand dispatch
    let subcmd = &args[1];
    match subcmd.as_str() {
        "compile" => cmd_compile(&args),
        "sim" => cmd_sim(&args),
        "run" => cmd_run(&args),
        "bennett" => cmd_bennett(&args),
        _ => {
            // Backward compatibility: treat as input file
            cmd_compile(&args);
        }
    }
}

/// GOLDEN ALIGN (encoding-gap contract): --strict-encoding 把"无编码降级为 NOP"从警告升级为硬失败。
fn strict_encoding(args: &[String]) -> bool {
    args.contains(&"--strict-encoding".to_string())
}

fn report_encoding_gaps(result: &qslc::error::CompileResult, args: &[String]) {
    if result.encoding_gaps.is_empty() {
        return;
    }
    let detail: Vec<String> = result
        .encoding_gaps
        .iter()
        .map(|(n, l)| format!("{}@line{}", n, l))
        .collect();
    if strict_encoding(args) {
        eprintln!(
            "ERROR: {} operation(s) have no QIS2 instruction encoding (--strict-encoding): {}",
            result.encoding_gaps.len(),
            detail.join(", ")
        );
        std::process::exit(1);
    }
    println!(
        "  Gaps:    {} operation(s) emitted as NOP — results NOT computed: {}",
        result.encoding_gaps.len(),
        detail.join(", ")
    );
}

fn cmd_compile(args: &[String]) {
    let input = if args[1] == "compile" { args.get(2) } else { args.get(1) };
    let Some(input) = input else {
        eprintln!("ERROR: No input file specified");
        print_usage();
        std::process::exit(1);
    };
    let output = find_output(args);
    let opt_level = find_opt_level(args);

    let compiler = QSLCompiler::new(opt_level)
        .with_encoding_gap_policy(args.contains(&"--allow-encoding-gaps".to_string()))
        .with_isa_rev_ext(isa_rev_ext(args));
    let result = compiler.compile_file(input, &output);

    if result.success {
        println!("  Binary:  {} bytes", result.binary_size);
        println!("  HIR:     {} instructions", result.hir_count);
        println!("  MIR:     {} instructions (optimized, O{})", result.mir_count, opt_level);
        println!("  LIR:     {} instructions (PCU-ready)", result.lir_count);
        // Printed only when the extension is on, so the default path's stdout is unchanged.
        if isa_rev_ext(args) {
            println!("  ISA:     reversible-extension (--isa rev-ext: OP_SUB 0x93 / \
                      OP_QFT_INV 0x96 / OP_WSCALE_INV 0x15 / OP_UNPOOL 0x19)");
        }
        println!("  Time:    {:.2} ms", result.compile_time_ms);
        println!("  Output:  {}", output);
        report_encoding_gaps(&result, args);
        println!("  [OK] Compilation successful!");
    } else {
        for err in &result.errors {
            eprintln!("  ERROR: {}", err);
        }
        std::process::exit(1);
    }
}

/// Run the reversible (Bennett) pass over the **real** front-end MIR of a program.
///
/// This exists so that the evaluation can be computed on what the compiler actually
/// produces, instead of on instruction mixes synthesised from documented R/S/I counts.
/// The two are not the same: the front end emits literal materialisation, `pass` aliases
/// and `MRet`, all classified I, so a real program's lossless share is materially lower
/// than the mix-based figure (defect C46 in the ledger).
fn cmd_bennett(args: &[String]) {
    let Some(input) = args.get(2) else {
        eprintln!("ERROR: No input file specified for bennett");
        return;
    };
    let json = args.contains(&"--json".to_string());
    let metric = match args.iter().position(|a| a == "--metric").and_then(|i| args.get(i + 1)) {
        Some(m) if m == "rs" || m == "r+s" => qslc::mir::GateMetric::RPlusS,
        _ => qslc::mir::GateMetric::ROnly,
    };

    let source = match std::fs::read_to_string(input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("ERROR: cannot read '{}': {}", input, e);
            std::process::exit(1);
        }
    };
    let opt_level = find_opt_level(args);
    let mir = match qslc::mir::compile_mir_for_eval(&source, opt_level) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    };
    // The gate is a policy parameter: no real program clears the default 0.70 under either
    // metric, so reproducing the pass at another operating point requires saying so.
    let threshold = args.iter().position(|a| a == "--threshold")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(qslc::mir::BennettPass::DEFAULT_THRESHOLD);
    let (out, report) = if r2_enabled(args) {
        qslc::mir::MIROptimizer::optimize_with_bennett_r2(
            &mir, threshold, metric, isa_rev_ext(args), no_landmarks(args), true)
    } else {
        qslc::mir::MIROptimizer::optimize_with_bennett_armed(
            &mir, threshold, metric, isa_rev_ext(args), no_landmarks(args))
    };    let report = match report {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ERROR: {:?}", e);
            std::process::exit(1);
        }
    };
    if let Some(p) = args.iter().position(|a| a == "--emit-mir").and_then(|i| args.get(i + 1)) {
        // `imm` is the seventh field.  It is not cosmetic: under the extension three of the
        // inverse encodings are parameterised by the forward operand (the qft factor, watt's
        // hd, the pooling stride), and the gap measurement recomputes the partition from this
        // text, so an independent reader needs the value the decision was made on.
        //
        // The eighth and ninth fields are the instruction's **label** ("who falls here") and its
        // jump **target** ("where this goes"), both empty for almost every instruction.  They
        // are here because the control-flow question cannot be recomputed without them: the
        // admit filters ask whether a resource is observed *on any path from the site*, and the
        // answer needs the back edges.  Older readers are unaffected -- the first seven fields
        // are unchanged and `parse_mir` ignores the rest.
        let text: String = out.iter()
            .map(|i| format!("{:?}\t{}\t{}\t{}\t{}\t{:e}\t{}\t{}\t{}\n", i.op, i.func, i.dest, i.src1, i.src2, i.epsilon, i.imm, i.label, i.target))
            .collect();
        match std::fs::write(p, text) {
            Ok(()) => println!("  MIR out:     {} ({} instructions)", p, out.len()),
            Err(e) => { eprintln!("ERROR: cannot write '{}': {}", p, e); std::process::exit(1); }
        }
    }
    if let Some(p) = args.iter().position(|a| a == "--emit-qis2").and_then(|i| args.get(i + 1)) {
        // The lowering must be told about R2 as well as the pass, or it will refuse the very
        // reverse operator the pass just emitted and the R2 arm would be unable to produce a
        // binary at all.  Measured: that is exactly what the first version did.
        match qslc::lir::emit_mir_program_r2(&out, p, isa_rev_ext(args), r2_enabled(args)) {
            Ok(n) => println!("  QIS2 out:    {} ({} bytes)", p, n),
            Err(e) => { eprintln!("ERROR: cannot emit injected program: {}", e); std::process::exit(1); }
        }
    }

    if json {
        let ext: Vec<String> = report.extension_inverses.iter()
            .map(|(b, n, c)| format!("{{\"byte\":{:?},\"opcode\":{:?},\"sites\":{}}}", b, n, c))
            .collect();
        println!(
            "{{\"file\":{:?},\"metric\":\"{:?}\",\"mir_instructions\":{},\"r\":{},\"s\":{},\"i\":{},\
             \"r_fraction\":{:.6},\"s_fraction\":{:.6},\"i_fraction\":{:.6},\"threshold\":{:.6},\
             \"gate_value\":{:.6},\"gate_open\":{},\"injected\":{},\"eligible\":{},\"unencodable\":{},\"in_place\":{},\"coverage\":{:.6},\
             \"isa_rev_ext\":{},\"extension_inverses\":[{}],\
             \"post_injection_mir\":{},\"landmarks_suppressed\":{}}}",
            input, report.gate_metric, mir.len(),
            report.r_count, report.s_count, report.i_count,
            report.r_fraction, report.s_fraction, report.i_fraction,
            threshold, report.gate_value, report.threshold_met,
            report.injected_count, report.eligible_count, report.unencodable_count,
            report.in_place_count, report.coverage,
            isa_rev_ext(args), ext.join(","),
            out.len(), no_landmarks(args)
        );
    } else {
        println!("  File:        {}", input);
        println!("  MIR:         {} instructions (real front-end MIR, O{})", mir.len(), opt_level);
        println!("  Classes:     R={} S={} I={}", report.r_count, report.s_count, report.i_count);
        println!("  Fractions:   R={:.3} S={:.3} I={:.3}",
                 report.r_fraction, report.s_fraction, report.i_fraction);
        println!("  Metric:      {:?}", report.gate_metric);
        println!("  Gate:        {:.3} vs threshold {:.3} -> {}",
                 report.gate_value, threshold,
                 if report.threshold_met { "OPEN" } else { "CLOSED" });
        println!("  Eligible:    {} dest-last-use site(s)", report.eligible_count);
        println!("  Injected:    {} realised as an ISA inverse", report.injected_count);
        println!("  Refused:     {} unencodable (no ISA inverse), {} in-place (effect not confined \
to dest), {} no inverse defined",
                 report.unencodable_count, report.in_place_count, report.skipped_count);
        println!("  Coverage:    {:.1}% of eligible sites realised", report.coverage * 100.0);
        println!("  MIR after:   {} instructions", out.len());
    }
}

fn cmd_sim(args: &[String]) {
    let input = args.get(2);
    let Some(input) = input else {
        eprintln!("ERROR: No binary file specified for sim");
        return;
    };
    let dump = args.contains(&"--dump".to_string());
    let vcd_out = args.iter().position(|a| a == "--vcd")
        .and_then(|i| args.get(i + 1).map(|s| s.as_str()));

    match qslc::sim::run_simulation_ext(input, 10000, dump, vcd_out, isa_rev_ext(args),
                                        isa_table_v34(args)) {
        Ok(()) => {}
        Err(e) => {
            // 原缺陷: 只打印 ERROR 但退出码仍是 0 —— 脚本化调用方看到的是"成功"
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

fn cmd_run(args: &[String]) {
    let input = args.get(2);
    let Some(input) = input else {
        eprintln!("ERROR: No input file specified for run");
        return;
    };
    let output = output_for(input, args);
    let opt_level = find_opt_level(args);
    let dump = args.contains(&"--dump".to_string());

    // Step 1: Compile
    println!("── Compile: {} ──", input);
    let compiler = QSLCompiler::new(opt_level)
        .with_encoding_gap_policy(args.contains(&"--allow-encoding-gaps".to_string()))
        .with_isa_rev_ext(isa_rev_ext(args));
    let result = compiler.compile_file(input, &output);

    if !result.success {
        for err in &result.errors {
            eprintln!("  COMPILE ERROR: {}", err);
        }
        std::process::exit(1);
    }
    println!("  [OK] {} bytes, {} LIR insts, {:.2} ms",
        result.binary_size, result.lir_count, result.compile_time_ms);
    report_encoding_gaps(&result, args);

    // Step 2: Simulate
    println!("\n── Simulate: {} ──", output);
    match qslc::sim::run_simulation_ext(&output, 10000, dump, None, isa_rev_ext(args),
                                        isa_table_v34(args)) {
        Ok(()) => {}
        Err(e) => {
            // 原缺陷: 只打印 ERROR 但退出码仍是 0 —— 脚本化调用方看到的是"成功"
            eprintln!("ERROR: {}", e);
            std::process::exit(1);
        }
    }
}

fn find_output(args: &[String]) -> String {
    for i in 0..args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    // Default: replace .qs with .qis2
    if let Some(input) = args.get(1) {
        input.replace(".qs", ".qis2")
    } else {
        "output.qis2".to_string()
    }
}

fn output_for(input: &str, args: &[String]) -> String {
    for i in 0..args.len() {
        if args[i] == "-o" && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    input.replace(".qs", ".qis2")
}

fn find_opt_level(args: &[String]) -> u8 {
    for arg in args {
        if arg.starts_with("-O") {
            return arg[2..].parse().unwrap_or(2);
        }
    }
    2
}

fn run_tests() {
    println!("{}", "=".repeat(60));
    println!("  QSL Production Compiler (Rust) — Test Suite");
    println!("{}", "=".repeat(60));

    let compiler = QSLCompiler::new(2);

    let test_programs = [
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
    ];

    let mut pass = 0;
    let mut fail = 0;

    for (name, prog) in &test_programs {
        println!("\n── {} ──", name);
        let result = compiler.compile(prog, &format!("test_{}.qis2", name));
        if result.success {
            println!("  PASS: {} bytes, {} LIR insts", result.binary_size, result.lir_count);
            pass += 1;
        } else {
            println!("  FAIL: {:?}", result.errors);
            fail += 1;
        }
    }

    println!("\n{}", "=".repeat(60));
    println!("  Results: PASS={}  FAIL={}", pass, fail);
    println!("{}", "=".repeat(60));
}

fn run_demo(args: &[String]) {
    let demo_path = "demo_prod.qs";
    let output = find_output(args);

    println!("  Writing demo: {}", demo_path);
    std::fs::write(demo_path, DEMO_QSL).expect("Failed to write demo file");

    let compiler = QSLCompiler::new(2);
    let result = compiler.compile_file(demo_path, &output);

    if result.success {
        println!("  Source:  {} lines", DEMO_QSL.lines().count());
        println!("  HIR:     {} instructions", result.hir_count);
        println!("  MIR:     {} instructions", result.mir_count);
        println!("  LIR:     {} instructions (PCU-ready)", result.lir_count);
        println!("  Binary:  {} bytes -> {}", result.binary_size, output);
        println!("  Time:    {:.2} ms", result.compile_time_ms);
        println!("  [OK] Demo compiled successfully!");
    } else {
        for err in &result.errors {
            eprintln!("  ERROR: {}", err);
        }
    }
}