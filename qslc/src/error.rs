use std::fmt;

#[derive(Debug, Clone)]
pub struct CompileError {
    pub message: String,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at line {}, col {}", self.message, self.line, self.col)
    }
}

#[derive(Debug)]
pub struct CompileResult {
    pub success: bool,
    pub errors: Vec<CompileError>,
    pub binary: Vec<u8>,
    pub binary_size: usize,
    pub compile_time_ms: f64,
    pub hir_count: usize,
    pub mir_count: usize,
    pub lir_count: usize,
    /// GOLDEN ALIGN (encoding-gap contract): 无 QIS2 指令编码、被降级为 NOP 的用户可见运算
    /// (运算名, 源行)。这些运算的结果**没有被计算**, 但编译仍然成功。
    pub encoding_gaps: Vec<(String, usize)>,
}

impl CompileResult {
    pub fn new() -> Self {
        CompileResult {
            success: false,
            errors: Vec::new(),
            binary: Vec::new(),
            binary_size: 0,
            compile_time_ms: 0.0,
            hir_count: 0,
            mir_count: 0,
            lir_count: 0,
            encoding_gaps: Vec::new(),
        }
    }
}