use std::fmt;
use crate::error::CompileError;

#[derive(Debug, Clone, PartialEq)]
pub enum TokenType {
    KwFn,
    KwLet,
    KwIf,
    KwElse,
    KwLoop,
    KwWhile,
    KwReturn,
    KwWave,
    KwWave2d,
    KwScalar,
    KwQubit,
    KwMem,
    KwBarrier,
    KwAsync,
    KwAwait,
    KwSpawn,
    KwRender,
    KwTex,
    KwRt,
    KwFrag,
    KwVertex,
    KwPixel,
    KwRay,
    KwSample,
    KwBlend,
    KwPresent,
    KwDispatch,
    KwDomain,
    KwFloat2,
    KwFloat3,
    KwFloat4,
    KwInt2,
    KwInt3,
    KwInt4,
    KwUint2,
    KwUint3,
    KwUint4,
    KwFloat2x2,
    KwFloat3x3,
    KwFloat4x4,
    KwTexture2D,
    KwTexture3D,
    KwTextureCube,
    KwSamplerState,
    KwRayPayload,
    KwBool,
    KwDiscard,
    Attr,
    Dot,
    Ident,
    Number,
    String,
    OpPlus,
    OpMinus,
    OpStar,
    OpSlash,
    OpEq,
    OpArrow,
    OpPipe,
    OpDot,
    OpSemi,
    OpComma,
    OpColon,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Eof,
}

impl fmt::Display for TokenType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self)
    }
}

#[derive(Debug, Clone)]
pub struct Token {
    pub typ: TokenType,
    pub value: String,
    pub line: usize,
    pub col: usize,
}

impl Token {
    pub fn new(typ: TokenType, value: String, line: usize, col: usize) -> Self {
        Token { typ, value, line, col }
    }
}

pub struct Lexer {
    source: Vec<char>,
    pos: usize,
    line: usize,
    col: usize,
    /// LEXER FAILURE CONTRACT: 词法层不是"尽力而为"层。
    /// 任何未识别字符 / 未终止字符串 / 未终止块注释都必须进入这里,
    /// 由编译驱动 (lib.rs) 转成硬失败 —— 绝不允许静默跳过。
    errors: Vec<CompileError>,
}

impl Lexer {
    pub fn new(source: &str) -> Self {
        Lexer {
            source: source.chars().collect(),
            pos: 0,
            line: 1,
            col: 1,
            errors: Vec::new(),
        }
    }

    fn peek(&self) -> char {
        if self.pos < self.source.len() {
            self.source[self.pos]
        } else {
            '\0'
        }
    }

    fn advance(&mut self) -> char {
        let ch = self.source[self.pos];
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        ch
    }

    fn skip_whitespace(&mut self) {
        while self.pos < self.source.len() && " \t\r\n".contains(self.source[self.pos]) {
            self.advance();
        }
    }

    fn skip_comment(&mut self) {
        if self.peek() == '/' {
            self.advance();
            if self.peek() == '/' {
                while self.pos < self.source.len() && self.source[self.pos] != '\n' {
                    self.advance();
                }
            } else if self.peek() == '*' {
                self.advance();
                let mut closed = false;
                while self.pos < self.source.len() {
                    if self.source[self.pos] == '*' && self.pos + 1 < self.source.len() && self.source[self.pos + 1] == '/' {
                        self.advance();
                        self.advance();
                        closed = true;
                        break;
                    }
                    self.advance();
                }
                if !closed {
                    self.errors.push(CompileError {
                        message: "unterminated block comment".to_string(),
                        line: self.line,
                        col: self.col,
                    });
                }
            }
        }
    }

    fn read_number(&mut self) -> String {
        let mut num = String::new();
        while self.pos < self.source.len() && "0123456789.".contains(self.source[self.pos]) {
            num.push(self.advance());
        }
        num
    }

    fn read_ident(&mut self) -> String {
        let mut ident = String::new();
        while self.pos < self.source.len() && (self.source[self.pos].is_alphanumeric() || self.source[self.pos] == '_') {
            ident.push(self.advance());
        }
        ident
    }

    fn read_string(&mut self) -> String {
        self.advance();
        let mut s = String::new();
        while self.pos < self.source.len() && self.source[self.pos] != '"' {
            if self.source[self.pos] == '\\' {
                self.advance();
                match self.advance() {
                    'n' => s.push('\n'),
                    't' => s.push('\t'),
                    'r' => s.push('\r'),
                    ch => s.push(ch),
                }
            } else {
                s.push(self.advance());
            }
        }
        if self.pos < self.source.len() {
            self.advance();
        } else {
            self.errors.push(CompileError {
                message: "unterminated string literal".to_string(),
                line: self.line,
                col: self.col,
            });
        }
        s
    }

    /// 取出并清空词法错误 (编译驱动在解析前调用)。
    pub fn take_errors(&mut self) -> Vec<CompileError> {
        std::mem::take(&mut self.errors)
    }

    pub fn tokenize(&mut self) -> Vec<Token> {
        let mut tokens = Vec::new();

        let keywords: std::collections::HashMap<&str, TokenType> = [
            ("fn", TokenType::KwFn),
            ("let", TokenType::KwLet),
            ("if", TokenType::KwIf),
            ("else", TokenType::KwElse),
            ("loop", TokenType::KwLoop),
    ("while", TokenType::KwWhile),
            ("return", TokenType::KwReturn),
            ("wave", TokenType::KwWave),
            ("wave2d", TokenType::KwWave2d),
            ("scalar", TokenType::KwScalar),
            ("qubit", TokenType::KwQubit),
            ("mem", TokenType::KwMem),
            ("barrier", TokenType::KwBarrier),
            ("discard", TokenType::KwDiscard),
            ("async", TokenType::KwAsync),
            ("await", TokenType::KwAwait),
            ("spawn", TokenType::KwSpawn),
            ("render", TokenType::KwRender),
            ("tex", TokenType::KwTex),
            ("rt_geo", TokenType::KwRt),
            ("frag", TokenType::KwFrag),
            ("vertex", TokenType::KwVertex),
            ("pixel", TokenType::KwPixel),
            ("ray", TokenType::KwRay),
            ("sample", TokenType::KwSample),
            ("blend", TokenType::KwBlend),
            ("present", TokenType::KwPresent),
            ("dispatch", TokenType::KwDispatch),
            ("domain", TokenType::KwDomain),
            ("float2", TokenType::KwFloat2),
            ("float3", TokenType::KwFloat3),
            ("float4", TokenType::KwFloat4),
            ("int2", TokenType::KwInt2),
            ("int3", TokenType::KwInt3),
            ("int4", TokenType::KwInt4),
            ("uint2", TokenType::KwUint2),
            ("uint3", TokenType::KwUint3),
            ("uint4", TokenType::KwUint4),
            ("float2x2", TokenType::KwFloat2x2),
            ("float3x3", TokenType::KwFloat3x3),
            ("float4x4", TokenType::KwFloat4x4),
            ("Texture2D", TokenType::KwTexture2D),
            ("Texture3D", TokenType::KwTexture3D),
            ("TextureCube", TokenType::KwTextureCube),
            ("SamplerState", TokenType::KwSamplerState),
            ("RayPayload", TokenType::KwRayPayload),
            ("bool", TokenType::KwBool),
        ]
        .iter()
        .cloned()
        .collect();

        while self.pos < self.source.len() {
            self.skip_whitespace();
            if self.pos >= self.source.len() {
                break;
            }

            let ch = self.peek();
            if ch == '/' {
                let saved_pos = self.pos;
                let saved_line = self.line;
                let saved_col = self.col;
                self.skip_comment();
                if self.pos == saved_pos + 1 && self.peek() != '/' && self.peek() != '*' {
                    self.pos = saved_pos;
                    self.line = saved_line;
                    self.col = saved_col;
                    tokens.push(Token::new(TokenType::OpSlash, "/".to_string(), self.line, self.col));
                    self.advance();
                }
                continue;
            }

            if ch == '@' {
                let line = self.line;
                let col = self.col;
                self.advance();
                let ident = self.read_ident();
                tokens.push(Token::new(TokenType::Attr, ident, line, col));
                continue;
            }

            if ch.is_alphabetic() || ch == '_' {
                let ident = self.read_ident();
                let line = self.line;
                let col = self.col - ident.len();
                let typ = keywords.get(ident.as_str()).cloned().unwrap_or(TokenType::Ident);
                tokens.push(Token::new(typ, ident, line, col));
                continue;
            }

            if ch.is_ascii_digit() || (ch == '.' && self.pos + 1 < self.source.len() && self.source[self.pos + 1].is_ascii_digit()) {
                let num = self.read_number();
                let line = self.line;
                let col = self.col - num.len();
                tokens.push(Token::new(TokenType::Number, num, line, col));
                continue;
            }

            if ch == '"' {
                let s = self.read_string();
                tokens.push(Token::new(TokenType::String, s, self.line, self.col));
                continue;
            }

            let line = self.line;
            let col = self.col;

            if ch == '-' && self.pos + 1 < self.source.len() && self.source[self.pos + 1] == '>' {
                self.advance();
                self.advance();
                tokens.push(Token::new(TokenType::OpArrow, "->".to_string(), line, col));
            } else if ch == '|' && self.pos + 1 < self.source.len() && self.source[self.pos + 1] == '>' {
                self.advance();
                self.advance();
                tokens.push(Token::new(TokenType::OpPipe, "|>".to_string(), line, col));
            } else {
                match ch {
                    '+' => { self.advance(); tokens.push(Token::new(TokenType::OpPlus, "+".to_string(), line, col)); }
                    '-' => { self.advance(); tokens.push(Token::new(TokenType::OpMinus, "-".to_string(), line, col)); }
                    '*' => { self.advance(); tokens.push(Token::new(TokenType::OpStar, "*".to_string(), line, col)); }
                    '/' => { self.advance(); tokens.push(Token::new(TokenType::OpSlash, "/".to_string(), line, col)); }
                    '=' => { self.advance(); tokens.push(Token::new(TokenType::OpEq, "=".to_string(), line, col)); }
                    ';' => { self.advance(); tokens.push(Token::new(TokenType::OpSemi, ";".to_string(), line, col)); }
                    ',' => { self.advance(); tokens.push(Token::new(TokenType::OpComma, ",".to_string(), line, col)); }
                    ':' => { self.advance(); tokens.push(Token::new(TokenType::OpColon, ":".to_string(), line, col)); }
                    '.' => { self.advance(); tokens.push(Token::new(TokenType::Dot, ".".to_string(), line, col)); }
                    '(' => { self.advance(); tokens.push(Token::new(TokenType::LParen, "(".to_string(), line, col)); }
                    ')' => { self.advance(); tokens.push(Token::new(TokenType::RParen, ")".to_string(), line, col)); }
                    '{' => { self.advance(); tokens.push(Token::new(TokenType::LBrace, "{".to_string(), line, col)); }
                    '}' => { self.advance(); tokens.push(Token::new(TokenType::RBrace, "}".to_string(), line, col)); }
                    '[' => { self.advance(); tokens.push(Token::new(TokenType::LBracket, "[".to_string(), line, col)); }
                    ']' => { self.advance(); tokens.push(Token::new(TokenType::RBracket, "]".to_string(), line, col)); }
                    _ => {
                        // 原缺陷 (D7): 这里只是 self.advance() —— 非法字符被静默吞掉,
                        // 于是 "含 @ # $ ? 的程序" 与干净程序产出逐字节相同的二进制。
                        let bad = self.advance();
                        self.errors.push(CompileError {
                            message: format!(
                                "unexpected character '{}' (U+{:04X})",
                                bad, bad as u32
                            ),
                            line,
                            col,
                        });
                    }
                }
            }
        }

        tokens.push(Token::new(TokenType::Eof, String::new(), self.line, self.col));
        tokens
    }
}
