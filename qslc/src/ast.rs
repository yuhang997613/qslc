use crate::token::{Token, TokenType};
use crate::error::CompileError;

#[derive(Debug, Clone, PartialEq)]
pub enum TypeHint {
    Wave,
    Wave2d,
    Scalar,
    Qubit,
    Mem,
    Void,
    Tex2d,
    Texture,
    Ray,
    RenderTarget,
    Pixel,
    Float2,
    Float3,
    Float4,
    Int2,
    Int3,
    Int4,
    Uint2,
    Uint3,
    Uint4,
    Float2x2,
    Float3x3,
    Float4x4,
    Texture2d,
    Texture3d,
    TextureCube,
    SamplerState,
    RayPayload,
    Bool,
    I32,
    F32,
    F64,
    Expert,
    Tunnel,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Pixel,
    Compute,
    Raygen,
    Closesthit,
    Miss,
    Anyhit,
    Intersection,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BuiltinSemantic {
    Position,
    VertexIndex,
    InstanceIndex,
    Uv,
    Normal,
    FrontFacing,
    RayOrigin,
    RayDir,
    RayTmin,
    RayTmax,
    PrimitiveId,
    DispatchThreadId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Attr {
    Stage(ShaderStage),
    Builtin(BuiltinSemantic),
}

#[derive(Debug, Clone)]
pub enum Expr {
    NumLit { value: f64, line: usize },
    StrLit { value: String, line: usize },
    Ident { name: String, line: usize },
    BinaryOp { op: String, left: Box<Expr>, right: Box<Expr>, line: usize },
    Call { func: String, args: Vec<Expr>, line: usize },
    PipeOp { left: Box<Expr>, right: Box<Expr>, line: usize },
    Index { base: Box<Expr>, index: Box<Expr>, line: usize },
    VecConstruct(Vec<Expr>, usize),
    VecSwizzle(Box<Expr>, Vec<u8>),
    MatMul(Box<Expr>, Box<Expr>),
    Sample(Box<Expr>, Box<Expr>, Vec<Expr>),
    TexLoad(Box<Expr>, Vec<Expr>),
    Dot(Box<Expr>, Box<Expr>),
    Cross(Box<Expr>, Box<Expr>),
    Normalize(Box<Expr>),
    Length(Box<Expr>),
    Lerp(Box<Expr>, Box<Expr>, Box<Expr>),
    Saturate(Box<Expr>),
    Clamp(Box<Expr>, Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Discard(usize),
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let { name: String, type_hint: Option<TypeHint>, init: Option<Expr>, attrs: Vec<Attr>, line: usize },
    Assign { lhs: Box<Expr>, rhs: Box<Expr>, line: usize },
    ExprStmt { expr: Expr, line: usize },
    Return { expr: Option<Expr>, line: usize },
    If { cond: Box<Expr>, then_body: Vec<Stmt>, else_body: Vec<Stmt>, line: usize },
    Loop { body: Vec<Stmt>, count: Option<Expr>, line: usize },
    While { cond: Box<Expr>, body: Vec<Stmt>, line: usize },
    Barrier { line: usize },
    Discard { line: usize },
}

#[derive(Debug, Clone)]
pub struct FnParam {
    pub name: String,
    pub type_hint: Option<TypeHint>,
    pub attrs: Vec<Attr>,
}

#[derive(Debug, Clone)]
pub struct FnDef {
    pub name: String,
    pub attrs: Vec<Attr>,
    pub params: Vec<FnParam>,
    pub ret_type: Option<TypeHint>,
    pub body: Vec<Stmt>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct Program {
    pub functions: Vec<FnDef>,
    pub main: Vec<Stmt>,
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Parser { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        if self.pos < self.tokens.len() {
            &self.tokens[self.pos]
        } else {
            &EMPTY_TOKEN
        }
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.pos];
        self.pos += 1;
        tok
    }

    fn expect(&mut self, typ: TokenType) -> Result<&Token, CompileError> {
        let tok = self.peek();
        if tok.typ == typ {
            Ok(self.advance())
        } else {
            Err(CompileError {
                message: format!("Expected {:?}, got {:?}", typ, tok.typ),
                line: tok.line,
                col: tok.col,
            })
        }
    }

    fn matches(&self, typ: TokenType) -> bool {
        self.peek().typ == typ
    }

    fn parse_type(&self, tok: &Token) -> Option<TypeHint> {
        match tok.typ {
            TokenType::KwWave => Some(TypeHint::Wave),
            TokenType::KwWave2d => Some(TypeHint::Wave2d),
            TokenType::KwScalar => Some(TypeHint::Scalar),
            TokenType::KwQubit => Some(TypeHint::Qubit),
            TokenType::KwMem => Some(TypeHint::Mem),
            TokenType::KwTex => Some(TypeHint::Texture),
            TokenType::KwPixel => Some(TypeHint::Pixel),
            TokenType::KwRay => Some(TypeHint::Ray),
            TokenType::KwRender => Some(TypeHint::RenderTarget),
            TokenType::KwFloat2 => Some(TypeHint::Float2),
            TokenType::KwFloat3 => Some(TypeHint::Float3),
            TokenType::KwFloat4 => Some(TypeHint::Float4),
            TokenType::KwInt2 => Some(TypeHint::Int2),
            TokenType::KwInt3 => Some(TypeHint::Int3),
            TokenType::KwInt4 => Some(TypeHint::Int4),
            TokenType::KwUint2 => Some(TypeHint::Uint2),
            TokenType::KwUint3 => Some(TypeHint::Uint3),
            TokenType::KwUint4 => Some(TypeHint::Uint4),
            TokenType::KwFloat2x2 => Some(TypeHint::Float2x2),
            TokenType::KwFloat3x3 => Some(TypeHint::Float3x3),
            TokenType::KwFloat4x4 => Some(TypeHint::Float4x4),
            TokenType::KwTexture2D => Some(TypeHint::Texture2d),
            TokenType::KwTexture3D => Some(TypeHint::Texture3d),
            TokenType::KwTextureCube => Some(TypeHint::TextureCube),
            TokenType::KwSamplerState => Some(TypeHint::SamplerState),
            TokenType::KwRayPayload => Some(TypeHint::RayPayload),
            TokenType::KwBool => Some(TypeHint::Bool),
            _ => None,
        }
    }

    fn swizzle_component(ch: char) -> Option<u8> {
        match ch {
            'x' | 'r' | 's' => Some(0),
            'y' | 'g' | 't' => Some(1),
            'z' | 'b' | 'p' => Some(2),
            'w' | 'a' | 'q' => Some(3),
            _ => None,
        }
    }

    fn parse_builtin_semantic(&mut self) -> Result<BuiltinSemantic, CompileError> {
        let tok = self.peek().clone();
        let name = if tok.typ == TokenType::Ident {
            tok.value.clone()
        } else {
            return Err(CompileError {
                message: format!("Expected builtin semantic name, got {:?}", tok.value),
                line: tok.line,
                col: tok.col,
            });
        };
        let sem = match name.as_str() {
            "position" => BuiltinSemantic::Position,
            "vertex_index" => BuiltinSemantic::VertexIndex,
            "instance_index" => BuiltinSemantic::InstanceIndex,
            "uv" => BuiltinSemantic::Uv,
            "normal" => BuiltinSemantic::Normal,
            "front_facing" => BuiltinSemantic::FrontFacing,
            "ray_origin" => BuiltinSemantic::RayOrigin,
            "ray_dir" => BuiltinSemantic::RayDir,
            "ray_tmin" => BuiltinSemantic::RayTmin,
            "ray_tmax" => BuiltinSemantic::RayTmax,
            "primitive_id" => BuiltinSemantic::PrimitiveId,
            "dispatch_thread_id" => BuiltinSemantic::DispatchThreadId,
            _ => return Err(CompileError {
                message: format!("Unknown builtin semantic: {:?}", name),
                line: tok.line,
                col: tok.col,
            }),
        };
        self.advance();
        Ok(sem)
    }

    #[allow(dead_code)]
    fn parse_shader_stage(tok: &Token) -> Option<ShaderStage> {
        match tok.typ {
            TokenType::KwVertex => Some(ShaderStage::Vertex),
            TokenType::KwPixel => Some(ShaderStage::Fragment),
            _ => None,
        }
    }

    /// 属性名白名单校验 (供编译驱动在解析前做硬校验)。
    /// 原缺陷: parse_attributes 只认 builtin 与下表, 其余属性名被静默丢弃。
    pub fn is_known_attribute(val: &str) -> bool {
        val == "builtin" || Self::attr_val_to_stage(val).is_some()
    }

    fn attr_val_to_stage(val: &str) -> Option<ShaderStage> {
        match val {
            "vertex" => Some(ShaderStage::Vertex),
            "fragment" | "pixel" => Some(ShaderStage::Fragment),
            "compute" => Some(ShaderStage::Compute),
            "raygen" => Some(ShaderStage::Raygen),
            "closesthit" => Some(ShaderStage::Closesthit),
            "miss" => Some(ShaderStage::Miss),
            "anyhit" => Some(ShaderStage::Anyhit),
            "intersection" => Some(ShaderStage::Intersection),
            _ => None,
        }
    }

    /// GOLDEN ALIGN (attribute failure contract): 属性解析返回 Result。
    /// 原缺陷有两处静默: (1) if let Ok(sem) —— @builtin(...) 语义参数写错时属性被直接丢弃;
    /// (2) let _ = self.expect(RParen) —— 右括号不匹配也照样通过。
    fn parse_attributes(&mut self) -> Result<Vec<Attr>, CompileError> {
        let mut attrs = Vec::new();
        while self.matches(TokenType::Attr) {
            let attr_tok = self.advance().clone();
            let attr_val = attr_tok.value.clone();
            if attr_val == "builtin" {
                if self.matches(TokenType::LParen) {
                    self.advance();
                    let sem = self.parse_builtin_semantic().map_err(|e| CompileError {
                        message: format!("malformed @builtin(...) semantic: {}", e.message),
                        line: attr_tok.line,
                        col: attr_tok.col,
                    })?;
                    attrs.push(Attr::Builtin(sem));
                    self.expect(TokenType::RParen)?;
                } else {
                    return Err(CompileError {
                        message: "@builtin requires an argument list, e.g. @builtin(position)".to_string(),
                        line: attr_tok.line,
                        col: attr_tok.col,
                    });
                }
            } else if let Some(stage) = Self::attr_val_to_stage(&attr_val) {
                attrs.push(Attr::Stage(stage));
            }
        }
        Ok(attrs)
    }

    fn parse_vec_construct_args(&mut self) -> Result<Vec<Expr>, CompileError> {
        self.expect(TokenType::LParen)?;
        let mut args = Vec::new();
        if !self.matches(TokenType::RParen) {
            args.push(self.parse_expr(0)?);
            while self.matches(TokenType::OpComma) {
                self.advance();
                args.push(self.parse_expr(0)?);
            }
        }
        self.expect(TokenType::RParen)?;
        Ok(args)
    }

    fn parse_postfix(&mut self, mut expr: Expr) -> Result<Expr, CompileError> {
        loop {
            if self.matches(TokenType::Dot) {
                let dot_tok = self.advance().clone();
                let ident_tok = self.peek().clone();
                if ident_tok.typ == TokenType::Ident {
                    let ident = self.advance().value.clone();
                    let mut swizzle = Vec::new();
                    let mut is_swizzle = true;
                    for ch in ident.chars() {
                        match Self::swizzle_component(ch) {
                            Some(c) => swizzle.push(c),
                            None => { is_swizzle = false; break; }
                        }
                    }
                    if is_swizzle && !swizzle.is_empty() && swizzle.len() <= 4 {
                        expr = Expr::VecSwizzle(Box::new(expr), swizzle);
                    } else {
                        if self.matches(TokenType::LParen) {
                            self.advance();
                            let mut args = Vec::new();
                            if !self.matches(TokenType::RParen) {
                                args.push(self.parse_expr(0)?);
                                while self.matches(TokenType::OpComma) {
                                    self.advance();
                                    args.push(self.parse_expr(0)?);
                                }
                            }
                            self.expect(TokenType::RParen)?;
                            if ident == "Sample" {
                                let sampler = if args.len() >= 1 { args.remove(0) } else { Expr::Ident { name: String::new(), line: dot_tok.line } };
                                expr = Expr::Sample(Box::new(expr), Box::new(sampler), args);
                            } else if ident == "Load" {
                                expr = Expr::TexLoad(Box::new(expr), args);
                            } else {
                                expr = Expr::Call { func: ident, args: { let mut v = vec![expr]; v.extend(args); v }, line: dot_tok.line };
                            }
                        } else {
                            expr = Expr::Ident { name: format!("{}.{}", match &expr { Expr::Ident { name, .. } => name.clone(), _ => String::new() }, ident), line: dot_tok.line };
                        }
                    }
                } else {
                    break;
                }
            } else if self.matches(TokenType::LParen) {
                let line = self.peek().line;
                let func = match &expr {
                    Expr::Ident { name, .. } => name.clone(),
                    // 原缺陷: 非标识符调用目标 (例如 (a + b)(c)) 静默变成空函数名,
                    // 后续按"未知函数"的名义继续走下去。
                    _ => {
                        return Err(CompileError {
                            message: "call target must be an identifier".to_string(),
                            line,
                            col: 0,
                        })
                    }
                };
                self.advance();
                let mut args = Vec::new();
                if !self.matches(TokenType::RParen) {
                    args.push(self.parse_expr(0)?);
                    while self.matches(TokenType::OpComma) {
                        self.advance();
                        args.push(self.parse_expr(0)?);
                    }
                }
                self.expect(TokenType::RParen)?;

                let vec_size = match func.as_str() {
                    "float2" => 2, "float3" => 3, "float4" => 4,
                    "int2" => 2, "int3" => 3, "int4" => 4,
                    "uint2" => 2, "uint3" => 3, "uint4" => 4,
                    _ => 0,
                };
                if vec_size > 0 {
                    expr = Expr::VecConstruct(args, vec_size);
                } else {
                    match func.as_str() {
                        "dot" if args.len() >= 2 => {
                            expr = Expr::Dot(Box::new(args[0].clone()), Box::new(args[1].clone()));
                        }
                        "cross" if args.len() >= 2 => {
                            expr = Expr::Cross(Box::new(args[0].clone()), Box::new(args[1].clone()));
                        }
                        "normalize" if args.len() >= 1 => {
                            expr = Expr::Normalize(Box::new(args[0].clone()));
                        }
                        "length" if args.len() >= 1 => {
                            expr = Expr::Length(Box::new(args[0].clone()));
                        }
                        "lerp" if args.len() >= 3 => {
                            expr = Expr::Lerp(Box::new(args[0].clone()), Box::new(args[1].clone()), Box::new(args[2].clone()));
                        }
                        "saturate" if args.len() >= 1 => {
                            expr = Expr::Saturate(Box::new(args[0].clone()));
                        }
                        "clamp" if args.len() >= 3 => {
                            expr = Expr::Clamp(Box::new(args[0].clone()), Box::new(args[1].clone()), Box::new(args[2].clone()));
                        }
                        "mul" if args.len() >= 2 => {
                            expr = Expr::Mul(Box::new(args[0].clone()), Box::new(args[1].clone()));
                        }
                        "tex2D" if args.len() >= 2 => {
                            expr = Expr::Sample(Box::new(args[0].clone()), Box::new(Expr::Ident { name: "default_sampler".to_string(), line }), args[1..].to_vec());
                        }
                        "Discard" | "discard" => {
                            expr = Expr::Discard(line);
                        }
                        _ => {
                            expr = Expr::Call { func, args, line };
                        }
                    }
                }
            } else {
                break;
            }
        }
        Ok(expr)
    }

    pub fn parse_expr(&mut self, prec: i32) -> Result<Expr, CompileError> {
        let mut left = self.parse_primary()?;
        left = self.parse_postfix(left)?;
        loop {
            let tok = self.peek().clone();
            match tok.typ {
                TokenType::OpPlus if prec <= 1 => {
                    self.advance();
                    let mut right = self.parse_expr(1)?;
                    right = self.parse_postfix(right)?;
                    left = Expr::BinaryOp { op: "+".to_string(), left: Box::new(left), right: Box::new(right), line: tok.line };
                }
                TokenType::OpMinus if prec <= 1 => {
                    self.advance();
                    let mut right = self.parse_expr(1)?;
                    right = self.parse_postfix(right)?;
                    left = Expr::BinaryOp { op: "-".to_string(), left: Box::new(left), right: Box::new(right), line: tok.line };
                }
                TokenType::OpStar if prec <= 2 => {
                    self.advance();
                    let mut right = self.parse_expr(2)?;
                    right = self.parse_postfix(right)?;
                    left = Expr::BinaryOp { op: "*".to_string(), left: Box::new(left), right: Box::new(right), line: tok.line };
                }
                TokenType::OpSlash if prec <= 2 => {
                    self.advance();
                    let mut right = self.parse_expr(2)?;
                    right = self.parse_postfix(right)?;
                    left = Expr::BinaryOp { op: "/".to_string(), left: Box::new(left), right: Box::new(right), line: tok.line };
                }
                TokenType::OpEq if prec <= 0 => {
                    self.advance();
                    let rhs = self.parse_expr(0)?;
                    left = Expr::BinaryOp { op: "=".to_string(), left: Box::new(left), right: Box::new(rhs), line: tok.line };
                }
                TokenType::LParen => {
                    self.advance();
                    let mut args = Vec::new();
                    if !self.matches(TokenType::RParen) {
                        args.push(self.parse_expr(0)?);
                        while self.matches(TokenType::OpComma) {
                            self.advance();
                            args.push(self.parse_expr(0)?);
                        }
                    }
                    self.expect(TokenType::RParen)?;
                    let func = match &left {
                        Expr::Ident { name, .. } => name.clone(),
                        _ => {
                            return Err(CompileError {
                                message: "Function call requires an identifier as callee".to_string(),
                                line: tok.line,
                                col: tok.col,
                            });
                        }
                    };
                    left = Expr::Call { func, args, line: tok.line };
                }
                TokenType::OpPipe => {
                    self.advance();
                    let right_primary = self.parse_primary()?;
                    if self.matches(TokenType::LParen) {
                        self.advance();
                        let mut args = Vec::new();
                        if !self.matches(TokenType::RParen) {
                            args.push(self.parse_expr(0)?);
                            while self.matches(TokenType::OpComma) {
                                self.advance();
                                args.push(self.parse_expr(0)?);
                            }
                        }
                        self.expect(TokenType::RParen)?;
                        let func = match &right_primary {
                            Expr::Ident { name, .. } => name.clone(),
                            _ => {
                                return Err(CompileError {
                                    message: "Function call after |> requires an identifier".to_string(),
                                    line: tok.line,
                                    col: tok.col,
                                });
                            }
                        };
                        let right = Expr::Call { func, args, line: tok.line };
                        left = Expr::PipeOp { left: Box::new(left), right: Box::new(right), line: tok.line };
                    } else {
                        return Err(CompileError {
                            message: "Expected function call after |>".to_string(),
                            line: tok.line,
                            col: tok.col,
                        });
                    }
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        let tok = self.peek().clone();
        match tok.typ {
            TokenType::Number => {
                self.advance();
                let val: f64 = tok.value.parse().unwrap_or(0.0);
                Ok(Expr::NumLit { value: val, line: tok.line })
            }
            TokenType::String => {
                self.advance();
                Ok(Expr::StrLit { value: tok.value.clone(), line: tok.line })
            }
            TokenType::Ident => {
                self.advance();
                Ok(Expr::Ident { name: tok.value.clone(), line: tok.line })
            }
            TokenType::KwDiscard => {
                self.advance();
                Ok(Expr::Discard(tok.line))
            }
            TokenType::LParen => {
                self.advance();
                let expr = self.parse_expr(0)?;
                self.expect(TokenType::RParen)?;
                Ok(expr)
            }
            TokenType::KwFloat2 | TokenType::KwFloat3 | TokenType::KwFloat4 |
            TokenType::KwInt2 | TokenType::KwInt3 | TokenType::KwInt4 |
            TokenType::KwUint2 | TokenType::KwUint3 | TokenType::KwUint4 |
            TokenType::KwFloat2x2 | TokenType::KwFloat3x3 | TokenType::KwFloat4x4 => {
                let type_tok = self.advance().clone();
                let args = self.parse_vec_construct_args()?;
                let size = match type_tok.typ {
                    TokenType::KwFloat2 | TokenType::KwInt2 | TokenType::KwUint2 | TokenType::KwFloat2x2 => 2,
                    TokenType::KwFloat3 | TokenType::KwInt3 | TokenType::KwUint3 | TokenType::KwFloat3x3 => 3,
                    TokenType::KwFloat4 | TokenType::KwInt4 | TokenType::KwUint4 | TokenType::KwFloat4x4 => 4,
                    _ => 0,
                };
                Ok(Expr::VecConstruct(args, size))
            }
            _ => Err(CompileError {
                message: format!("Unexpected token {:?} in expression", tok.typ),
                line: tok.line,
                col: tok.col,
            }),
        }
    }

    pub fn parse_stmt(&mut self) -> Result<Stmt, CompileError> {
        let attr_tok = if self.matches(TokenType::Attr) {
            Some(self.peek().clone())
        } else {
            None
        };
        let attrs = if attr_tok.is_some() {
            self.parse_attributes()?
        } else {
            Vec::new()
        };

        let tok = self.peek().clone();

        // GOLDEN ALIGN (parser failure contract): 原缺陷是把属性收集起来之后,
        // 只有 let 语句真的用它; 挂在别的语句上的属性被静默丢弃,
        // 于是 "@" 写错地方 + 后续语句照常编译出逐字节相同的二进制。
        if !attrs.is_empty() && tok.typ != TokenType::KwLet {
            let at = attr_tok.clone().unwrap_or_else(|| tok.clone());
            return Err(CompileError {
                message: format!(
                    "attribute is only supported on 'let' declarations, not on '{:?}' statements",
                    tok.typ
                ),
                line: at.line,
                col: at.col,
            });
        }

        match tok.typ {
            TokenType::KwLet => {
                self.advance();
                let name_tok = self.expect(TokenType::Ident)?.clone();
                let name = name_tok.value.clone();
                let mut type_hint = None;
                if self.matches(TokenType::OpColon) {
                    self.advance();
                    let type_tok = self.advance().clone();
                    type_hint = self.parse_type(&type_tok);
                }
                let mut init = None;
                if self.matches(TokenType::OpEq) {
                    self.advance();
                    init = Some(self.parse_expr(0)?);
                }
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::Let { name, type_hint, init, attrs, line: tok.line })
            }
            TokenType::KwIf => {
                self.advance();
                let cond = self.parse_expr(0)?;
                self.expect(TokenType::LBrace)?;
                let mut then_body = Vec::new();
                while !self.matches(TokenType::RBrace) {
                    then_body.push(self.parse_stmt()?);
                }
                self.expect(TokenType::RBrace)?;
                let mut else_body = Vec::new();
                if self.matches(TokenType::KwElse) {
                    self.advance();
                    self.expect(TokenType::LBrace)?;
                    while !self.matches(TokenType::RBrace) {
                        else_body.push(self.parse_stmt()?);
                    }
                    self.expect(TokenType::RBrace)?;
                }
                Ok(Stmt::If { cond: Box::new(cond), then_body, else_body, line: tok.line })
            }
            TokenType::KwLoop => {
                self.advance();
                self.expect(TokenType::LBrace)?;
                let mut body = Vec::new();
                while !self.matches(TokenType::RBrace) {
                    body.push(self.parse_stmt()?);
                }
                self.expect(TokenType::RBrace)?;
                Ok(Stmt::Loop { body, count: None, line: tok.line })
            }
            TokenType::KwWhile => {
                // E8: 有界迭代。条件为"非零即真"; then 路径即 fallthrough (与 if 一致),
                // 所以降级时 else 标签 = 循环出口。
                self.advance();
                self.expect(TokenType::LParen)?;
                let cond = self.parse_expr(0)?;
                self.expect(TokenType::RParen)?;
                self.expect(TokenType::LBrace)?;
                let mut body = Vec::new();
                while !self.matches(TokenType::RBrace) {
                    body.push(self.parse_stmt()?);
                }
                self.expect(TokenType::RBrace)?;
                Ok(Stmt::While { cond: Box::new(cond), body, line: tok.line })
            }
            TokenType::KwReturn => {
                self.advance();
                let expr = if !self.matches(TokenType::OpSemi) {
                    Some(self.parse_expr(0)?)
                } else {
                    None
                };
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::Return { expr, line: tok.line })
            }
            TokenType::KwBarrier => {
                self.advance();
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::Barrier { line: tok.line })
            }
            TokenType::KwDiscard => {
                self.advance();
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::Discard { line: tok.line })
            }
            TokenType::Ident | TokenType::Attr => {
                if self.matches(TokenType::Attr) {
                    let _ = self.advance();
                    if self.matches(TokenType::KwLet) {
                        return self.parse_stmt();
                    }
                }
                let expr = self.parse_expr(0)?;
                if let Expr::Discard(line) = expr {
                    self.expect(TokenType::OpSemi)?;
                    return Ok(Stmt::Discard { line });
                }
                if let Expr::BinaryOp { op, left, right, line } = &expr {
                    if op == "=" {
                        self.expect(TokenType::OpSemi)?;
                        return Ok(Stmt::Assign { lhs: left.clone(), rhs: right.clone(), line: *line });
                    }
                }
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::ExprStmt { expr, line: tok.line })
            }
            _ => {
                let expr = self.parse_expr(0)?;
                self.expect(TokenType::OpSemi)?;
                Ok(Stmt::ExprStmt { expr, line: tok.line })
            }
        }
    }

    fn parse_param(&mut self) -> Result<FnParam, CompileError> {
        let attrs = if self.matches(TokenType::Attr) {
            self.parse_attributes()?
        } else {
            Vec::new()
        };
        let pname = self.expect(TokenType::Ident)?.value.clone();
        let mut ptype = None;
        if self.matches(TokenType::OpColon) {
            self.advance();
            let type_tok = self.advance().clone();
            ptype = self.parse_type(&type_tok);
        }
        Ok(FnParam { name: pname, type_hint: ptype, attrs })
    }

    pub fn parse_function(&mut self) -> Result<FnDef, CompileError> {
        let attrs = if self.matches(TokenType::Attr) {
            self.parse_attributes()?
        } else {
            Vec::new()
        };
        let fn_tok = self.expect(TokenType::KwFn)?.clone();
        let name_tok = self.expect(TokenType::Ident)?.clone();
        let name = name_tok.value.clone();
        self.expect(TokenType::LParen)?;
        let mut params = Vec::new();
        if !self.matches(TokenType::RParen) {
            params.push(self.parse_param()?);
            while self.matches(TokenType::OpComma) {
                self.advance();
                params.push(self.parse_param()?);
            }
        }
        self.expect(TokenType::RParen)?;
        let mut ret_type = None;
        if self.matches(TokenType::OpArrow) {
            self.advance();
            let type_tok = self.advance().clone();
            ret_type = self.parse_type(&type_tok);
        }
        self.expect(TokenType::LBrace)?;
        let mut body = Vec::new();
        while !self.matches(TokenType::RBrace) {
            body.push(self.parse_stmt()?);
        }
        self.expect(TokenType::RBrace)?;
        Ok(FnDef { name, attrs, params: params, ret_type, body, line: fn_tok.line })
    }

    pub fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut functions = Vec::new();
        let mut main = Vec::new();
        while self.peek().typ != TokenType::Eof {
            if self.peek().typ == TokenType::KwFn ||
               (self.peek().typ == TokenType::Attr && self.lookahead_is_fn()) {
                functions.push(self.parse_function()?);
            } else {
                main.push(self.parse_stmt()?);
            }
        }
        Ok(Program { functions, main })
    }

    fn lookahead_is_fn(&self) -> bool {
        let mut p = self.pos;
        while p < self.tokens.len() && self.tokens[p].typ == TokenType::Attr {
            p += 1;
        }
        p < self.tokens.len() && self.tokens[p].typ == TokenType::KwFn
    }
}

static EMPTY_TOKEN: Token = Token {
    typ: TokenType::Eof,
    value: String::new(),
    line: 0,
    col: 0,
};
