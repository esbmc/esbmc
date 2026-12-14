#![feature(rustc_private)]

// Build with ESBMC_RUST_SYSROOT set, -L native=$ESBMC_RUST_SYSROOT/lib,
// and -C link-arg=-Wl,-rpath,$ESBMC_RUST_SYSROOT/lib.

extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_span;

use rustc_driver::{Callbacks, Compilation};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::DefId;
use rustc_interface::interface::Compiler;
use rustc_middle::{
    mir::*,
    ty::{self, Ty, TyCtxt},
};

struct Driver {
    result: Option<Result<Vec<Function>, String>>,
}
impl Callbacks for Driver {
    fn after_analysis(&mut self, _: &Compiler, tcx: TyCtxt<'_>) -> Compilation {
        self.result = Some(match tcx.entry_fn(()) {
            Some((id, _)) if tcx.generics_of(id).count() == 0 => lower_program(tcx, id),
            _ => Err("unsupported Rust missing or generic entry point".into()),
        });
        Compilation::Stop
    }
}
use std::{
    ffi::CStr,
    io::{self, Write},
    os::raw::{c_char, c_int},
    panic::{catch_unwind, AssertUnwindSafe},
};

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Default)]
enum Type {
    #[default]
    Unit = 0,
    Boolean = 1,
    U8 = 2,
    U16 = 3,
    U32 = 4,
    U64 = 5,
    I8 = 6,
    I16 = 7,
    I32 = 8,
    I64 = 9,
}
#[repr(u32)]
#[derive(Clone, Copy, Default)]
enum Op {
    #[default]
    Use = 0,
    Cast = 1,
    Add = 2,
    Sub = 3,
    Eq = 4,
    Ne = 5,
    Lt = 6,
    Le = 7,
    Gt = 8,
    Ge = 9,
    CheckedAdd = 10,
    CheckedSub = 11,
    Goto = 12,
    Switch = 13,
    Return = 14,
    Panic = 15,
    Assert = 16,
    Nondet = 17,
    Assume = 18,
    Mul = 19,
    Div = 20,
    Rem = 21,
    Shl = 22,
    Shr = 23,
    BitAnd = 24,
    BitOr = 25,
    BitXor = 26,
    Neg = 27,
    Not = 28,
    CheckedMul = 29,
    Call = 30,
    Ref = 31,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Slice<T> {
    data: *const T,
    size: usize,
}
impl<T> Default for Slice<T> {
    fn default() -> Self {
        Self {
            data: std::ptr::null(),
            size: 0,
        }
    }
}
impl<T> Slice<T> {
    fn from_slice(s: &[T]) -> Self {
        Self {
            data: s.as_ptr(),
            size: s.len(),
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FfiOperand {
    ty: Type,
    is_local: u32,
    value: u64,
    deref: u32,
}
#[repr(C)]
struct FfiLocal {
    ty: Type,
    references: u32,
    name: Slice<u8>,
}
#[repr(C)]
#[derive(Default)]
struct Statement {
    op: Op,
    dst_deref: u32,
    line: usize,
    dst: usize,
    overflow: usize,
    lhs: FfiOperand,
    rhs: FfiOperand,
}
#[repr(C)]
struct SwitchTarget {
    value: u64,
    target: usize,
}
#[repr(C)]
#[derive(Default)]
struct Terminator {
    op: Op,
    dst_deref: u32,
    line: usize,
    dst: usize,
    target: usize,
    otherwise: usize,
    expected: u32,
    arg: FfiOperand,
    callee: usize,
}
#[repr(C)]
struct FfiTerminator {
    op: Op,
    dst_deref: u32,
    line: usize,
    dst: usize,
    target: usize,
    otherwise: usize,
    expected: u32,
    arg: FfiOperand,
    message: Slice<u8>,
    targets: Slice<SwitchTarget>,
    args: Slice<FfiOperand>,
    callee: usize,
}
#[repr(C)]
struct FfiBlock {
    statements: Slice<Statement>,
    terminator: FfiTerminator,
}
#[repr(C)]
struct FfiFunction {
    name: Slice<u8>,
    arg_count: usize,
    locals: Slice<FfiLocal>,
    blocks: Slice<FfiBlock>,
}
#[repr(C)]
struct FfiMir {
    functions: Slice<FfiFunction>,
}
// Mirrors the static_asserts in rust_ffi.h.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<FfiOperand>() == 24 && offset_of!(FfiOperand, deref) == 16);
    assert!(offset_of!(FfiOperand, is_local) == 4 && offset_of!(FfiOperand, value) == 8);
    assert!(size_of::<FfiLocal>() == 24 && offset_of!(FfiLocal, name) == 8);
    assert!(offset_of!(FfiLocal, references) == 4);
    assert!(size_of::<Statement>() == 80 && offset_of!(Statement, dst_deref) == 4);
    assert!(offset_of!(Statement, line) == 8 && offset_of!(Statement, dst) == 16);
    assert!(offset_of!(Statement, overflow) == 24 && offset_of!(Statement, lhs) == 32);
    assert!(offset_of!(Statement, rhs) == 56);
    assert!(size_of::<SwitchTarget>() == 16 && offset_of!(SwitchTarget, target) == 8);
    assert!(size_of::<FfiTerminator>() == 128 && offset_of!(FfiTerminator, dst_deref) == 4);
    assert!(offset_of!(FfiTerminator, line) == 8 && offset_of!(FfiTerminator, dst) == 16);
    assert!(offset_of!(FfiTerminator, target) == 24);
    assert!(offset_of!(FfiTerminator, otherwise) == 32);
    assert!(offset_of!(FfiTerminator, expected) == 40);
    assert!(offset_of!(FfiTerminator, arg) == 48);
    assert!(offset_of!(FfiTerminator, message) == 72);
    assert!(offset_of!(FfiTerminator, targets) == 88);
    assert!(offset_of!(FfiTerminator, args) == 104 && offset_of!(FfiTerminator, callee) == 120);
    assert!(size_of::<FfiBlock>() == 144 && offset_of!(FfiBlock, terminator) == 16);
    assert!(size_of::<FfiFunction>() == 56 && offset_of!(FfiFunction, arg_count) == 16);
    assert!(offset_of!(FfiFunction, locals) == 24 && offset_of!(FfiFunction, blocks) == 40);
    assert!(size_of::<FfiMir>() == 16);
};
struct Local {
    ty: Type,
    references: u32,
    name: String,
}
struct Block {
    statements: Vec<Statement>,
    terminator: Terminator,
    message: String,
    targets: Vec<SwitchTarget>,
    args: Vec<FfiOperand>,
}
struct Function {
    name: String,
    arg_count: usize,
    locals: Vec<Local>,
    blocks: Vec<Block>,
}

// rustc targets the host, and CMake admits only 64-bit hosts.
const _: () = assert!(usize::BITS == 64);
fn scalar(t: Ty<'_>) -> Option<Type> {
    match t.kind() {
        ty::Bool => Some(Type::Boolean),
        ty::Uint(ty::UintTy::U8) => Some(Type::U8),
        ty::Uint(ty::UintTy::U16) => Some(Type::U16),
        ty::Uint(ty::UintTy::U32) => Some(Type::U32),
        ty::Uint(ty::UintTy::U64 | ty::UintTy::Usize) => Some(Type::U64),
        ty::Int(ty::IntTy::I8) => Some(Type::I8),
        ty::Int(ty::IntTy::I16) => Some(Type::I16),
        ty::Int(ty::IntTy::I32) => Some(Type::I32),
        ty::Int(ty::IntTy::I64 | ty::IntTy::Isize) => Some(Type::I64),
        ty::Tuple(ts) if ts.is_empty() => Some(Type::Unit),
        ty::Never => Some(Type::Unit),
        _ => None,
    }
}
// A shared or mutable borrow of a scalar, possibly nested, with its depth.
fn local_type(t: Ty<'_>) -> Option<(Type, u32)> {
    match t.kind() {
        ty::Ref(_, inner, _) => local_type(*inner).map(|(s, n)| (s, n + 1)),
        _ => scalar(t).map(|s| (s, 0)),
    }
}
struct Lower<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    locals: Vec<(usize, Option<usize>)>,
}
impl<'a, 'tcx> Lower<'a, 'tcx> {
    fn line(&self, span: rustc_span::Span) -> usize {
        self.tcx.sess.source_map().lookup_char_pos(span.source_callsite().lo()).line
    }
    fn fail<T>(&self, span: rustc_span::Span, what: &str) -> Result<T, String> {
        Err(format!(
            "unsupported Rust {} at {}",
            what,
            self.tcx.sess.source_map().span_to_diagnostic_string(span)
        ))
    }
    // Returns the local and how many times it is dereferenced.
    fn place(&self, p: Place<'tcx>) -> Result<(usize, u32), String> {
        let (id, overflow) = self.locals[p.local.as_usize()];
        match p.projection.as_slice() {
            [ProjectionElem::Field(field, _)] if overflow.is_some() && field.as_usize() == 0 => {
                Ok((id, 0))
            }
            [ProjectionElem::Field(field, _)] if overflow.is_some() && field.as_usize() == 1 => {
                Ok((overflow.unwrap(), 0))
            }
            elems
                if overflow.is_none()
                    && elems.iter().all(|e| matches!(e, ProjectionElem::Deref)) =>
            {
                Ok((id, elems.len() as u32))
            }
            _ => self.fail(self.body.local_decls[p.local].source_info.span, "place"),
        }
    }
    fn operand(&self, op: &Operand<'tcx>) -> Result<FfiOperand, String> {
        match op {
            Operand::Copy(p) | Operand::Move(p) => Ok(self.local(*p)?),
            Operand::Constant(c) => {
                let ty = scalar(c.const_.ty()).ok_or_else(|| {
                    format!(
                        "unsupported Rust constant at {}",
                        self.tcx.sess.source_map().span_to_diagnostic_string(c.span)
                    )
                })?;
                let value = if ty == Type::Unit {
                    0
                } else {
                    // Named constants such as `i8::MIN` arrive unevaluated.
                    let env = ty::TypingEnv::fully_monomorphized();
                    let v = c.const_.try_eval_scalar_int(self.tcx, env).ok_or_else(|| {
                        format!(
                            "unsupported Rust constant at {}",
                            self.tcx.sess.source_map().span_to_diagnostic_string(c.span)
                        )
                    })?;
                    v.to_bits(v.size()) as u64
                };
                Ok(FfiOperand {
                    ty,
                    value,
                    ..Default::default()
                })
            }
            _ => self.fail(self.body.span, "operand"),
        }
    }
    fn local(&self, p: Place<'tcx>) -> Result<FfiOperand, String> {
        let (id, deref) = self.place(p)?;
        Ok(FfiOperand {
            is_local: 1,
            value: id as u64,
            deref,
            ..Default::default()
        })
    }
    fn expr(&self, rv: &Rvalue<'tcx>, span: rustc_span::Span) -> Result<Statement, String> {
        let mut s = Statement::default();
        match rv {
            Rvalue::Use(o) => {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            Rvalue::Cast(CastKind::IntToInt, o, _) => {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            Rvalue::BinaryOp(op, pair) => {
                s.op = match op {
                    BinOp::Add => Op::Add,
                    BinOp::Sub => Op::Sub,
                    BinOp::Mul => Op::Mul,
                    BinOp::Div => Op::Div,
                    BinOp::Rem => Op::Rem,
                    BinOp::Shl => Op::Shl,
                    BinOp::Shr => Op::Shr,
                    BinOp::BitAnd => Op::BitAnd,
                    BinOp::BitOr => Op::BitOr,
                    BinOp::BitXor => Op::BitXor,
                    BinOp::Eq => Op::Eq,
                    BinOp::Ne => Op::Ne,
                    BinOp::Lt => Op::Lt,
                    BinOp::Le => Op::Le,
                    BinOp::Gt => Op::Gt,
                    BinOp::Ge => Op::Ge,
                    _ => return self.fail(span, "binary operation"),
                };
                s.lhs = self.operand(&pair.0)?;
                s.rhs = self.operand(&pair.1)?;
            }
            Rvalue::Ref(_, _, p) => {
                s.op = Op::Ref;
                s.lhs = self.local(*p)?;
            }
            Rvalue::UnaryOp(op, o) => {
                s.op = match op {
                    UnOp::Neg => Op::Neg,
                    UnOp::Not => Op::Not,
                    _ => return self.fail(span, "unary operation"),
                };
                s.lhs = self.operand(o)?;
            }
            _ => return self.fail(span, "expression"),
        }
        Ok(s)
    }
}
// Lowers the entry point and every crate-local function reachable from it;
// the entry point comes first.
fn lower_program(tcx: TyCtxt<'_>, entry: DefId) -> Result<Vec<Function>, String> {
    let mut ids = vec![entry];
    let mut functions = Vec::new();
    while functions.len() < ids.len() {
        let id = ids[functions.len()];
        let mut function = lower(tcx, id, &mut ids)?;
        // def_path_str omits the disambiguator of same-named nested fns.
        if functions.iter().any(|f: &Function| f.name == function.name) {
            function.name = format!("{}#{}", function.name, functions.len());
        }
        functions.push(function);
    }
    Ok(functions)
}
fn lower<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, ids: &mut Vec<DefId>) -> Result<Function, String> {
    let body = tcx.optimized_mir(def);
    let mut checked = vec![false; body.local_decls.len()];
    for bb in body.basic_blocks.iter() {
        for s in &bb.statements {
            if let StatementKind::Assign(pair) = &s.kind {
                if matches!(
                    pair.1,
                    Rvalue::BinaryOp(
                        BinOp::AddWithOverflow | BinOp::SubWithOverflow | BinOp::MulWithOverflow,
                        _
                    )
                ) && pair.0.projection.is_empty()
                {
                    checked[pair.0.local.as_usize()] = true;
                }
            }
        }
    }
    let mut locals = Vec::new();
    let mut declarations = Vec::new();
    let mut names = vec![None; body.local_decls.len()];
    for info in &body.var_debug_info {
        if let VarDebugInfoContents::Place(place) = info.value {
            if place.projection.is_empty() {
                names[place.local.as_usize()] = Some(info.name.to_string());
            }
        }
    }
    for (i, decl) in body.local_decls.iter().enumerate() {
        let (t, split) = if checked[i] {
            match decl.ty.kind() {
                ty::Tuple(ts) if ts.len() == 2 && scalar(ts[1]) == Some(Type::Boolean) => {
                    (scalar(ts[0]).map(|s| (s, 0)), true)
                }
                _ => (None, false),
            }
        } else {
            (local_type(decl.ty), false)
        };
        let (t, references) = t.ok_or_else(|| {
            format!(
                "unsupported Rust local type at {}",
                tcx.sess
                    .source_map()
                    .span_to_diagnostic_string(decl.source_info.span)
            )
        })?;
        let id = declarations.len();
        declarations.push(Local {
            ty: t,
            references,
            name: names[i].clone().unwrap_or_else(|| format!("_{i}")),
        });
        let overflow = if split {
            let n = declarations.len();
            declarations.push(Local {
                ty: Type::Boolean,
                references: 0,
                name: format!("_{i}_overflow"),
            });
            Some(n)
        } else {
            None
        };
        locals.push((id, overflow));
    }
    let ctx = Lower { tcx, body, locals };
    let mut blocks = Vec::new();
    for bb in body.basic_blocks.iter() {
        let mut stmts = Vec::new();
        for s in &bb.statements {
            let line = ctx.line(s.source_info.span);
            match &s.kind {
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop => {}
                StatementKind::Assign(pair) => {
                    let (p, rv) = &**pair;
                    if let Rvalue::BinaryOp(
                        op @ (BinOp::AddWithOverflow
                        | BinOp::SubWithOverflow
                        | BinOp::MulWithOverflow),
                        args,
                    ) = rv
                    {
                        if !p.projection.is_empty() {
                            return ctx.fail(s.source_info.span, "checked arithmetic destination");
                        }
                        let (dst, ov) = ctx.locals[p.local.as_usize()];
                        let overflow =
                            ov.ok_or_else(|| "unsupported Rust checked arithmetic".to_string())?;
                        let op = match op {
                            BinOp::AddWithOverflow => Op::CheckedAdd,
                            BinOp::SubWithOverflow => Op::CheckedSub,
                            BinOp::MulWithOverflow => Op::CheckedMul,
                            _ => unreachable!(),
                        };
                        stmts.push(Statement {
                            op,
                            dst,
                            overflow,
                            lhs: ctx.operand(&args.0)?,
                            rhs: ctx.operand(&args.1)?,
                            line,
                            dst_deref: 0,
                        });
                    } else {
                        let mut statement = ctx.expr(rv, s.source_info.span)?;
                        (statement.dst, statement.dst_deref) = ctx.place(*p)?;
                        statement.line = line;
                        stmts.push(statement);
                    }
                }
                _ => return ctx.fail(s.source_info.span, "statement"),
            }
        }
        let term = bb.terminator();
        let line = ctx.line(term.source_info.span);
        let mut t = Terminator {
            line,
            ..Default::default()
        };
        let mut message = String::new();
        let mut switch_targets = Vec::new();
        let mut call_args = Vec::new();
        match &term.kind {
            TerminatorKind::Goto { target } => {
                t.op = Op::Goto;
                t.target = target.as_usize();
            }
            TerminatorKind::Return => t.op = Op::Return,
            TerminatorKind::SwitchInt { discr, targets } => {
                t.op = Op::Switch;
                t.arg = ctx.operand(discr)?;
                t.otherwise = targets.otherwise().as_usize();
                switch_targets = targets
                    .iter()
                    .map(|(value, target)| SwitchTarget {
                        value: value as u64,
                        target: target.as_usize(),
                    })
                    .collect();
            }
            TerminatorKind::Assert {
                cond,
                expected,
                msg,
                target,
                ..
            } => {
                t.op = Op::Assert;
                t.arg = ctx.operand(cond)?;
                t.expected = u32::from(*expected);
                t.target = target.as_usize();
                message = match &**msg {
                    AssertKind::Overflow(BinOp::Add, ..) => "attempt to add with overflow",
                    AssertKind::Overflow(BinOp::Sub, ..) => "attempt to subtract with overflow",
                    AssertKind::Overflow(BinOp::Mul, ..) => "attempt to multiply with overflow",
                    AssertKind::Overflow(BinOp::Div, ..) => "attempt to divide with overflow",
                    AssertKind::Overflow(BinOp::Rem, ..) => {
                        "attempt to calculate the remainder with overflow"
                    }
                    AssertKind::Overflow(BinOp::Shl, ..) => "attempt to shift left with overflow",
                    AssertKind::Overflow(BinOp::Shr, ..) => "attempt to shift right with overflow",
                    AssertKind::OverflowNeg(..) => "attempt to negate with overflow",
                    AssertKind::DivisionByZero(..) => "attempt to divide by zero",
                    AssertKind::RemainderByZero(..) => {
                        "attempt to calculate the remainder with a divisor of zero"
                    }
                    _ => return ctx.fail(term.source_info.span, "assertion"),
                }
                .into();
            }
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                let ty::FnDef(id, _) = *func.ty(&body.local_decls, tcx).kind() else {
                    return ctx.fail(term.source_info.span, "indirect call");
                };
                let name = tcx.def_path_str(id);
                let crate_name = tcx.crate_name(id.krate);
                let krate = crate_name.as_str();
                match (krate, name.as_str(), &args[..], target) {
                    _ if id.is_local() => {
                        if tcx.def_kind(id) != DefKind::Fn || tcx.generics_of(id).count() != 0 {
                            return ctx.fail(term.source_info.span, "generic or associated call");
                        }
                        let Some(target) = target else {
                            return ctx.fail(term.source_info.span, "diverging call");
                        };
                        t.op = Op::Call;
                        (t.dst, t.dst_deref) = ctx.place(*destination)?;
                        t.target = target.as_usize();
                        t.callee = ids.iter().position(|f| *f == id).unwrap_or_else(|| {
                            ids.push(id);
                            ids.len() - 1
                        });
                        call_args = args
                            .iter()
                            .map(|a| ctx.operand(&a.node))
                            .collect::<Result<_, _>>()?;
                    }
                    ("esbmc", nondet, [], Some(target)) if nondet.starts_with("esbmc::any_") => {
                        t.op = Op::Nondet;
                        (t.dst, t.dst_deref) = ctx.place(*destination)?;
                        t.target = target.as_usize();
                    }
                    ("esbmc", "esbmc::assume", [arg], Some(target)) => {
                        t.op = Op::Assume;
                        t.arg = ctx.operand(&arg.node)?;
                        t.target = target.as_usize();
                    }
                    ("core", "core::panicking::panic", [arg], None) => {
                        let Operand::Constant(c) = &arg.node else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        let Const::Val(
                            value @ (ConstValue::Slice { .. } | ConstValue::Indirect { .. }),
                            _,
                        ) = c.const_
                        else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        let Some(bytes) = value.try_get_slice_bytes_for_diagnostics(tcx) else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        let Ok(text) = std::str::from_utf8(bytes) else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        t.op = Op::Panic;
                        message = text.into();
                    }
                    _ => return ctx.fail(term.source_info.span, "call"),
                }
            }
            _ => return ctx.fail(term.source_info.span, "terminator"),
        }
        blocks.push(Block {
            statements: stmts,
            terminator: t,
            message,
            targets: switch_targets,
            args: call_args,
        });
    }
    Ok(Function {
        name: tcx.def_path_str(def),
        arg_count: body.arg_count,
        locals: declarations,
        blocks,
    })
}

#[unsafe(no_mangle)]
unsafe extern "C" fn esbmc_rust_compile(
    source: *const c_char,
    runtime: *const c_char,
    callback: Option<unsafe extern "C" fn(*mut std::ffi::c_void, *const FfiMir)>,
    user: *mut std::ffi::c_void,
) -> c_int {
    match catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        if source.is_null() || runtime.is_null() || callback.is_none() {
            return Err("invalid Rust FFI arguments".into());
        }
        let source = unsafe { CStr::from_ptr(source) }
            .to_str()
            .map_err(|_| "invalid UTF-8 source path")?;
        let runtime = unsafe { CStr::from_ptr(runtime) }
            .to_str()
            .map_err(|_| "invalid UTF-8 runtime path")?;
        if !std::path::Path::new(runtime).is_absolute() {
            return Err("Rust runtime path must be absolute".into());
        }
        let sysroot = option_env!("ESBMC_RUST_SYSROOT")
            .ok_or("ESBMC_RUST_SYSROOT must be set at build time")?;
        let rustc_args = vec![
            "rustc".into(),
            source.into(),
            "--sysroot".into(),
            sysroot.into(),
            "--edition=2021".into(),
            "-Coverflow-checks=on".into(),
            "-Cpanic=abort".into(),
            "-Zmir-opt-level=0".into(),
            "-Zmir-enable-passes=+ReorderBasicBlocks".into(),
            "-Zallow-features=".into(),
            "--forbid=unsafe_code".into(),
            "--extern".into(),
            format!("esbmc={runtime}"),
        ];
        let mut driver = Driver { result: None };
        rustc_driver::catch_fatal_errors(|| rustc_driver::run_compiler(&rustc_args, &mut driver))
            .map_err(|_| "Rust compilation failed")?;
        let mir = driver.result.ok_or("unsupported Rust compilation")??;
        let locals: Vec<Vec<_>> = mir
            .iter()
            .map(|f| {
                f.locals
                    .iter()
                    .map(|l| FfiLocal {
                        ty: l.ty,
                        references: l.references,
                        name: Slice::from_slice(l.name.as_bytes()),
                    })
                    .collect()
            })
            .collect();
        let blocks: Vec<Vec<_>> = mir
            .iter()
            .map(|f| {
                f.blocks
                    .iter()
                    .map(|b| {
                        let t = &b.terminator;
                        FfiBlock {
                            statements: Slice::from_slice(&b.statements),
                            terminator: FfiTerminator {
                                op: t.op,
                                dst_deref: t.dst_deref,
                                line: t.line,
                                dst: t.dst,
                                target: t.target,
                                otherwise: t.otherwise,
                                expected: t.expected,
                                arg: t.arg,
                                message: Slice::from_slice(b.message.as_bytes()),
                                targets: Slice::from_slice(&b.targets),
                                args: Slice::from_slice(&b.args),
                                callee: t.callee,
                            },
                        }
                    })
                    .collect()
            })
            .collect();
        let functions: Vec<_> = mir
            .iter()
            .zip(locals.iter().zip(&blocks))
            .map(|(f, (l, b))| FfiFunction {
                name: Slice::from_slice(f.name.as_bytes()),
                arg_count: f.arg_count,
                locals: Slice::from_slice(l),
                blocks: Slice::from_slice(b),
            })
            .collect();
        let ffi = FfiMir {
            functions: Slice::from_slice(&functions),
        };
        unsafe { callback.unwrap()(user, &ffi) };
        Ok(())
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => {
            let _ = writeln!(io::stderr().lock(), "{e}");
            1
        }
        Err(_) => {
            let _ = writeln!(io::stderr().lock(), "Rust compiler panicked");
            1
        }
    }
}
