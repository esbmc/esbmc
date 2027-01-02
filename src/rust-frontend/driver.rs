#![feature(rustc_private)]

// Build with ESBMC_RUST_RUNTIME set to the path of libesbmc.rlib. Running it
// needs the toolchain's lib directory on the library path.

extern crate rustc_abi;
extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_span;

use rustc_driver::{Callbacks, Compilation};
use rustc_hir::def::DefKind;
use rustc_hir::def_id::{DefId, LocalDefId, LOCAL_CRATE};
use rustc_hir::intravisit::{self, Visitor};
use rustc_hir::LangItem;
use rustc_interface::interface::Compiler;
use rustc_middle::{
    middle::codegen_fn_attrs::CodegenFnAttrFlags,
    mir::*,
    ty::{self, adjustment, Ty, TyCtxt},
};

struct Driver {
    result: Option<Result<(Vec<Function>, Vec<TypeInfo>), String>>,
    // Whether the crate has `unsafe` code.
    crate_unsafe: bool,
}
impl Callbacks for Driver {
    fn after_analysis(&mut self, _: &Compiler, tcx: TyCtxt<'_>) -> Compilation {
        self.crate_unsafe = crate_unsafe(tcx);
        if let Some(at) = own_global_allocator(tcx) {
            self.result = Some(Err(format!("unsupported Rust global allocator at {at}")));
            return Compilation::Stop;
        }
        self.result = Some(match tcx.entry_fn(()) {
            Some((id, _)) if tcx.generics_of(id).count() == 0 => lower_program(tcx, id),
            _ => Err("unsupported Rust missing or generic entry point".into()),
        });
        if let Some(Ok(_)) = self.result {
            if let Some(reason) = runs_outside_main(tcx) {
                self.result = Some(Err(reason));
            }
        }
        Compilation::Stop
    }
}
use std::process::ExitCode;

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
    Reference = 10,
    Tuple = 11,
    Struct = 12,
    Array = 13,
    Enum = 14,
    Slice = 15,
    F32 = 16,
    F64 = 17,
    Opaque = 18,
    Dyn = 19,
    FnPointer = 20,
    Char = 21,
    U128 = 22,
    I128 = 23,
    Union = 24,
    TailStruct = 25,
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
    Aggregate = 32,
    Repeat = 33,
    Discriminant = 34,
    Unreachable = 35,
    Unsize = 36,
    Length = 37,
    UncheckedAdd = 38,
    UncheckedSub = 39,
    UncheckedMul = 40,
    SaturatingAdd = 41,
    SaturatingSub = 42,
    Cmp = 43,
    FunctionAddress = 44,
    CallIndirect = 45,
    FloatAbs = 46,
    Sqrt = 47,
    MulAdd = 48,
    RoundToIntegral = 49,
    CopySign = 50,
    BoxNew = 51,
    Free = 52,
    SliceEq = 53,
    Select = 54,
    Offset = 55,
    SliceIndexFail = 56,
    OffsetFrom = 57,
    Ctlz = 58,
    CtlzNonzero = 59,
    DynUpcast = 60,
    Alloc = 61,
    Realloc = 62,
    Ctpop = 63,
    AllocZeroed = 64,
    WriteBytes = 65,
    CopyNonOverlapping = 66,
    Live = 67,
    Dead = 68,
    Bswap = 69,
    Bitreverse = 70,
    RotateLeft = 71,
    RotateRight = 72,
    CopyChecked = 73,
    CopyOverlapping = 74,
    Cttz = 75,
    CttzNonzero = 76,
    ReadUnaligned = 77,
    WriteUnaligned = 78,
    DerefCheck = 79,
    Transmute = 80,
    FloatBits = 82,
    SwapNonoverlapping = 83,
    ValidRange = 84,
    NullPointer = 85,
    SwapOverlapping = 86,
    ExactDiv = 87,
    UncheckedDiv = 88,
    UncheckedRem = 89,
    UncheckedShl = 90,
    UncheckedShr = 91,
    CompareBytes = 92,
    UnionAggregate = 93,
    EnumBits = 94,
    FloatToIntUnchecked = 95,
    IntToPtr = 96,
    FloatEnclosure = 97,
    Zero = 98,
    DistinctIndices = 99,
    MaybeUninitArray = 100,
    UnsizeTailStruct = 101,
    NulTerminated = 102,
    Memrchr = 103,
    CountChars = 104,
    RcRaw = 105,
    BoxRaw = 106,
    NonNull = 107,
    Dangling = 108,
    ValidValue = 109,
    Extent = 110,
    FnToPointer = 111,
    PointerToFn = 112,
    Aligned = 113,
    FloatMin = 114,
    FloatMax = 115,
    VecRaw = 116,
    SameAddress = 117,
    LoopInvariant = 118,
    InitialisedSlice = 119,
    HasTag = 120,
    RcStrong = 121,
    SameObject = 122,
    Requires = 123,
    Ensures = 124,
}
#[derive(Clone, Copy)]
struct Slice<T> {
    data: *const T,
    size: usize,
}
// A Slice points into storage owned by the same Function or Arena, which
// moves with it.
unsafe impl<T: Sync> Send for Slice<T> {}
unsafe impl<T: Sync> Sync for Slice<T> {}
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
#[derive(Clone, Copy, Default)]
struct FfiOperand {
    ty: Type,
    is_local: u32,
    value: u64,
    projection: Slice<Projection>,
    high: u64,
}
impl FfiOperand {
    // A scalar constant given by its two's-complement bits.
    fn bits(ty: Type, bits: u128) -> Self {
        Self {
            ty,
            value: bits as u64,
            high: (bits >> 64) as u64,
            ..Default::default()
        }
    }
}
#[derive(Clone, Copy)]
enum Projection {
    Field(u32),
    Deref,
    Index(u32),
    ConstantIndex(u32),
    Downcast(u32),
    ConstantIndexFromEnd(u32),
    Subslice(u32, u32, u32),
}
#[repr(u32)]
#[derive(Clone, Copy)]
enum ValidityKind {
    ByType = 0,
    Any = 1,
    Range = 2,
    MayDangle = 3,
    Owner = 4,
    None = 5,
}
// The values a field may hold beyond what its type says.
#[derive(Clone, Copy)]
struct Validity {
    kind: ValidityKind,
    start: u64,
    start_high: u64,
    end: u64,
    end_high: u64,
}
impl Validity {
    fn new(kind: ValidityKind, start: u128, end: u128) -> Self {
        Self {
            kind,
            start: start as u64,
            start_high: (start >> 64) as u64,
            end: end as u64,
            end_high: (end >> 64) as u64,
        }
    }
}
#[derive(Default)]
struct Statement {
    op: Op,
    line: usize,
    dst: FfiOperand,
    overflow: usize,
    lhs: FfiOperand,
    rhs: FfiOperand,
    operands: Slice<FfiOperand>,
    variant: usize,
}
struct SwitchTarget {
    value: u64,
    target: usize,
    // Bits 64 to 127 of the value.
    high: u64,
}
#[derive(Default)]
struct Terminator {
    op: Op,
    line: usize,
    dst: FfiOperand,
    target: usize,
    otherwise: usize,
    expected: u32,
    arg: FfiOperand,
    callee: usize,
}
// The `read_only` of a local whose marker is not declared yet.
const MARKED: u64 = 2;
#[derive(Default)]
struct Local {
    ty: usize,
    name: String,
    // 1: holds a borrowed constant, which outlives the function; 2: the
    // static item named `name`, one object shared by every function.
    is_static: u64,
    // A static or a binding whose bytes are immutable: writing them through a
    // pointer is undefined behaviour. See `rust_localt`.
    read_only: u64,
}
struct Block {
    statements: Vec<Statement>,
    terminator: Terminator,
    message: String,
    targets: Vec<SwitchTarget>,
    args: Vec<FfiOperand>,
}
// Projections and aggregate operands that the statements point into.
#[derive(Default)]
struct Arena {
    projections: Vec<Box<[Projection]>>,
    operands: Vec<Box<[FfiOperand]>>,
}
struct Function {
    name: String,
    arg_count: usize,
    locals: Vec<Local>,
    blocks: Vec<Block>,
    frozen: Vec<FfiOperand>,
    _arena: Arena,
}
#[derive(Default)]
struct TypeInfo {
    kind: Type,
    pointee: usize,
    name: String,
    fields: Vec<usize>,
    field_names: Vec<String>,
    length: u64,
    discriminants: Vec<u64>,
    offsets: Vec<u64>,
    // rustc's alignment and size, or 0 for an unsized type.
    align: u64,
    size: u64,
    untagged: usize,
    niche_values: Vec<u64>,
    absent: Vec<usize>,
    uninhabited: Vec<usize>,
    niche_path: Vec<usize>,
    validity: Vec<Validity>,
    is_bucket: bool,
}
// Types used by locals, each after the types it refers to.
#[derive(Default)]
struct Types<'tcx> {
    list: Vec<TypeInfo>,
    ids: std::collections::HashMap<Ty<'tcx>, usize>,
    visiting: Vec<Ty<'tcx>>,
    // The address a `dyn` holds; no Rust type has this representation.
    opaque: Option<usize>,
    // Every (dyn type, concrete type) coercion, including those an upcast
    // implies. The tag a `dyn` value carries, which stands for the vtable, is the
    // position of the first coercion of its concrete type to that `dyn`, auto
    // traits aside.
    dyn_sources: Vec<(Ty<'tcx>, Ty<'tcx>)>,
    // The entries of `dyn_sources` that only reserve a tag to compare with: no
    // value has it, so no dispatcher has a case for it.
    uncoerced: std::collections::HashSet<usize>,
    // Every (sub dyn type, super dyn type) upcast.
    dyn_upcasts: Vec<(Ty<'tcx>, Ty<'tcx>)>,
    // The object type of each static borrowed so far: a static is one
    // object, shared by every function.
    statics: std::collections::HashMap<DefId, Ty<'tcx>>,
    // The crate's statics whose memory may change (`static mut`, interior
    // mutability): each is a global assigned its initializer once, at the
    // start of the entry function.
    mutable_statics: std::collections::HashSet<DefId>,
    // That of alloc (`empty_arc_static`), if a lowered body names it: initialised
    // with them, or found too late for that.
    library_static: Option<DefId>,
    missed_static: Option<DefId>,
    // Likewise for each allocation of a constant: codegen emits one global
    // per allocation, which every borrow of it shares.
    allocs: std::collections::HashMap<interpret::AllocId, Ty<'tcx>>,
    // The entries whose pointee is DEFERRED, and that pointee.
    deferred: Vec<(usize, Ty<'tcx>)>,
    // Whether the crate takes the address of a function, and the rejection of
    // the first statement through which it could then be read as an integer, or
    // as a fn pointer of another type.
    fn_address: bool,
    fn_address_read: Option<String>,
    // The casts of raw pointers through which a vtable's address could be read or
    // written as an integer: the pointee before, None if not known, the one after,
    // and the rejection.
    vtable_casts: Vec<(Option<Ty<'tcx>>, Ty<'tcx>, String)>,
    // Likewise the raw pointers made to a field, and whether the crate changes the
    // address or the pointee of any, without which one stays within its field.
    field_pointers: Vec<(Option<Ty<'tcx>>, Ty<'tcx>, String)>,
    pointers_change: bool,
    // The `extern` functions called, and the rejection of the first cast through
    // which one could learn the address of the crate's memory or of a function.
    extern_calls: std::collections::HashSet<DefId>,
    exposed: Option<String>,
    // The type that each `get_mut_unchecked` of the crate writes to, and the rejection
    // if the program has a `shared_text` of another type.
    shared_writes: Vec<(Ty<'tcx>, String)>,
}

impl<'tcx> Types<'tcx> {
    // Registers the coercion of `concrete` to `object` and returns its tag.
    fn coerce(&mut self, tcx: TyCtxt<'tcx>, object: Ty<'tcx>, concrete: Ty<'tcx>) -> usize {
        if !self.dyn_sources.contains(&(object, concrete)) {
            self.dyn_sources.push((object, concrete));
        }
        let tag = self.tag(tcx, object, concrete).unwrap();
        self.uncoerced.remove(&tag);
        tag
    }
    fn tag(&self, tcx: TyCtxt<'tcx>, object: Ty<'tcx>, concrete: Ty<'tcx>) -> Option<usize> {
        self.dyn_sources
            .iter()
            .position(|&(t, c)| c == concrete && same_vtable(tcx, t, object))
    }
    // The tag of `concrete`, whether or not one is ever coerced to `object`.
    fn reserve_tag(&mut self, tcx: TyCtxt<'tcx>, object: Ty<'tcx>, concrete: Ty<'tcx>) -> usize {
        self.tag(tcx, object, concrete).unwrap_or_else(|| {
            let tag = self.dyn_sources.len();
            self.dyn_sources.push((object, concrete));
            self.uncoerced.insert(tag);
            tag
        })
    }
    fn coercions(&self) -> usize {
        self.dyn_sources.len() - self.uncoerced.len()
    }
    // A value of a sub dyn type reaches its super dyn type through an upcast,
    // so the super type's dispatchers must cover every type coerced to the
    // sub type, transitively.
    fn close_upcasts(&mut self, tcx: TyCtxt<'tcx>) {
        loop {
            let before = self.coercions();
            for i in 0..self.dyn_upcasts.len() {
                let (sub, sup) = self.dyn_upcasts[i];
                for j in 0..self.dyn_sources.len() {
                    if !self.uncoerced.contains(&j) && same_vtable(tcx, self.dyn_sources[j].0, sub)
                    {
                        let concrete = self.dyn_sources[j].1;
                        self.coerce(tcx, sup, concrete);
                    }
                }
            }
            if self.coercions() == before {
                return;
            }
        }
    }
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
        ty::Uint(ty::UintTy::U128) => Some(Type::U128),
        ty::Int(ty::IntTy::I8) => Some(Type::I8),
        ty::Int(ty::IntTy::I16) => Some(Type::I16),
        ty::Int(ty::IntTy::I32) => Some(Type::I32),
        ty::Int(ty::IntTy::I64 | ty::IntTy::Isize) => Some(Type::I64),
        ty::Int(ty::IntTy::I128) => Some(Type::I128),
        ty::Float(ty::FloatTy::F32) => Some(Type::F32),
        ty::Float(ty::FloatTy::F64) => Some(Type::F64),
        ty::Char => Some(Type::Char),
        ty::Tuple(ts) if ts.is_empty() => Some(Type::Unit),
        ty::Never => Some(Type::Unit),
        // A fn item is zero-sized: its type names the function.
        ty::FnDef(..) => Some(Type::Unit),
        _ => None,
    }
}
impl<'tcx> Types<'tcx> {
    // A closure prints without the generic arguments of its parent, so two
    // instantiations can share a name.
    fn unique(&self, name: String) -> String {
        if !name.is_empty() && self.list.iter().any(|i| i.name == name) {
            format!("{name}#{}", self.list.len())
        } else {
            name
        }
    }
    // Lists in each dyn type's entry the concrete types coerced to it.
    fn record_dyn_sources(&mut self, tcx: TyCtxt<'tcx>) -> Result<(), String> {
        let mut objects: Vec<_> = self
            .ids
            .iter()
            .filter(|(t, _)| t.is_trait())
            .map(|(&t, &entry)| (t, entry))
            .collect();
        objects.sort_by_key(|&(_, entry)| entry);
        for (object, entry) in objects {
            for (tag, concrete) in dyn_cases(tcx, self, object) {
                let concrete = tcx.erase_and_anonymize_regions(concrete);
                let concrete = self
                    .index(tcx, concrete)
                    .ok_or("unsupported Rust dyn coercion")?;
                let sources = &mut self.list[entry].discriminants;
                sources.extend([tag as u64, concrete as u64]);
            }
        }
        Ok(())
    }
    // None for a type the frontend cannot represent; the table is then left
    // as it was, without entries whose pointee is missing.
    fn index(&mut self, tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<usize> {
        let start = self.list.len();
        let mut index = self.entry(tcx, t);
        while index.is_some() {
            let Some((entry, pointee)) = self.deferred.pop() else {
                return index;
            };
            match self.entry(tcx, pointee) {
                Some(i) => self.list[entry].pointee = i,
                None => index = None,
            }
        }
        self.deferred.clear();
        self.list.truncate(start);
        self.ids.retain(|_, i| *i < start);
        self.opaque = self.opaque.filter(|&i| i < start);
        None
    }
    fn entry(&mut self, tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<usize> {
        let t = modelled(tcx, t);
        // `str` is `[u8]` holding UTF-8; core's `as_bytes` transmutes one
        // into the other.
        if t.is_str() {
            return self.entry(tcx, Ty::new_slice(tcx, tcx.types.u8));
        }
        // A struct whose only field is a slice has that slice's layout.
        if let Some(inner) = slice_newtype(tcx, t) {
            return self.entry(tcx, inner);
        }
        // A pattern type (`NonNull`'s `*const T is !null`) restricts the
        // values of its base type, not their representation.
        if let ty::Pat(base, _) = t.kind() {
            return self.entry(tcx, *base);
        }
        // The metadata of a `dyn` pointer is the tag its second word holds. A crate
        // that could read it as an integer would see that it is no address. Its `Hash`
        // and `Debug`, which show it to safe code, are not lowered.
        if dyn_metadata(tcx, t) {
            if reads_memory(tcx) {
                return None;
            }
            return self.entry(tcx, tcx.types.usize);
        }
        // Lifetimes do not change a representation; a field type keeps its
        // `'static` (`Box<dyn T + 'static>`) where a local's is erased.
        let erased = tcx.erase_and_anonymize_regions(t);
        if erased != t {
            return self.entry(tcx, erased);
        }
        if let Some(&i) = self.ids.get(&t) {
            return Some(i);
        }
        if self.visiting.contains(&t) || other_allocator(tcx, t, true) {
            return None;
        }
        self.visiting.push(t);
        let info = self.info(tcx, t);
        self.visiting.pop();
        let mut info = info?;
        info.name = self.unique(info.name);
        let env = ty::TypingEnv::fully_monomorphized();
        (info.align, info.size) = tcx
            .layout_of(env.as_query_input(t))
            .ok()
            .filter(|layout| layout.is_sized())
            .map_or((0, 0), |layout| {
                (layout.align.abi.bytes(), layout.size.bytes())
            });
        let entry = self.list.len();
        if info.pointee == DEFERRED {
            self.deferred.push((entry, pointee(t)?));
        }
        self.list.push(info);
        self.ids.insert(t, entry);
        Some(entry)
    }
    // The entry of what a pointer or slice of type `t` points to. A recursive
    // pointee is only named, not visited: `index` adds it afterwards.
    fn pointee_entry(&mut self, tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<usize> {
        let inner = tcx.erase_and_anonymize_regions(pointee(t)?);
        let sized = inner.is_sized(tcx, ty::TypingEnv::fully_monomorphized());
        if sized && !self.ids.contains_key(&inner) && recursive(tcx, inner)? {
            return Some(DEFERRED);
        }
        self.entry(tcx, inner)
    }
    fn info(&mut self, tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<TypeInfo> {
        if let Some(kind) = scalar(t) {
            return Some(TypeInfo {
                kind,
                ..Default::default()
            });
        }
        let (kind, fields): (_, Vec<(String, Ty<'tcx>)>) = match t.kind() {
            ty::Dynamic(..) if dyn_object(tcx, t) => {
                let opaque = *self.opaque.get_or_insert_with(|| {
                    self.list.push(TypeInfo {
                        kind: Type::Opaque,
                        ..Default::default()
                    });
                    self.list.len() - 1
                });
                return Some(TypeInfo {
                    kind: Type::Dyn,
                    name: t.to_string(),
                    fields: vec![opaque, self.entry(tcx, tcx.types.u64)?],
                    field_names: vec!["data".into(), "vtable".into()],
                    ..Default::default()
                });
            }
            ty::Slice(_) => {
                return Some(TypeInfo {
                    kind: Type::Slice,
                    pointee: self.pointee_entry(tcx, t)?,
                    name: t.to_string(),
                    ..Default::default()
                })
            }
            // A raw slice or `str` pointer is a slice like a reference; only
            // its length and address are read. A thin raw pointer is an
            // address like a reference: what reads one (a `Box` deref) is
            // checked by symex. A raw `dyn` pointer is the one a
            // `Box<dyn Trait>` holds.
            ty::Ref(_, inner, _) | ty::RawPtr(inner, _)
                if t.is_ref()
                    || inner.is_slice()
                    || inner.is_str()
                    || inner.is_trait()
                    || slice_newtype(tcx, *inner).is_some()
                    || unsized_tail(tcx, *inner).is_some()
                    || inner.is_sized(tcx, ty::TypingEnv::fully_monomorphized()) =>
            {
                return Some(TypeInfo {
                    kind: Type::Reference,
                    pointee: self.pointee_entry(tcx, t)?,
                    validity: t
                        .is_ref()
                        .then(|| no_value(tcx, *inner).or_else(|| scalar_range(tcx, t)))
                        .flatten()
                        .into_iter()
                        .collect(),
                    ..Default::default()
                })
            }
            ty::Array(element, length) => {
                return Some(TypeInfo {
                    kind: Type::Array,
                    pointee: self.entry(tcx, *element)?,
                    length: length.try_to_target_usize(tcx)?,
                    ..Default::default()
                })
            }
            // The ABI and safety of the pointer do not change its semantics.
            ty::FnPtr(..) => {
                let sig = tcx.instantiate_bound_regions_with_erased(t.fn_sig(tcx));
                return Some(TypeInfo {
                    kind: Type::FnPointer,
                    pointee: self.entry(tcx, sig.output())?,
                    fields: sig
                        .inputs()
                        .iter()
                        .map(|i| self.entry(tcx, *i))
                        .collect::<Option<_>>()?,
                    name: t.to_string(),
                    ..Default::default()
                });
            }
            ty::Tuple(ts) => (
                Type::Tuple,
                ts.iter()
                    .enumerate()
                    .map(|(i, f)| (i.to_string(), f))
                    .collect(),
            ),
            // A closure is a struct of its captures, in rustc's upvar order.
            ty::Closure(_, args) => (
                Type::Struct,
                args.as_closure()
                    .upvar_tys()
                    .iter()
                    .enumerate()
                    .map(|(i, f)| (i.to_string(), f))
                    .collect(),
            ),
            ty::Coroutine(def, args) => (Type::Struct, coroutine_fields(tcx, *def, args)?),
            ty::Adt(def, args) if def.is_enum() => return self.enumeration(tcx, t, *def, args),
            // Only `value` is represented: a `MaybeUninit` is never read as
            // its `uninit` member, and its size is its value's.
            ty::Adt(def, args) if maybe_uninit(tcx, t) => (
                Type::Struct,
                vec![(
                    "value".to_string(),
                    def.non_enum_variant().fields[rustc_abi::FieldIdx::from_u32(1)].ty(tcx, args),
                )],
            ),
            // The pointers a `TypeId` holds are always integers: its hash.
            ty::Adt(..) if is_type_id(tcx, t) => {
                (Type::Struct, vec![("data".to_string(), type_id_data(tcx))])
            }
            ty::Adt(def, args) if def.is_union() && !lazy_data(tcx, t) => {
                (Type::Union, union_fields(tcx, t, *def, args)?)
            }
            // A field naming an associated type (`Atomic<T>`'s
            // `UnsafeCell<T::Storage>`) is normalized to its instance's type.
            ty::Adt(def, _) if def.is_struct() && unsupported_packed(tcx, t, *def) => return None,
            ty::Adt(def, args) if def.is_struct() || lazy_data(tcx, t) => {
                let fields: Vec<(String, Ty<'tcx>)> = def
                    .non_enum_variant()
                    .fields
                    .iter()
                    .map(|f| {
                        let env = ty::TypingEnv::fully_monomorphized();
                        let field = tcx.try_normalize_erasing_regions(
                            env,
                            ty::Unnormalized::new(f.ty(tcx, args)),
                        );
                        Some((f.name.to_string(), field.ok()?))
                    })
                    .collect::<Option<_>>()?;
                let tail = unsized_tail(tcx, t).is_some();
                (if tail { Type::TailStruct } else { Type::Struct }, fields)
            }
            _ => return None,
        };
        let mut info = TypeInfo {
            kind,
            name: t.to_string(),
            ..Default::default()
        };
        if let ty::Coroutine(_, args) = t.kind() {
            // A saved local holds a value only in some states.
            let captures = args.as_coroutine().upvar_tys().len();
            let rule = |i| match i <= captures {
                true => Validity::new(ValidityKind::ByType, 0, 0),
                false => Validity::new(ValidityKind::Any, 0, 0),
            };
            info.validity = (0..fields.len()).map(rule).collect();
        } else if kind == Type::Struct {
            info.validity = field_validity(tcx, t, &fields);
            let element = raw_vec_element(tcx, t).filter(|&e| !rust_layout(tcx, e, 0));
            let element = element.and_then(|e| self.entry(tcx, e));
            info.discriminants.extend(element.map(|index| index as u64));
        }
        for (name, ty) in fields {
            info.fields.push(self.entry(tcx, ty)?);
            info.field_names.push(name);
        }
        if matches!(kind, Type::Struct | Type::Tuple) && rust_layout(tcx, t, 0) {
            let env = ty::TypingEnv::fully_monomorphized();
            let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
            info.length = layout.size.bytes();
            // A `MaybeUninit` is represented by its `value`, at offset 0.
            info.offsets = (0..info.fields.len())
                .map(|i| match maybe_uninit(tcx, t) {
                    true => 0,
                    false => layout.fields.offset(i).bytes(),
                })
                .collect();
        }
        Some(info)
    }
    // The discriminant comes first, then one struct per variant, named after
    // it; Downcast(v) selects field v + 1. An enum without variants has no
    // values, so code holding one is unreachable; its tag takes no space.
    fn enumeration(
        &mut self,
        tcx: TyCtxt<'tcx>,
        t: Ty<'tcx>,
        def: ty::AdtDef<'tcx>,
        args: ty::GenericArgsRef<'tcx>,
    ) -> Option<TypeInfo> {
        let placed = enum_layout(tcx, t, 0);
        let tag = placed
            .as_ref()
            .and_then(|p| p.tag)
            .unwrap_or_else(|| match def.variants().is_empty() {
                true => tcx.types.unit,
                false => t.discriminant_ty(tcx),
            });
        let mut info = TypeInfo {
            kind: Type::Enum,
            name: t.to_string(),
            fields: vec![self.entry(tcx, tag)?],
            field_names: vec!["discriminant".into()],
            is_bucket: is_bucket(tcx, def.did()),
            ..Default::default()
        };
        // Every payload spans from the first field that has a size to the end.
        let cx = ty::layout::LayoutCx::new(tcx, ty::TypingEnv::fully_monomorphized());
        let exact = placed.as_ref().filter(|p| p.exact);
        let start = exact.map_or(0, |EnumLayout { layout, .. }| {
            let variants = def.variants().indices();
            variants
                .map(|index| layout.for_variant(&cx, index))
                .flat_map(|v| (0..v.fields.count()).map(move |i| (v, i)))
                .filter(|(v, i)| !v.field(&cx, *i).is_zst())
                .map(|(v, i)| v.fields.offset(i).bytes())
                .min()
                .unwrap_or_else(|| layout.size.bytes())
        });
        for (index, variant) in def.variants().iter_enumerated() {
            let name = variant.name.to_string();
            if matches!(name.as_str(), "discriminant" | "payload") {
                return None;
            }
            let mut payload = TypeInfo {
                kind: Type::Struct,
                name: format!("{t}::{name}"),
                ..Default::default()
            };
            for f in &variant.fields {
                let env = ty::TypingEnv::fully_monomorphized();
                let field = ty::Unnormalized::new(f.ty(tcx, args));
                let field = tcx.try_normalize_erasing_regions(env, field).ok()?;
                payload.fields.push(self.entry(tcx, field)?);
                payload.field_names.push(f.name.to_string());
            }
            // One of several payloads that overlap in Rust but not here.
            let holds_data = |v: &ty::VariantDef| !payload_is_empty(tcx, v, args);
            if placed.as_ref().is_some_and(|p| !p.exact)
                && holds_data(variant)
                && def.variants().iter().filter(|v| holds_data(v)).count() > 1
            {
                payload.fields.push(self.entry(tcx, tcx.types.bool)?);
                payload.field_names.push("#built".into());
            }
            if let Some(EnumLayout { layout, niche, .. }) = exact {
                // The tag of a variant that shares the enum's bytes with the payload
                // whose niche holds it is a field of that variant.
                let shared = niche
                    .as_ref()
                    .filter(|niche| index.as_usize() != niche.untagged)
                    .and_then(|niche| niche.shared);
                let variant = layout.for_variant(&cx, index);
                // A payload without a sized field takes no space.
                if shared.is_some()
                    || (0..variant.fields.count()).any(|i| !variant.field(&cx, i).is_zst())
                {
                    payload.length = layout.size.bytes() - start;
                    payload.offsets = (0..payload.fields.len())
                        .map(|i| variant.fields.offset(i).bytes().saturating_sub(start))
                        .collect();
                }
                if let Some((tag, offset)) = shared {
                    payload.fields.push(self.entry(tcx, tag)?);
                    payload.field_names.push("#tag".into());
                    payload.offsets.push(offset - start);
                }
                info.offsets.push(start);
            }
            payload.name = self.unique(payload.name);
            self.list.push(payload);
            info.fields.push(self.list.len() - 1);
            info.field_names.push(name);
            let mut discr = def.discriminant_for_variant(tcx, index).val;
            if placed.is_some() {
                let env = ty::TypingEnv::fully_monomorphized();
                let tag = tcx.layout_of(env.as_query_input(tag)).ok()?;
                discr = tag.size.truncate(discr);
            }
            info.discriminants.push(discr as u64);
            info.discriminants.push((discr >> 64) as u64);
            if let Some(niche) = placed.as_ref().and_then(|p| p.niche.as_ref()) {
                let value = niche.values[index.as_usize()];
                info.niche_values.push(value as u64);
                info.niche_values.push((value >> 64) as u64);
            }
        }
        let env = ty::TypingEnv::fully_monomorphized();
        let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
        info.uninhabited = def
            .variants()
            .indices()
            .filter(|&v| layout.for_variant(&cx, v).is_uninhabited())
            .map(|v| v.as_usize())
            .collect();
        if let Some(EnumLayout {
            layout,
            niche,
            exact,
            sole,
            ..
        }) = placed
        {
            info.untagged = sole.unwrap_or_default();
            if exact {
                info.length = layout.size.bytes();
                info.offsets.insert(0, 0);
            }
            if let Some(niche) = niche {
                info.untagged = niche.untagged;
                info.niche_path = niche.path;
                info.absent = niche.absent;
                info.validity.extend(niche.valid);
            }
        }
        Some(info)
    }
}
// The element type of a `RawVec`, the buffer of a `Vec` or `VecDeque`.
fn raw_vec_element<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    (tcx.crate_name(def.did().krate).as_str() == "alloc"
        && tcx.def_path(def.did()).to_string_no_crate_verbose() == "::raw_vec::RawVec")
        .then(|| args.type_at(0))
}
// Whether some bit pattern of a value of type `t` may be invalid.
fn restricted<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, depth: u32) -> bool {
    match t.kind() {
        ty::Int(_) | ty::Uint(_) | ty::Float(_) => false,
        // Its vtable must be valid.
        ty::RawPtr(pointee, _) => pointee.is_trait() || dyn_tail(tcx, *pointee).is_some(),
        ty::Array(element, _) => restricted(tcx, *element, depth + 1),
        ty::Tuple(ts) => ts.iter().any(|t| restricted(tcx, t, depth + 1)),
        ty::Adt(..) if maybe_uninit(tcx, t) || lazy_data(tcx, t) => false,
        ty::Adt(def, args) if def.is_struct() && depth < 32 => def
            .all_fields()
            .any(|f| restricted(tcx, f.ty(tcx, args), depth + 1)),
        _ => true,
    }
}
// The valid bits of a scalar of type `t`, or of the address in a wide pointer.
fn scalar_range<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Validity> {
    let env = ty::TypingEnv::fully_monomorphized();
    match tcx.layout_of(env.as_query_input(t)).ok()?.backend_repr {
        rustc_abi::BackendRepr::Scalar(s) | rustc_abi::BackendRepr::ScalarPair(s, _) => {
            let valid = s.valid_range(&tcx);
            Some(Validity::new(ValidityKind::Range, valid.start, valid.end))
        }
        _ => None,
    }
}
// The rule for a reference or box to a `t` that has no values.
fn no_value<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Validity> {
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(env.as_query_input(t))
        .is_ok_and(|layout| layout.is_uninhabited())
        .then(|| Validity::new(ValidityKind::None, 0, 0))
}
// What the fields of the struct `t` may hold where their entries do not say it:
// a pattern type shares the entry of its base type, and a `MaybeUninit` that of
// a struct of its value. A `Box` points at its value, though the `NonNull` in it
// may dangle. Empty if every field is as valid as its type.
fn field_validity<'tcx>(
    tcx: TyCtxt<'tcx>,
    t: Ty<'tcx>,
    fields: &[(String, Ty<'tcx>)],
) -> Vec<Validity> {
    if maybe_uninit(tcx, t) {
        return vec![Validity::new(ValidityKind::Any, 0, 0)];
    }
    if lazy_data(tcx, t) {
        return vec![Validity::new(ValidityKind::Any, 0, 0); 2];
    }
    if matches!(t.kind(), ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::MaybeDangling)) {
        return vec![Validity::new(ValidityKind::MayDangle, 0, 0)];
    }
    let by_type = Validity::new(ValidityKind::ByType, 0, 0);
    if let Some(boxed) = t.boxed_ty() {
        let owner = Validity::new(ValidityKind::Owner, 0, 0);
        return vec![no_value(tcx, boxed).unwrap_or(owner), by_type];
    }
    let range = |t: Ty<'tcx>| match t.kind() {
        ty::Pat(..) => scalar_range(tcx, t),
        _ => None,
    };
    let ranges: Vec<_> = fields.iter().map(|(_, t)| range(*t)).collect();
    if ranges.iter().all(Option::is_none) {
        return vec![];
    }
    ranges.into_iter().map(|r| r.unwrap_or(by_type)).collect()
}
// Whether the frontend gives `t` the size and the field offsets rustc does
// (esbmc#12851).
fn rust_layout<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, depth: u32) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let t = tcx
        .try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
        .unwrap_or(t);
    let inner = |t| depth < 32 && rust_layout(tcx, t, depth + 1);
    match t.kind() {
        ty::Never | ty::Coroutine(..) => false,
        ty::Adt(..) if has_model(tcx, t) || lazy_data(tcx, t) => false,
        ty::Pat(base, _) => inner(*base),
        ty::Array(element, _) | ty::Slice(element) => inner(*element),
        ty::Tuple(ts) => ts.iter().all(inner),
        ty::Closure(_, args) => args.as_closure().upvar_tys().iter().all(inner),
        ty::Adt(_, args) if maybe_uninit(tcx, t) => inner(args.type_at(0)),
        ty::Adt(def, args) if def.is_union() => union_fields(tcx, t, *def, args).is_some(),
        ty::Adt(def, _) if def.is_enum() => {
            def.variants().is_empty() || enum_layout(tcx, t, depth).is_some_and(|l| l.exact)
        }
        ty::Adt(def, args) => {
            !def.repr().simd()
                && def.all_fields().all(|f| inner(f.ty(tcx, args)))
                && (!maybe_unsized(tcx, *def) || declared_order(tcx, t))
        }
        _ => true,
    }
}
// Whether the struct `t` is `repr(packed)` and cannot be lowered: IREP2's
// `packed` means an alignment of 1, not of `packed(N)`, and needs rustc's
// offsets, which an unsized struct does not carry.
fn unsupported_packed<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, def: ty::AdtDef<'tcx>) -> bool {
    let cx = ty::layout::LayoutCx::new(tcx, ty::TypingEnv::fully_monomorphized());
    if !def.repr().packed() {
        return false;
    }
    let Ok(layout) = tcx.layout_of(cx.typing_env.as_query_input(t)) else {
        return true;
    };
    let align = layout.align.abi;
    let lowered = (0..layout.fields.count()).any(|i| layout.field(&cx, i).align.abi > align);
    layout.is_unsized() || lowered && align.bytes() > 1 || !rust_layout(tcx, t, 0)
}
// Whether the last field of a struct is unsized in some instance. A reference
// to that instance finds the other fields where declaration order puts them.
fn maybe_unsized<'tcx>(tcx: TyCtxt<'tcx>, def: ty::AdtDef<'tcx>) -> bool {
    def.non_enum_variant().tail_opt().is_some_and(|f| {
        let t = tcx.type_of(f.did).instantiate_identity().skip_norm_wip();
        !t.is_sized(tcx, ty::TypingEnv::post_analysis(tcx, def.did()))
    })
}
// Whether rustc places the fields of the struct `t` in declaration order, each
// at the first multiple of its alignment.
fn declared_order<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let cx = ty::layout::LayoutCx::new(tcx, ty::TypingEnv::fully_monomorphized());
    let Ok(layout) = tcx.layout_of(cx.typing_env.as_query_input(t)) else {
        return false;
    };
    let pack = t.ty_adt_def().and_then(|def| def.repr().pack);
    let mut end = rustc_abi::Size::ZERO;
    (0..layout.fields.count()).all(|i| {
        let field = layout.field(&cx, i);
        let packed = pack.map_or(field.align.abi, |p| p.min(field.align.abi));
        let start = end.align_to(packed);
        end = start + field.size;
        layout.fields.offset(i) == start
    })
}
// Whether a value of type `t` holds no pointer.
fn pointer_free<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, depth: u32) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let t = tcx
        .try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
        .unwrap_or(t);
    let inner = |t| depth < 32 && pointer_free(tcx, t, depth + 1);
    match t.kind() {
        ty::Pat(base, _) => inner(*base),
        ty::Array(element, _) => inner(*element),
        ty::Tuple(ts) => ts.iter().all(inner),
        ty::Closure(_, args) => args.as_closure().upvar_tys().iter().all(inner),
        ty::Adt(def, args) => def.all_fields().all(|f| inner(f.ty(tcx, args))),
        _ => scalar(t).is_some(),
    }
}
// Whether no field of the variant takes space.
fn payload_is_empty<'tcx>(
    tcx: TyCtxt<'tcx>,
    variant: &ty::VariantDef,
    args: ty::GenericArgsRef<'tcx>,
) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    variant.fields.iter().all(|f| {
        tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new(f.ty(tcx, args)))
            .is_ok_and(|t| {
                tcx.layout_of(env.as_query_input(t))
                    .is_ok_and(|l| l.is_zst())
            })
    })
}
// Where rustc stores the tag of an enum. If `exact`, the fields are laid out as
// rustc does; if not, the tag is a niche and each payload has its own place.
struct EnumLayout<'tcx> {
    exact: bool,
    // The type of a tag of its own; None if the tag is a niche.
    tag: Option<Ty<'tcx>>,
    // The variant that has all the values of an enum without a tag, whose type is `()`.
    sole: Option<usize>,
    niche: Option<NicheTag<'tcx>>,
    layout: ty::layout::TyAndLayout<'tcx>,
}
// A tag held in a field of the variant `untagged`: the value the field has for
// each other variant, and the fields that lead to it from that payload. `valid`
// is the range of a tag that has invalid bits. The `absent` variants are
// uninhabited and have no tag value: theirs in `values` may be one of the
// payload. `shared`, if another variant also holds data, is the tag's integer
// type and its byte offset.
struct NicheTag<'tcx> {
    untagged: usize,
    absent: Vec<usize>,
    values: Vec<u128>,
    valid: Option<Validity>,
    path: Vec<usize>,
    shared: Option<(Ty<'tcx>, u64)>,
}
// None if the frontend keeps the tag in a member of its own although rustc does
// not, or lays the enum out in its own way. Payloads that overlap are in a union,
// which no constant propagates through, so those that hold a pointer, as in a
// recursive enum, do not overlap.
fn enum_layout<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, depth: u32) -> Option<EnumLayout<'tcx>> {
    use rustc_abi::{Primitive, TagEncoding, Variants};
    let env = ty::TypingEnv::fully_monomorphized();
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    // Constants do not propagate through a union, and the loops of a search end
    // only if the searcher's position is one. No code sees this enum's bytes.
    if tcx.def_path_str(def.did()) == "std::str::pattern::StrSearcherImpl" {
        return None;
    }
    let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
    let mut exact = true;
    let mut payloads = Vec::new();
    for (index, variant) in def.variants().iter_enumerated() {
        for f in &variant.fields {
            let f = tcx
                .try_normalize_erasing_regions(env, ty::Unnormalized::new(f.ty(tcx, args)))
                .ok()?;
            exact &= depth < 32 && rust_layout(tcx, f, depth + 1);
        }
        if !payload_is_empty(tcx, variant, args) {
            payloads.push(index);
        }
    }
    let (tag, tag_encoding) = match &layout.variants {
        Variants::Multiple {
            tag, tag_encoding, ..
        } => (tag, tag_encoding),
        // rustc lays the enum out as a struct of this variant's fields. Another
        // variant has no values, and no field of it takes space.
        Variants::Single { index } => {
            return exact.then(|| EnumLayout {
                exact,
                tag: Some(tcx.types.unit),
                sole: Some(index.as_usize()),
                niche: None,
                layout,
            });
        }
        Variants::Empty => return None,
    };
    let offset = layout.fields.offset(0);
    match tag_encoding {
        TagEncoding::Direct => {
            let Primitive::Int(tag, signed) = tag.primitive() else {
                return None;
            };
            exact &= payloads.len() <= 1 || pointer_free(tcx, t, 0);
            (exact && offset.bytes() == 0).then(|| {
                EnumLayout {
                    exact,
                    tag: Some(ty::layout::IntegerExt::to_ty(&tag, tcx, signed)),
                    sole: None,
                    niche: None,
                    layout,
                }
            })
        }
        TagEncoding::Niche {
            untagged_variant,
            niche_variants,
            niche_start,
        } => {
            let shares = payloads != [*untagged_variant];
            exact &= !shares || pointer_free(tcx, t, 0);
            // Only `unsafe` code can write to the niche. A tag in a union does not
            // propagate as a constant, which a loop over the enum may need to end.
            if (shares || !exact) && !crate_unsafe(tcx) {
                return None;
            }
            let shared = match tag.primitive() {
                Primitive::Int(tag, _) if shares && exact => {
                    let tag = ty::layout::IntegerExt::to_ty(&tag, tcx, false);
                    Some((tag, offset.bytes()))
                }
                _ => None,
            };
            let absent = def
                .variants()
                .indices()
                .filter(|v| v != untagged_variant && !niche_variants.contains(v))
                .map(|v| v.as_usize())
                .collect();
            let cx = ty::layout::LayoutCx::new(tcx, env);
            let payload = layout.for_variant(&cx, *untagged_variant);
            let first = niche_variants.start().as_u32() as u128;
            let values: Vec<_> = (0..def.variants().len() as u128)
                .map(|v| {
                    let value = niche_start.wrapping_add(v.wrapping_sub(first));
                    tag.size(&tcx).truncate(value)
                })
                .collect();
            // Null is the only invalid value of a pointer the frontend writes.
            if matches!(tag.primitive(), Primitive::Pointer(_))
                && (niche_variants.start() != niche_variants.end() || *niche_start != 0)
            {
                return None;
            }
            Some(EnumLayout {
                exact,
                tag: None,
                sole: None,
                niche: Some(NicheTag {
                    untagged: untagged_variant.as_usize(),
                    absent,
                    values,
                    valid: (!tag.is_always_valid(&tcx)).then(|| {
                        let range = tag.valid_range(&tcx);
                        Validity::new(ValidityKind::Range, range.start, range.end)
                    }),
                    path: niche_field(tcx, payload, offset)?,
                    shared,
                }),
                layout,
            })
        }
    }
}
// The entries of `TypeInfo::fields` that lead from the fields of `layout` to
// the scalar or pointer at `offset`; a wide pointer ends the path, as its
// address is its niche. None where the frontend keeps no such field, and for the
// one bit that a `bool` has in a crate without `unsafe` code.
fn niche_field<'tcx>(
    tcx: TyCtxt<'tcx>,
    layout: ty::layout::TyAndLayout<'tcx>,
    offset: rustc_abi::Size,
) -> Option<Vec<usize>> {
    let cx = ty::layout::LayoutCx::new(tcx, ty::TypingEnv::fully_monomorphized());
    let (i, field) = (0..layout.fields.count())
        .map(|i| (i, layout.field(&cx, i)))
        .find(|(i, field)| {
            let start = layout.fields.offset(*i);
            start <= offset && offset < start + field.size
        })?;
    let offset = offset - layout.fields.offset(i);
    let mut t = field.ty;
    while let ty::Pat(base, _) = t.kind() {
        t = *base;
    }
    let rest = match t.kind() {
        ty::Bool if !crate_unsafe(tcx) => return None,
        ty::Bool
        | ty::Char
        | ty::Int(_)
        | ty::Uint(_)
        | ty::Ref(..)
        | ty::RawPtr(..)
        | ty::FnPtr(..) => (offset.bytes() == 0).then(Vec::new)?,
        ty::Adt(def, _) if def.is_enum() => {
            let inner = enum_layout(tcx, t, 0)?;
            match (inner.sole, inner.niche) {
                (Some(sole), _) => {
                    [vec![sole + 1], niche_field(tcx, inner.layout, offset)?].concat()
                }
                _ if inner.layout.fields.offset(0) != offset => return None,
                (_, Some(niche)) => [vec![niche.untagged + 1], niche.path].concat(),
                _ => vec![0],
            }
        }
        ty::Adt(..) if has_model(tcx, t) => return None,
        ty::Adt(def, _) if !def.is_struct() || maybe_uninit(tcx, t) => return None,
        ty::Adt(..) | ty::Tuple(_) | ty::Closure(..) => niche_field(tcx, field, offset)?,
        _ => return None,
    };
    Some([vec![i], rest].concat())
}
// The pointee of an entry whose pointee is not in the type table yet.
const DEFERRED: usize = usize::MAX;
fn pointee<'tcx>(t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    match t.kind() {
        ty::Ref(_, inner, _) | ty::RawPtr(inner, _) | ty::Slice(inner) => Some(*inner),
        _ => None,
    }
}
// The state of an `async` body as a struct: the number of the state it is
// suspended in, its captures, then the locals that live across an `.await`, each
// once although several states may use it. None if the body is not `async`.
fn coroutine_fields<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: DefId,
    args: ty::GenericArgsRef<'tcx>,
) -> Option<Vec<(String, Ty<'tcx>)>> {
    use rustc_hir::{CoroutineDesugaring, CoroutineKind};
    let CoroutineKind::Desugared(CoroutineDesugaring::Async, _) = tcx.coroutine_kind(def)? else {
        return None;
    };
    let coroutine = args.as_coroutine();
    let layout = tcx.coroutine_layout(def, args).ok()?;
    let env = ty::TypingEnv::fully_monomorphized();
    let mut fields = vec![("state".to_string(), tcx.types.u32)];
    for (i, t) in coroutine.upvar_tys().iter().enumerate() {
        fields.push((format!("capture{i}"), t));
    }
    for (local, saved) in layout.field_tys.iter_enumerated() {
        let t = ty::EarlyBinder::bind(saved.ty).instantiate(tcx, args);
        let t = tcx.try_normalize_erasing_regions(env, t).ok()?;
        fields.push((format!("local{}", local.as_usize()), t));
    }
    Some(fields)
}
// The types the representation of `t` is built from, as `Types::info` visits
// them.
fn components<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Vec<Ty<'tcx>> {
    let types = match t.kind() {
        ty::Array(element, _) => vec![*element],
        ty::Pat(base, _) => vec![*base],
        ty::Tuple(fields) => fields.to_vec(),
        ty::Closure(_, args) => args.as_closure().upvar_tys().to_vec(),
        ty::Coroutine(def, args) => coroutine_fields(tcx, *def, args)
            .into_iter()
            .flatten()
            .map(|(_, t)| t)
            .collect(),
        ty::FnPtr(..) => tcx
            .instantiate_bound_regions_with_erased(t.fn_sig(tcx))
            .inputs_and_output
            .to_vec(),
        ty::Adt(def, args) => def.all_fields().map(|f| f.ty(tcx, args)).collect(),
        _ => pointee(t).into_iter().collect(),
    };
    let env = ty::TypingEnv::fully_monomorphized();
    types
        .into_iter()
        .map(|t| {
            tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
                .unwrap_or(t)
        })
        .collect()
}
// Levels of components searched: a finite chain of distinct types is far
// shorter, at about six per `Option<Box<_>>` link.
const COMPONENT_LEVELS: usize = 4096;
// Whether `t` holds or points to itself.
fn recursive<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<bool> {
    reaches(tcx, t, |component| component == t)
}
// Whether `t` holds or points to a type that `wanted` accepts. None if its
// components never repeat (`struct S<'a, T>(T, Option<&'a S<'a, (T, T)>>)`).
fn reaches<'tcx>(
    tcx: TyCtxt<'tcx>,
    t: Ty<'tcx>,
    wanted: impl Fn(Ty<'tcx>) -> bool,
) -> Option<bool> {
    let mut seen = std::collections::HashSet::new();
    let mut level = vec![t];
    for _ in 0..COMPONENT_LEVELS {
        if level.is_empty() {
            return Some(false);
        }
        level = level.iter().flat_map(|&t| components(tcx, t)).collect();
        if level.iter().any(|&t| wanted(t)) {
            return Some(true);
        }
        level.retain(|&t| seen.insert(t));
    }
    None
}
// The fields of a union that ESBMC's `union_type2t` represents exactly: its
// members overlap from offset 0 and its size is the largest member's, so only
// scalars, `()`, enums without fields and arrays, tuples, structs and unions of
// integers, `bool`s, `char`s and such enums are accepted, and only when rustc's
// layout has that size. A float inside one of these is not: the solver has one
// NaN, so its bits would not be kept.
fn union_fields<'tcx>(
    tcx: TyCtxt<'tcx>,
    t: Ty<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgsRef<'tcx>,
) -> Option<Vec<(String, Ty<'tcx>)>> {
    let env = ty::TypingEnv::fully_monomorphized();
    let size_of = |t| Some(tcx.layout_of(env.as_query_input(t)).ok()?.size.bytes());
    let repr = def.repr();
    if repr.pack.is_some() || repr.align.is_some() {
        return None;
    }
    let mut size = 0;
    let mut fields = Vec::new();
    for f in &def.non_enum_variant().fields {
        let ty = tcx
            .try_normalize_erasing_regions(env, ty::Unnormalized::new(f.ty(tcx, args)))
            .ok()?;
        let accepted = match ty.kind() {
            ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64) => true,
            ty::Tuple(ts) if ts.is_empty() => true,
            _ => discrete_data(tcx, ty, 0),
        };
        if !accepted {
            return None;
        }
        size = size.max(size_of(ty)?);
        fields.push((f.name.to_string(), ty));
    }
    (!fields.is_empty() && size_of(t)? == size).then_some(fields)
}
// Whether `t` is an integer (also one with a restricted range, as in `NonZero`
// and `Duration`), a `bool`, a `char`, an enum without fields or an array, tuple,
// struct or union of these that the frontend lays out as rustc does, with or
// without padding.
fn discrete_data<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, depth: u32) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let Ok(t) = tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new(t)) else {
        return false;
    };
    let inner = |t| depth < 32 && discrete_data(tcx, t, depth + 1);
    let sized = || {
        tcx.layout_of(env.as_query_input(t))
            .is_ok_and(|layout| !layout.is_zst())
    };
    match t.kind() {
        ty::Int(_) | ty::Uint(_) | ty::Bool | ty::Char => true,
        ty::Pat(base, _) | ty::Array(base, _) => inner(*base),
        ty::Tuple(ts) => sized() && ts.iter().all(inner),
        ty::Adt(def, _) if def.is_enum() => sized() && def.all_fields().next().is_none(),
        ty::Adt(..) if maybe_uninit(tcx, t) => false,
        ty::Adt(def, args) if def.is_union() => {
            def.all_fields()
                .all(|f| inner(f.ty(tcx, args)) || f.ty(tcx, args).is_unit())
                && union_fields(tcx, t, *def, args).is_some()
        }
        ty::Adt(def, args) if def.is_struct() => {
            sized()
                && !def.repr().packed()
                && def.all_fields().all(|f| inner(f.ty(tcx, args)))
                && rust_layout(tcx, t, 0)
        }
        _ => false,
    }
}
// Whether the crate defines a union that may have a float field.
fn float_union(tcx: TyCtxt<'_>) -> bool {
    tcx.hir_crate_items(()).definitions().any(|id| {
        tcx.def_kind(id) == rustc_hir::def::DefKind::Union
            && tcx.adt_def(id).all_fields().any(|f| {
                let t = tcx.type_of(f.did).instantiate_identity().skip_norm_wip();
                t.is_floating_point() || ty::TypeVisitableExt::has_param(&t)
            })
    })
}
// Whether a write to a `t` may store a float other than as a float or an array
// of floats, the only stores the C++ side gives a NaN its own bits in.
fn hides_float<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    match t.kind() {
        ty::Slice(inner) | ty::Array(inner, _) => hides_float(tcx, *inner),
        ty::Float(_) => false,
        _ => {
            let mut level = vec![t];
            for _ in 0..32 {
                if level.iter().any(|t| t.is_floating_point()) {
                    return true;
                }
                level = level
                    .iter()
                    .filter(|&&t| pointee(t).is_none() || matches!(t.kind(), ty::Slice(_)))
                    .flat_map(|&t| components(tcx, t))
                    .collect();
            }
            !level.is_empty()
        }
    }
}
// The first place where the crate makes a pointer that could write a float into
// a union, or see one outside it as a union, without the NaN handling of the
// C++ side.
struct HiddenFloats<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    found: Option<rustc_span::Span>,
}
impl<'tcx> rustc_middle::mir::visit::Visitor<'tcx> for HiddenFloats<'_, 'tcx> {
    fn visit_rvalue(&mut self, r: &Rvalue<'tcx>, at: rustc_middle::mir::Location) {
        if let Rvalue::Cast(kind, o, to) = r {
            let from = o.ty(&self.body.local_decls, self.tcx);
            // The pointer of a `Box` is transmuted out of it with its pointee.
            if (pointee(from).is_some() || from.is_integral())
                && !matches!(kind, CastKind::PointerCoercion(..))
                && pointee(*to) != pointee(from)
                && pointee(*to).is_some_and(|t| hides_float(self.tcx, t))
            {
                self.found.get_or_insert(self.body.source_info(at).span);
            }
        }
        self.super_rvalue(r, at);
    }
    fn visit_const_operand(
        &mut self,
        c: &rustc_middle::mir::ConstOperand<'tcx>,
        _: rustc_middle::mir::Location,
    ) {
        let ty::FnDef(id, args) = *c.const_.ty().kind() else {
            return;
        };
        if self.tcx.crate_name(id.krate).as_str() != "core" {
            return;
        }
        let types: Vec<_> = args.types().collect();
        let hidden = match (self.tcx.item_name(id).as_str(), types.as_slice()) {
            ("cast", [from, to]) => from != to && hides_float(self.tcx, *to),
            // Core copies these as bytes.
            ("write_unaligned" | "swap_with_slice" | "swap_nonoverlapping", [t]) => {
                t.is_floating_point() || hides_float(self.tcx, *t)
            }
            _ => false,
        };
        if hidden {
            self.found.get_or_insert(c.span);
        }
    }
}
fn unsafe_block(block: &rustc_hir::Block<'_>) -> bool {
    matches!(
        block.rules,
        rustc_hir::BlockCheckMode::UnsafeBlock(rustc_hir::UnsafeSource::UserProvided)
    )
}
// Whether the crate wrote an `unsafe` block, or an `unsafe fn`, in a body or,
// for a closure, around it.
struct UserUnsafe<'tcx> {
    tcx: TyCtxt<'tcx>,
    found: bool,
}
impl<'tcx> Visitor<'tcx> for UserUnsafe<'tcx> {
    type NestedFilter = rustc_middle::hir::nested_filter::OnlyBodies;
    fn maybe_tcx(&mut self) -> TyCtxt<'tcx> {
        self.tcx
    }
    fn visit_block(&mut self, block: &'tcx rustc_hir::Block<'tcx>) {
        self.found |= unsafe_block(block);
        intravisit::walk_block(self, block);
    }
}
fn user_unsafe(tcx: TyCtxt<'_>, id: DefId) -> bool {
    let Some(local) = id.as_local() else {
        return false;
    };
    let root = tcx.typeck_root_def_id(id);
    if matches!(tcx.def_kind(root), DefKind::Fn | DefKind::AssocFn)
        && tcx.fn_sig(root).skip_binder().safety().is_unsafe()
    {
        return true;
    }
    if root != id
        && tcx
            .hir_parent_iter(tcx.local_def_id_to_hir_id(local))
            .any(|(_, node)| matches!(node, rustc_hir::Node::Block(b) if unsafe_block(b)))
    {
        return true;
    }
    let Some(body) = tcx.hir_maybe_body_owned_by(local) else {
        return false;
    };
    let mut visitor = UserUnsafe { tcx, found: false };
    visitor.visit_body(body);
    visitor.found
}
// Whether `#[global_allocator]` generated the function: only the standard library may
// write the attribute behind this flag.
fn allocator_shim(tcx: TyCtxt<'_>, id: LocalDefId) -> bool {
    tcx.def_kind(id) == DefKind::Fn
        && tcx
            .codegen_fn_attrs(id)
            .flags
            .contains(CodegenFnAttrFlags::RUSTC_STD_INTERNAL_SYMBOL)
}
// Whether the crate has `unsafe` code.
fn crate_unsafe(tcx: TyCtxt<'_>) -> bool {
    tcx.hir_body_owners()
        .any(|id| !allocator_shim(tcx, id) && user_unsafe(tcx, id.to_def_id()))
}
// Whether the type `t` of std has an allocator other than `Global`, the only one that
// is lowered: as `malloc`, `realloc` and `free`. A `LinkedList` uses `&Global` too,
// which is accepted with `references`.
fn other_allocator<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, references: bool) -> bool {
    let global = |t: Ty<'tcx>| {
        t.ty_adt_def()
            .is_some_and(|a| tcx.is_lang_item(a.did(), LangItem::GlobalAlloc))
    };
    let ty::Adt(def, args) = t.kind() else {
        return false;
    };
    let is_allocator = |p: &&ty::GenericParamDef| {
        p.default_value(tcx)
            .and_then(|d| d.instantiate_identity().skip_normalization().as_type())
            .is_some_and(global)
    };
    let mut allocators = tcx
        .generics_of(def.did())
        .own_params
        .iter()
        .filter(is_allocator)
        .map(|p| args.type_at(p.index as usize));
    allocators.any(|a| !global(if references { a.peel_refs() } else { a }))
}
// Where the crate declares a `#[global_allocator]` that is not `System`, the default.
// Library allocations are lowered as `malloc` and never call the crate's allocator.
fn own_global_allocator(tcx: TyCtxt<'_>) -> Option<String> {
    if !tcx.has_global_allocator(LOCAL_CRATE) {
        return None;
    }
    // The attribute expands to functions that call the methods of `GlobalAlloc`.
    let shim = tcx.hir_body_owners().find(|&id| allocator_shim(tcx, id));
    let Some(shim) = shim else {
        return Some("an unknown place".into());
    };
    let calls = tcx.optimized_mir(shim).basic_blocks.iter();
    let system = calls
        .filter_map(|b| match &b.terminator().kind {
            TerminatorKind::Call { func, .. } => func.const_fn_def(),
            _ => None,
        })
        .filter_map(|(_, args)| args.types().next())
        .any(|t| {
            t.ty_adt_def()
                .is_some_and(|a| !a.did().is_local() && tcx.item_name(a.did()).as_str() == "System")
        });
    let span = tcx.def_span(shim).source_callsite();
    (!system).then(|| tcx.sess.source_map().span_to_diagnostic_string(span))
}
// Whether other code can name a function or static of the crate: by its symbol,
// by the bounds of its section, or through assembly, which may define symbols and
// refer to private items (`sym`).
fn exports_symbol(tcx: TyCtxt<'_>) -> bool {
    let exported = |id| {
        let attributes = tcx.codegen_fn_attrs(id);
        attributes.contains_extern_indicator() || attributes.link_section.is_some()
    };
    own_items(tcx).any(exported) || assembly(tcx).is_some()
}
// The functions with a body and the statics that the crate defines.
fn own_items(tcx: TyCtxt<'_>) -> impl Iterator<Item = LocalDefId> + '_ {
    let items = tcx.hir_crate_items(()).definitions();
    items.filter(move |&id| match tcx.def_kind(id) {
        _ if tcx.is_foreign_item(id) || allocator_shim(tcx, id) => false,
        DefKind::Fn | DefKind::AssocFn => tcx.is_mir_available(id),
        DefKind::Static { .. } => true,
        _ => false,
    })
}
// Where the crate has assembly.
fn assembly(tcx: TyCtxt<'_>) -> Option<LocalDefId> {
    let inline = |&id: &LocalDefId| {
        let function = matches!(tcx.def_kind(id), DefKind::Fn | DefKind::AssocFn)
            || tcx.is_closure_like(id.to_def_id());
        function
            && tcx.is_mir_available(id)
            && tcx
                .optimized_mir(id)
                .basic_blocks
                .iter()
                .any(|b| matches!(b.terminator().kind, TerminatorKind::InlineAsm { .. }))
    };
    let mut items = tcx.hir_crate_items(()).definitions();
    items
        .find(|&id| tcx.def_kind(id) == DefKind::GlobalAsm)
        .or_else(|| tcx.hir_body_owners().find(inline))
}
// Whether nothing but the crate gives the section a meaning. The C runtime runs the
// functions that others hold, such as `.init_array` or `__DATA,__mod_init_func`.
fn plain_section(name: &str) -> bool {
    let default = [".text", ".data", ".rodata", ".bss"].iter().any(|s| {
        name.strip_prefix(s)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('.'))
    });
    let custom = ["__DATA,", "__TEXT,"]
        .iter()
        .find_map(|segment| name.strip_prefix(segment))
        .unwrap_or(name);
    let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    default || !custom.starts_with("__") && custom.bytes().all(word)
}
// Whether code outside the crate may call or read the symbol: a library crate declares
// it, rustc generates calls of it, or the name starts with the `__` that C reserves.
fn library_symbol(tcx: TyCtxt<'_>, name: &str) -> bool {
    const FLOAT: &str = "fmod fma floor ceil trunc round roundeven rint fmin fmax sin \
                         cos sincos exp exp2 exp10 ldexp log log2 log10 pow";
    let float = |n: &str| FLOAT.split(' ').any(|f| f == n);
    name.starts_with("__")
        || name == "bcmp"
        || float(name)
        || name.strip_suffix('f').is_some_and(float)
        || tcx.crates(()).iter().any(|&krate| {
            tcx.foreign_modules(krate)
                .values()
                .flat_map(|module| &module.foreign_items)
                .any(|&item| {
                    matches!(tcx.def_kind(item), DefKind::Fn | DefKind::Static { .. })
                        && static_symbol(tcx, item) == name
                })
        })
}
// The entry point, if std may run code of the crate on its result: `Termination::report`,
// or the `Debug` impl or the destructor of an error.
fn reported_by_crate(tcx: TyCtxt<'_>) -> Option<LocalDefId> {
    let id = tcx.entry_fn(())?.0;
    let result = tcx.fn_sig(id).instantiate_identity().skip_binder().output();
    if result.is_unit() || result.is_never() {
        return None;
    }
    let written = |of: DefId| {
        let mut impls = tcx.local_trait_impls(of).iter();
        impls.any(|i| !tcx.is_automatically_derived(i.to_def_id()))
    };
    let env = ty::TypingEnv::fully_monomorphized();
    let dropped = result.needs_drop(tcx, env) && tcx.lang_items().drop_trait().is_some_and(written);
    let traits = [
        tcx.lang_items().termination(),
        tcx.get_diagnostic_item(rustc_span::sym::Debug),
    ];
    (dropped || traits.into_iter().flatten().any(written)).then(|| id.expect_local())
}
// Why code of the crate may run that `main` does not call, if it may: before or after
// `main`, or in place of a function that the lowering takes for the library's.
fn runs_outside_main(tcx: TyCtxt<'_>) -> Option<String> {
    let reject = |what: &str, id: LocalDefId| {
        let at = tcx
            .sess
            .source_map()
            .span_to_diagnostic_string(tcx.def_span(id));
        Some(format!("unsupported Rust {what} at {at}"))
    };
    if let Some(id) = assembly(tcx) {
        return reject("assembly", id);
    }
    if let Some(id) = reported_by_crate(tcx) {
        return reject("result of `main`", id);
    }
    own_items(tcx).find_map(|id| {
        let attributes = tcx.codegen_fn_attrs(id);
        let section = attributes.link_section;
        if section.is_some_and(|name| !plain_section(name.as_str())) {
            return reject("link section", id);
        }
        // Only an exported item is sure not to be generic, and so to have one symbol.
        if !attributes.contains_extern_indicator() {
            return None;
        }
        // LLVM drops the `\x01` that keeps it from mangling a name.
        let name = static_symbol(tcx, id.to_def_id()).trim_start_matches('\x01');
        if library_symbol(tcx, name) {
            return reject(&format!("definition of library symbol `{name}`"), id);
        }
        None
    })
}
// Whether a raw pointer or `NonNull` is named in the type `t`.
fn holds_raw_pointer(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    let mut types = t.walk().filter_map(|arg| arg.as_type());
    types.any(|t| {
        t.is_raw_ptr()
            || matches!(t.kind(), ty::Adt(def, _)
                if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))
    })
}
// Whether an expression or binding of the crate, also one that is coerced, has a
// type with a raw pointer in it, or is a function with one in its signature. Safe
// code can compare its address with that of another object.
fn crate_raw_pointers(tcx: TyCtxt<'_>) -> bool {
    let holds = |t: Ty<'_>| holds_raw_pointer(tcx, t);
    let leads = |t: Ty<'_>| {
        holds(t)
            || t.walk()
                .filter_map(|arg| arg.as_type())
                .any(|t| match t.kind() {
                    ty::FnDef(def, _) => {
                        let signature = tcx.fn_sig(*def).skip_binder().skip_binder();
                        signature.inputs_and_output.iter().any(holds)
                    }
                    _ => false,
                })
    };
    tcx.hir_body_owners().any(|id| {
        let results = tcx.typeck(id);
        let types = results.node_types().items_in_stable_order();
        let adjustments = results.adjustments().items_in_stable_order();
        types.iter().any(|(_, t)| leads(**t))
            || adjustments
                .iter()
                .flat_map(|(_, list)| list.iter())
                .any(|adjustment| holds(adjustment.target))
    })
}
// Whether the crate could observe that a growing hash table moves its entries.
fn entries_move(tcx: TyCtxt<'_>) -> bool {
    // A driver process compiles one crate.
    static MOVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MOVE.get_or_init(|| crate_unsafe(tcx) || crate_raw_pointers(tcx))
}
// Whether the crate could read the bytes of an object through a raw pointer.
fn reads_memory(tcx: TyCtxt<'_>) -> bool {
    static READS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *READS.get_or_init(|| crate_unsafe(tcx) && crate_raw_pointers(tcx))
}
// Whether `t` is `BuildHasherDefault`, whose hasher it returns.
fn default_hasher<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    match t.kind() {
        ty::Adt(def, args)
            if tcx.crate_name(def.did().krate).as_str() == "core"
                && tcx.item_name(def.did()).as_str() == "BuildHasherDefault" =>
        {
            Some(args.type_at(0))
        }
        _ => None,
    }
}
// Whether an expression or binding of the crate has a type with `BuildHasherDefault`
// in it. One named only through an associated type is not found, and
// `model_instance` rejects a map with it.
fn names_hasher(tcx: TyCtxt<'_>) -> bool {
    static NAMES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NAMES.get_or_init(|| {
        tcx.hir_body_owners().any(|id| {
            let types = tcx.typeck(id).node_types().items_in_stable_order();
            types.iter().any(|(_, t)| {
                t.walk()
                    .filter_map(|arg| arg.as_type())
                    .any(|t| default_hasher(tcx, t).is_some())
            })
        })
    })
}
// Whether a call of `root` always has the same outcome for equal arguments and leaves
// no trace: it reads no static that can change, no address and no unknown value.
fn pure_call<'tcx>(tcx: TyCtxt<'tcx>, root: ty::Instance<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let pointer = |t: Ty<'tcx>| t.is_any_ptr();
    let leads = |t: Ty<'tcx>| pointer(t) || reaches(tcx, t, pointer) != Some(false);
    let shared = |t: Ty<'tcx>| {
        let cell = |t: Ty<'tcx>| matches!(t.kind(), ty::Adt(def, _) if def.is_unsafe_cell());
        cell(t) || reaches(tcx, t, cell) != Some(false)
    };
    let mut seen = std::collections::HashSet::from([root]);
    let mut work = vec![root];
    while let Some(instance) = work.pop() {
        if matches!(instance.def, ty::InstanceKind::Intrinsic(_)) {
            // Its arguments are functions that it calls.
            if tcx.item_name(instance.def_id()).as_str() == "const_eval_select" {
                return false;
            }
            continue;
        }
        // The iterator of a slice compares pointers into that slice, and keeps a count
        // instead of its end if the elements are zero-sized.
        let iterates = tcx.crate_name(instance.def_id().krate).as_str() == "core"
            && tcx
                .def_path(instance.def_id())
                .to_string_no_crate_verbose()
                .starts_with("::slice::iter::");
        // The `any_*` functions return a constant in `runtime.rs`.
        if matches!(instance.def, ty::InstanceKind::Virtual(..))
            || tcx.crate_name(instance.def_id().krate).as_str() == "esbmc"
            || matches!(instance.def, ty::InstanceKind::Item(def) if !tcx.is_mir_available(def))
        {
            return false;
        }
        let body = instance.instantiate_mir_and_normalize_erasing_regions(
            tcx,
            env,
            ty::EarlyBinder::bind(tcx.instance_mir(instance.def).clone()),
        );
        if body.local_decls.iter().any(|decl| shared(decl.ty)) {
            return false;
        }
        let ty_of = |op: &Operand<'tcx>| op.ty(&body.local_decls, tcx);
        for block in body.basic_blocks.iter() {
            for statement in &block.statements {
                let StatementKind::Assign(assignment) = &statement.kind else {
                    continue;
                };
                let known = match &assignment.1 {
                    Rvalue::Cast(CastKind::PointerExposeProvenance, ..)
                    | Rvalue::ThreadLocalRef(_) => false,
                    Rvalue::Cast(CastKind::Transmute, op, to) => {
                        iterates || !leads(ty_of(op)) || leads(*to)
                    }
                    // The bytes of a pointer hold its address.
                    Rvalue::Cast(CastKind::PtrToPtr, op, to) => {
                        let pointee = |t: Ty<'tcx>| t.builtin_deref(true).is_some_and(leads);
                        !pointee(ty_of(op)) || pointee(*to)
                    }
                    Rvalue::BinaryOp(op, operands) => {
                        iterates || *op == BinOp::Offset || !pointer(ty_of(&operands.0))
                    }
                    _ => true,
                };
                if !known {
                    return false;
                }
            }
            let next = match &block.terminator().kind {
                TerminatorKind::InlineAsm { .. } => return false,
                TerminatorKind::Drop { place, .. } => {
                    let t = place.ty(&body.local_decls, tcx).ty;
                    if !t.needs_drop(tcx, env) {
                        continue;
                    }
                    ty::Instance::resolve_drop_in_place(tcx, t)
                }
                TerminatorKind::Call { func, target, .. } => {
                    let &ty::FnDef(def, args) = ty_of(func).kind() else {
                        return false;
                    };
                    // A panic ends the run. core's checks of its preconditions look at
                    // addresses, but only to decide whether to panic.
                    if target.is_none() && !def.is_local()
                        || !def.is_local() && tcx.item_name(def).as_str() == "precondition_check"
                    {
                        continue;
                    }
                    match ty::Instance::try_resolve(tcx, env, def, args) {
                        Ok(Some(callee)) => callee,
                        _ => return false,
                    }
                }
                _ => continue,
            };
            if seen.insert(next) {
                work.push(next);
            }
        }
        let mut constants = PureConstants { tcx, pure: true };
        rustc_middle::mir::visit::Visitor::visit_body(&mut constants, &body);
        if !constants.pure {
            return false;
        }
    }
    true
}
// Finds constants that are or may hold the address of a static whose value can change.
struct PureConstants<'tcx> {
    tcx: TyCtxt<'tcx>,
    pure: bool,
}
impl<'tcx> rustc_middle::mir::visit::Visitor<'tcx> for PureConstants<'tcx> {
    fn visit_const_operand(
        &mut self,
        constant: &rustc_middle::mir::ConstOperand<'tcx>,
        _: rustc_middle::mir::Location,
    ) {
        let tcx = self.tcx;
        let holds_raw = |t: Ty<'tcx>| {
            t.is_raw_ptr() || reaches(tcx, t, |t| t.is_raw_ptr()) != Some(false)
        };
        self.pure &= match constant.check_static_ptr(tcx) {
            Some(id) => {
                let env = ty::TypingEnv::fully_monomorphized();
                let t = tcx.type_of(id).instantiate_identity().skip_normalization();
                !tcx.is_mutable_static(id)
                    && !tcx.is_foreign_item(id)
                    && t.is_freeze(tcx, env)
                    && !holds_raw(t)
            }
            None => {
                let t = constant.const_.ty();
                matches!(t.kind(), ty::FnDef(..)) || !holds_raw(t)
            }
        };
    }
}
// Whether the model of a map may have the hasher `s` for keys and lookups of the types
// `keys`: `RandomState`, or `BuildHasherDefault` of std's hasher or of one
// of the crate that gives equal keys the same hash. How often it runs must not be
// observable either, as the model does not run it when std moves the entries.
fn models_hasher<'tcx>(tcx: TyCtxt<'tcx>, s: Ty<'tcx>, keys: &[Ty<'tcx>]) -> bool {
    if std_hasher(tcx, s) {
        return default_hasher(tcx, s).is_none() || names_hasher(tcx);
    }
    let Some(hash_one) = names_hasher(tcx)
        .then(|| tcx.get_diagnostic_item(rustc_span::sym::BuildHasher))
        .flatten()
        .and_then(|t| {
            let mut items = tcx.associated_items(t).in_definition_order();
            let hash_one = items.find(|item| item.name().as_str() == "hash_one")?;
            Some(hash_one.def_id)
        })
    else {
        return false;
    };
    default_hasher(tcx, s).is_some()
        && keys.iter().all(|&key| {
            let key = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, key);
            let args = tcx.mk_args(&[s.into(), key.into()]);
            pure_call(tcx, ty::Instance::new_raw(hash_one, args))
        })
}
// Whether `s` is `RandomState`, or `BuildHasherDefault` of std's hasher. Neither panics.
fn std_hasher<'tcx>(tcx: TyCtxt<'tcx>, s: Ty<'tcx>) -> bool {
    let named = |t: Ty<'tcx>, name| {
        matches!(t.kind(), ty::Adt(def, _)
            if tcx.def_path_str(def.did()) == name)
    };
    named(s, "std::hash::RandomState")
        || default_hasher(tcx, s).is_some_and(|h| named(h, "std::hash::DefaultHasher"))
}
// The size of a local, static or box of type t, or 0 if a pointer into it may
// lie at another offset than in Rust, or if it is zero-sized.
fn extent<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> usize {
    if !rust_layout(tcx, t, 0) {
        return 0;
    }
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(env.as_query_input(t))
        .map_or(0, |layout| layout.size.bytes_usize())
}
// Records that no other live object is in the first `size` bytes of `object`.
fn extent_of(object: FfiOperand, size: usize) -> Statement {
    Statement {
        op: Op::Extent,
        lhs: object,
        variant: size,
        ..Default::default()
    }
}
// The locals whose address a body takes.
fn borrowed_locals(body: &Body<'_>) -> Vec<bool> {
    let mut borrowed = vec![false; body.local_decls.len()];
    for s in body.basic_blocks.iter().flat_map(|bb| &bb.statements) {
        if let StatementKind::Assign(pair) = &s.kind {
            if let Rvalue::Ref(_, _, p) | Rvalue::RawPtr(_, p) = &pair.1 {
                borrowed[p.local.as_usize()] |= !p.is_indirect();
            }
        }
    }
    borrowed
}
// Whether a local is the environment of a closure whose captured variables are
// all immutable. A capture by reference is not writable itself. An environment
// the body borrows mutably may be overwritten as a whole.
fn immutable_captures<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    local: rustc_middle::mir::Local,
) -> bool {
    let ty::Closure(id, _) = body.local_decls[local].ty.kind() else {
        return false;
    };
    let Some(id) = id.as_local() else {
        return false;
    };
    let mutably_borrowed =
        body.basic_blocks
            .iter()
            .flat_map(|bb| &bb.statements)
            .any(|s| match &s.kind {
                StatementKind::Assign(pair) => match &pair.1 {
                    Rvalue::Ref(_, BorrowKind::Mut { .. }, p)
                    | Rvalue::RawPtr(RawPtrKind::Mut, p) => p.local == local && !p.is_indirect(),
                    _ => false,
                },
                _ => false,
            });
    !mutably_borrowed
        && tcx.closure_captures(id).iter().all(|capture| {
            capture.mutability.is_not()
                || matches!(capture.info.capture_kind, ty::UpvarCapture::ByRef(_))
        })
}
// The immutable variables that a closure of the crate captured by value, as
// places in the environment its body gets. Only drop glue may write them, and
// only in a body that owns the environment.
fn frozen_captures<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    instance: ty::Instance<'tcx>,
) -> Vec<Place<'tcx>> {
    let closure = match instance.def {
        // An `async` body is closure-like too, but gets its environment pinned.
        ty::InstanceKind::Item(id) if tcx.is_closure_like(id) && !tcx.is_coroutine(id) => {
            id.as_local()
        }
        _ => None,
    };
    let Some(closure) = closure else {
        return Vec::new();
    };
    let env = ty::TypingEnv::fully_monomorphized();
    let environment = rustc_middle::mir::Local::from_usize(1);
    let borrowed = body.local_decls[environment].ty.is_ref();
    let mut place = Place::from(environment);
    if borrowed {
        place = tcx.mk_place_deref(place);
    }
    let types = instance.args.as_closure().upvar_tys();
    std::iter::zip(tcx.closure_captures(closure), types)
        .enumerate()
        .filter_map(|(i, (capture, t))| {
            (capture.mutability.is_not()
                && matches!(capture.info.capture_kind, ty::UpvarCapture::ByValue)
                && t.is_freeze(tcx, env)
                && !holds_map(tcx, t)
                && (borrowed || !t.needs_drop(tcx, env)))
            .then(|| tcx.mk_place_field(place, i.into(), t))
        })
        .collect()
}
// The borrowed locals a statement or call moves a value out of.
struct MovedOut<'a>(&'a [bool], Vec<rustc_middle::mir::Local>);
impl<'tcx> rustc_middle::mir::visit::Visitor<'tcx> for MovedOut<'_> {
    fn visit_operand(&mut self, operand: &Operand<'tcx>, _: Location) {
        if let Operand::Move(p) = operand {
            if !p.is_indirect() && self.0[p.local.as_usize()] {
                self.1.push(p.local);
            }
        }
    }
}
// Code of std and alloc that repeats a weak compare-exchange until it succeeds.
#[derive(Clone, Copy, PartialEq)]
enum RetryLoop {
    RwLock,
    Arc,
}
// The loop that `instance`, called by the function `caller` of `ids`, is part of,
// with no code of the crate between them. A spurious failure of a weak
// compare-exchange only adds a retry there, so it is not modelled (it would make
// the loop unbounded). `Arc` is `Arc::downgrade` and `sync::Weak::upgrade`.
fn retry_loop<'tcx>(
    tcx: TyCtxt<'tcx>,
    ids: &Instances<'tcx>,
    mut instance: ty::Instance<'tcx>,
    mut caller: usize,
) -> Option<RetryLoop> {
    // The first function of `ids` is the crate's `main`.
    while !instance.def_id().is_local() {
        // A method of a trait impl is `<RwLockWriteGuard<'_, T> as Drop>::drop`.
        let path = tcx.def_path_str(instance.def_id());
        let path = path.trim_start_matches('<');
        if path.starts_with("std::sys::sync::rwlock::") || path.starts_with("std::sync::RwLock") {
            return Some(RetryLoop::RwLock);
        }
        // `alloc::` in a `no_std` crate.
        let path = path
            .trim_start_matches("std::")
            .trim_start_matches("alloc::");
        if path.starts_with("sync::Arc::<T, A>::downgrade")
            || path.starts_with("sync::Weak::<T, A>::upgrade")
        {
            return Some(RetryLoop::Arc);
        }
        (instance, caller, _) = ids[caller];
    }
    None
}
// The index of `new` in `ids`. Calls made by one repetition of a macro have the
// same span, and the body of a weak compare-exchange depends on its `retry_loop`.
fn known_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    ids: &Instances<'tcx>,
    new: (ty::Instance<'tcx>, usize, Option<rustc_span::Span>),
) -> Option<usize> {
    let retries = |f, caller| retry_loop(tcx, ids, f, caller);
    ids.iter().position(|&(f, caller, entry)| {
        (f, entry) == (new.0, new.2) && retries(f, caller) == retries(new.0, new.1)
    })
}
struct Lower<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    locals: Vec<(usize, Option<usize>)>,
    arena: std::cell::RefCell<Arena>,
    types: std::cell::RefCell<&'a mut Types<'tcx>>,
    // Locals holding aggregate constants, numbered after the MIR locals, and
    // the statements that build them before the statement that reads them.
    temps: std::cell::RefCell<Vec<Local>>,
    first_temp: usize,
    pending: std::cell::RefCell<Vec<Statement>>,
    // Set for a core function: the crate's call that entered core.
    entry: Option<rustc_span::Span>,
    // The crate wrote `unsafe` in this body, so its operations are restricted.
    user_unsafe: bool,
    // A body of the crate, whose storage statements are lowered.
    track_storage: bool,
    // The crate has `unsafe` code: a reference taken through a raw pointer,
    // in the crate or in core, is checked.
    crate_unsafe: bool,
    borrowed: Vec<bool>,
    // The function instances found so far, and the one being lowered.
    ids: std::cell::RefCell<&'a mut Instances<'tcx>>,
    index: usize,
}
// Each instance, the index of the function that first called it and, for a
// core function, the crate's call that entered core.
type Instances<'tcx> = Vec<(ty::Instance<'tcx>, usize, Option<rustc_span::Span>)>;
// A trait whose `dyn` values the frontend lowers: a crate-local trait, or a
// trait of core, in `core::fmt` only those of `FORMATS`. A `dyn FnOnce` is
// called by value: the call passes the fat pointer of the unsized operand
// `move *p`.
fn dyn_trait(tcx: TyCtxt<'_>, id: DefId) -> bool {
    id.is_local()
        || (tcx.crate_name(id.krate).as_str() == "core"
            && (tcx.item_name(tcx.parent(id)).as_str() != "fmt"
                || FORMATS
                    .iter()
                    .any(|format| format.1 == tcx.item_name(id).as_str())))
}
// A `dyn` type the frontend lowers. One of auto traits only (`dyn Send`) has
// no methods: its tag selects the drop glue.
fn dyn_object(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Dynamic(predicates, ..)
        if predicates.principal_def_id().is_none_or(|id| dyn_trait(tcx, id)))
}
// Whether `concrete` is a pointer or box to a dyn value whose coercion to
// `object` (`&f` for `f: &dyn Fn()`) makes the dispatcher call itself through
// core's forwarding impl, which symex unwinds without bound. A `dyn` of auto
// traits only has no method to forward.
fn forwards_dyn(concrete: Ty<'_>, object: Ty<'_>) -> bool {
    matches!(object.kind(), ty::Dynamic(predicates, ..) if predicates.principal_def_id().is_some())
        && concrete
            .builtin_deref(true)
            .or_else(|| concrete.boxed_ty())
            .is_some_and(|p| p.is_trait())
}
// The trait whose impl for `Box` in alloc holds the method `def`.
fn box_impl_trait(tcx: TyCtxt<'_>, def: DefId) -> Option<DefId> {
    let implementor = tcx.type_of(tcx.impl_of_assoc(def)?).instantiate_identity();
    (tcx.crate_name(def.krate).as_str() == "alloc" && implementor.skip_normalization().is_box())
        .then(|| tcx.trait_of_assoc(tcx.trait_item_of(def)?))?
}
// Iterator and comparison methods of `Box<T>`, which call `T`'s through the box.
fn box_forwarding_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    box_impl_trait(tcx, def).is_some_and(|t| {
        matches!(
            tcx.item_name(t).as_str(),
            "Iterator"
                | "DoubleEndedIterator"
                | "ExactSizeIterator"
                | "PartialEq"
                | "PartialOrd"
                | "Ord"
        )
    })
}
// The `Debug` or `Display` impl of a type of alloc, which calls that of its contents.
fn format_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.trait_item_of(def).is_some_and(|method| {
        matches!(
            tcx.def_path_str(method).as_str(),
            "std::fmt::Debug::fmt" | "std::fmt::Display::fmt"
        )
    })
}
// A crate-local function, or a core function whose MIR rustc exports;
// intrinsics have none, or a fallback body a backend may replace. std's
// inherent `f32`/`f64` methods forward to core or to an intrinsic.
fn lowerable(tcx: TyCtxt<'_>, def: ty::InstanceKind<'_>) -> bool {
    // `Clone` of a tuple, closure, fn item or fn pointer: rustc builds the MIR.
    if matches!(def, ty::InstanceKind::CloneShim(..)) {
        return true;
    }
    let ty::InstanceKind::Item(def) = def else {
        return false;
    };
    let float_method = || {
        tcx.inherent_impl_of_assoc(def).is_some_and(|i| {
            let self_ty = tcx.type_of(i).instantiate_identity();
            self_ty.skip_normalization().is_floating_point()
        })
    };
    def.is_local()
        || constructor(tcx, def)
        || string_clone_method(tcx, def)
        || string_drain_method(tcx, def, &["drop", "size_hint", "as_str"])
        || string_retain_guard_drop(tcx, def)
        || box_error_from_text(tcx, def)
        || forwarded_error(tcx, def).is_some()
        || str_searcher_new(tcx, def)
        || body_model(tcx, def).is_some()
        || utf16_error(tcx, def)
        || once_model(tcx, def).is_some()
        || errno_kind(tcx, def)
        || tcx.is_diagnostic_item(rustc_span::sym::box_new, def)
        || ((tcx.is_mir_available(def) || ctfe_only(tcx, def))
            && tcx.intrinsic(def).is_none()
            && match tcx.crate_name(def.krate).as_str() {
                "core" => true,
                "esbmc" => runtime_model(tcx, def),
                "std" => {
                    float_method()
                        || sync_item(tcx, def)
                        || thread_local_item(tcx, def)
                        || io_item(tcx, def)
                        || tcx.def_path_str(def).starts_with("<std::process::ExitCode as ")
                }
                // `Box<F>`'s `Fn` and `FnMut` impls call F's through the box.
                "alloc" => {
                    tcx.trait_item_of(def)
                        .and_then(|m| tcx.trait_of_assoc(m))
                        .is_some_and(|t| tcx.fn_trait_kind_from_def_id(t).is_some())
                        || format_method(tcx, def)
                        || box_forwarding_method(tcx, def)
                        || vec_method(tcx, def)
                        || collection_item(tcx, def)
                        || btree_item(tcx, def)
                        || rc_item(tcx, def)
                        || box_raw_item(tcx, def)
                        || box_init_item(tcx, def)
                        || boxed_slice_item(tcx, def)
                        || thin_box_item(tcx, def)
                        || box_drop_method(tcx, def)
                        || box_error_from(tcx, def)
                        || vec_macro_helper(tcx, def)
                        || vec_iterator_item(tcx, def)
                        || vec_drain_item(tcx, def)
                        || string_drain_method(tcx, def, &["next", "next_back", "last"])
                        || string_helper(tcx, def)
                        || slice_sort_item(tcx, def)
                        || slice_join_item(tcx, def)
                        || str_builder_item(tcx, def)
                        || cow_item(tcx, def)
                        || global_allocator_function(tcx, def)
                }
                _ => false,
            })
}
// The item of `runtime.rs` at `path`.
fn runtime_item(tcx: TyCtxt<'_>, path: &[&str]) -> Option<DefId> {
    let mut crates = tcx.crates(()).iter();
    let runtime = crates.find(|&&krate| tcx.crate_name(krate).as_str() == "esbmc")?;
    path.iter().try_fold(runtime.as_def_id(), |parent, name| {
        if tcx.def_kind(parent) == DefKind::Trait {
            let mut items = tcx.associated_items(parent).in_definition_order();
            return Some(items.find(|item| item.name().as_str() == *name)?.def_id);
        }
        let mut children = tcx.module_children(parent).iter();
        let child = children.find(|child| child.ident.name.as_str() == *name)?;
        child.res.opt_def_id()
    })
}
// The modules of `runtime.rs` that model hash tables, each with that of its sets.
const HASH_MODELS: [[&str; 2]; 4] = [
    ["collections", "set"],
    ["moving_collections", "set"],
    ["hashed_collections", "set"],
    ["moving_hashed_collections", "set"],
];
// Whether `def` is the enum that stands for a bucket of a hash table.
fn is_bucket(tcx: TyCtxt<'_>, def: DefId) -> bool {
    HASH_MODELS
        .iter()
        .any(|[module, _]| runtime_item(tcx, &[module, "Slot"]) == Some(def))
}
// Whether `def` is `esbmc::requires` or `esbmc::ensures`.
fn contract_clause(tcx: TyCtxt<'_>, def: DefId) -> bool {
    !def.is_local()
        && matches!(
            tcx.def_path_str(def).as_str(),
            "esbmc::requires" | "esbmc::ensures"
        )
}
fn monomorphic_body<'tcx>(tcx: TyCtxt<'tcx>, instance: ty::Instance<'tcx>) -> Body<'tcx> {
    instance.instantiate_mir_and_normalize_erasing_regions(
        tcx,
        ty::TypingEnv::fully_monomorphized(),
        ty::EarlyBinder::bind(instance_body(tcx, instance.def)),
    )
}
// Makes room for a parameter after the last one.
struct ShiftLocals<'tcx> {
    tcx: TyCtxt<'tcx>,
    arg_count: usize,
}
impl<'tcx> rustc_middle::mir::visit::MutVisitor<'tcx> for ShiftLocals<'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }
    fn visit_local(
        &mut self,
        local: &mut rustc_middle::mir::Local,
        _: rustc_middle::mir::visit::PlaceContext,
        _: Location,
    ) {
        if local.as_usize() > self.arg_count {
            *local = rustc_middle::mir::Local::from_usize(local.as_usize() + 1);
        }
    }
}
// The parameters with a destructor that a block reads or, unless `read`, moves.
struct DroppedParameter<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    read: bool,
    found: bool,
}
impl<'tcx> rustc_middle::mir::visit::Visitor<'tcx> for DroppedParameter<'_, 'tcx> {
    fn visit_local(
        &mut self,
        local: rustc_middle::mir::Local,
        context: rustc_middle::mir::visit::PlaceContext,
        _: Location,
    ) {
        use rustc_middle::mir::visit::{NonMutatingUseContext, PlaceContext};
        let moved = context == PlaceContext::NonMutatingUse(NonMutatingUseContext::Move);
        let env = ty::TypingEnv::fully_monomorphized();
        self.found |= (1..=self.body.arg_count).contains(&local.as_usize())
            && (self.read || moved)
            && self.body.local_decls[local].ty.needs_drop(self.tcx, env);
    }
}
// The body of the function that tells whether the clause `clause` of `function` holds. Its
// parameters are those of `function` and, for `ensures`, the result. It builds the closure
// with the statements `function` does, which only read the parameters, and calls it.
fn clause_body<'tcx>(
    tcx: TyCtxt<'tcx>,
    function: ty::Instance<'tcx>,
    clause: ty::Instance<'tcx>,
) -> Result<Body<'tcx>, String> {
    let mut body = monomorphic_body(tcx, function);
    let fail = |span, reason: &str| {
        Err(format!(
            "unsupported Rust contract clause {reason} at {}",
            tcx.sess.source_map().span_to_diagnostic_string(span)
        ))
    };
    let named = |local: rustc_middle::mir::Local| {
        body.var_debug_info.iter().any(|info| {
            matches!(info.value, VarDebugInfoContents::Place(place) if place.local == local)
        })
    };
    let mut id = START_BLOCK;
    let (mut block, mut closure) = loop {
        let block = &body.basic_blocks[id];
        let TerminatorKind::Call {
            func,
            args,
            target: Some(target),
            ..
        } = &block.terminator().kind
        else {
            return fail(block.terminator().source_info.span, LATE_CLAUSE);
        };
        let &ty::FnDef(callee, callee_args) = func.ty(&body.local_decls, tcx).kind() else {
            return fail(block.terminator().source_info.span, LATE_CLAUSE);
        };
        let effect = block.statements.iter().find(|s| match &s.kind {
            StatementKind::Assign(pair) => {
                let place = pair.0;
                !place.projection.is_empty()
                    || place.local.as_usize() <= body.arg_count
                    || named(place.local)
            }
            StatementKind::SetDiscriminant { .. } | StatementKind::Intrinsic(_) => true,
            _ => false,
        });
        if let Some(statement) = effect {
            return fail(statement.source_info.span, LATE_CLAUSE);
        }
        if !contract_clause(tcx, callee) {
            return fail(block.terminator().source_info.span, LATE_CLAUSE);
        }
        if (callee, callee_args) == (clause.def_id(), clause.args) {
            break (block.clone(), args.to_vec());
        }
        id = *target;
    };
    let source_info = block.terminator().source_info;
    let span = source_info.span;
    let ensures = clause.args.types().count() == 2;
    let mut dropped = DroppedParameter {
        tcx,
        body: &body,
        read: ensures,
        found: false,
    };
    rustc_middle::mir::visit::Visitor::visit_basic_block_data(&mut dropped, id, &block);
    if dropped.found {
        return fail(span, "that reads a parameter dropped before the check");
    }
    let result = body.return_ty();
    if ensures && clause.args.type_at(0) != result {
        return fail(span, "on a type other than that of the result");
    }
    body.var_debug_info.clear();
    if ensures {
        let mut shift = ShiftLocals {
            tcx,
            arg_count: body.arg_count,
        };
        use rustc_middle::mir::visit::MutVisitor;
        shift.visit_basic_block_data(START_BLOCK, &mut block);
        let location = Location::START;
        for argument in &mut closure {
            shift.visit_operand(&mut argument.node, location);
        }
        body.arg_count += 1;
        let parameter = rustc_middle::mir::Local::from_usize(body.arg_count);
        body.local_decls
            .raw
            .insert(body.arg_count, LocalDecl::new(result, span));
        let erased = tcx.lifetimes.re_erased;
        let reference = body
            .local_decls
            .push(LocalDecl::new(Ty::new_imm_ref(tcx, erased, result), span));
        block.statements.push(rustc_middle::mir::Statement::new(
            source_info,
            StatementKind::Assign(Box::new((
                reference.into(),
                Rvalue::Ref(erased, BorrowKind::Shared, parameter.into()),
            ))),
        ));
        closure.push(rustc_span::Spanned {
            node: Operand::Copy(reference.into()),
            span,
        });
    }
    body.local_decls[RETURN_PLACE].ty = tcx.types.bool;
    let evaluate = runtime_item(tcx, &["contract", tcx.item_name(clause.def_id()).as_str()]);
    let end = BasicBlock::from_usize(1);
    block.terminator_mut().kind = TerminatorKind::Call {
        func: Operand::function_handle(tcx, evaluate.unwrap(), clause.args, span),
        args: closure.into(),
        destination: RETURN_PLACE.into(),
        target: Some(end),
        unwind: UnwindAction::Continue,
        call_source: CallSource::Normal,
        fn_span: span,
    };
    let mut last = block.clone();
    last.statements.clear();
    last.terminator_mut().kind = TerminatorKind::Return;
    body.basic_blocks_mut().raw = vec![block, last];
    Ok(body)
}
const LATE_CLAUSE: &str = "that other code of its function precedes";
// A function of `runtime.rs` with a body to lower, unlike `any_*` and `assume`.
fn runtime_model(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    [
        "::format::",
        "::contract::",
        "::collections::",
        "::moving_collections::",
        "::hashed_collections::",
        "::moving_hashed_collections::",
        "::tables::",
        "::utf16::",
        "::cow::",
        "::counted::",
        "::rotation::",
        "::equality::",
        "::boxed_str::",
        "::strings::",
        "::locks::",
        "::once::",
        "::ranges::",
        "::utf8::",
    ]
    .iter()
    .any(|module| path.starts_with(module))
}
// The body in `runtime.rs` of `def`: a lookup in a Unicode table of core, or a function
// of alloc or std for which rustc exports no MIR: a method of `String` that decodes
// UTF-16, `+=` of a `Cow<str>`, its conversion to a `String`, `clone` or `default` of a
// `Box<str>`, `try_reserve`, the layout of the allocation of an `Rc` or `Arc`,
// `process::exit` or `abort`, or the `Display` impl of an error.
fn body_model(tcx: TyCtxt<'_>, def: DefId) -> Option<DefId> {
    // The crate may name its own modules as std does.
    if def.is_local() {
        return None;
    }
    let path = tcx.def_path_str(def);
    if let Some(lookup) = path.strip_prefix("core::unicode::unicode_data::") {
        let class = match lookup {
            "alphabetic::lookup_slow" => "alphabetic",
            "n::lookup_slow" => "numeric",
            // These have MIR, but its bit sets are slow with Z3 for a symbolic `char`.
            "lowercase::lookup" => "lowercase",
            "uppercase::lookup" => "uppercase",
            _ => return None,
        };
        return runtime_item(tcx, &["unicode", class]);
    }
    match path.as_str() {
        "<std::borrow::Cow<'a, str> as std::ops::AddAssign<&'a str>>::add_assign" => {
            return runtime_item(tcx, &["cow", "add_text"]);
        }
        "<std::borrow::Cow<'a, str> as std::ops::AddAssign>::add_assign" => {
            return runtime_item(tcx, &["cow", "add_cow"]);
        }
        "<std::string::String as std::convert::From<std::borrow::Cow<'a, str>>>::from" => {
            return runtime_item(tcx, &["cow", "into_string"]);
        }
        "std::rc::rc_inner_layout_for_value_layout"
        | "alloc::sync::arcinner_layout_for_value_layout" => {
            return runtime_item(tcx, &["counted", "layout"]);
        }
        "<std::boxed::Box<str> as std::clone::Clone>::clone" => {
            return runtime_item(tcx, &["boxed_str", "clone"]);
        }
        "<std::boxed::Box<str> as std::default::Default>::default" => {
            return runtime_item(tcx, &["boxed_str", "default"]);
        }
        "std::string::String::try_reserve" => {
            return runtime_item(tcx, &["strings", "try_reserve"]);
        }
        // core subtracts the addresses, which is slow to solve for two objects.
        "core::ub_checks::maybe_is_nonoverlapping::runtime" => {
            return runtime_item(tcx, &["ranges", "disjoint"]);
        }
        "std::process::exit" => {
            return runtime_item(tcx, &["process", "exit"]);
        }
        "std::process::abort" => {
            return runtime_item(tcx, &["process", "abort"]);
        }
        _ => {}
    }
    if let Some(error) = path
        .strip_prefix('<')
        .and_then(|path| path.strip_suffix(" as std::fmt::Display>::fmt"))
    {
        let model = match error {
            "std::cell::BorrowError" => "borrow",
            "std::cell::BorrowMutError" => "borrow_mut",
            "std::char::CharTryFromError" => "char_try_from",
            "std::fmt::Error" => "format",
            "std::num::ParseIntError" => "parse_int",
            "std::num::TryFromIntError" => "try_from_int",
            "std::str::ParseBoolError" => "parse_bool",
            "std::str::Utf8Error" => "utf8",
            "std::string::FromUtf16Error" => "from_utf16",
            _ => return None,
        };
        return runtime_item(tcx, &["errors", model]);
    }
    let name = path.strip_prefix("std::string::String::")?;
    if name == "from_utf16_lossy" || !name.starts_with("from_utf16") {
        return None;
    }
    runtime_item(tcx, &["utf16", name])
}
// `utf16::error` of `runtime.rs`: `FromUtf16Error(())`, whose field is private.
fn utf16_error(tcx: TyCtxt<'_>, def: DefId) -> bool {
    runtime_item(tcx, &["utf16", "error"]) == Some(def)
}
fn utf16_error_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let unit = Operand::Copy(body.local(tcx.types.unit));
    let error = body.aggregate(body.sig.output(), "", &[("0", unit)]);
    body.assign_to(RETURN_PLACE.into(), error);
    body.finish()
}
// The module of `runtime.rs` with the model of `def`, an item of std's `HashMap`
// or `HashSet`, of their iterators or of the entries of a map.
fn hash_model(tcx: TyCtxt<'_>, def: DefId) -> Option<&'static [&'static str]> {
    if tcx.crate_name(def.krate).as_str() != "std" {
        return None;
    }
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    let depth = if path.starts_with("::collections::hash::map::") {
        1
    } else if path.starts_with("::collections::hash::set::") {
        2
    } else {
        return None;
    };
    let index = usize::from(entries_move(tcx)) + 2 * usize::from(names_hasher(tcx));
    Some(&HASH_MODELS[index][..depth])
}
// core's `Formatter`, whose model in `runtime.rs` writes to the buffer of a `String`.
fn is_formatter(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _)
        if tcx.is_diagnostic_item(rustc_span::sym::Formatter, def.did()))
}
// core's `Formatter`, or a builder that `runtime.rs` models beside it.
fn is_format_type(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.is_diagnostic_item(rustc_span::sym::Formatter, def)
        || tcx.crate_name(def.krate).as_str() == "core"
            && matches!(
                tcx.def_path(def).to_string_no_crate_verbose().as_str(),
                "::fmt::builders::DebugStruct"
                    | "::fmt::builders::DebugTuple"
                    | "::fmt::builders::DebugList"
                    | "::fmt::builders::DebugSet"
                    | "::fmt::builders::DebugMap"
            )
}
// The type of `runtime.rs` that stands for `def`, a type of std.
fn model_type(tcx: TyCtxt<'_>, def: DefId) -> Option<DefId> {
    let module = if is_format_type(tcx, def) {
        &["format"]
    } else {
        hash_model(tcx, def)?
    };
    runtime_item(tcx, &[module, &[tcx.item_name(def).as_str()]].concat())
}
// Whether `t` is laid out as its model, with other fields than std's.
fn has_model(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _)
        if is_format_type(tcx, def.did()) || hash_model(tcx, def.did()).is_some())
}
// The arguments for the generics of `to`, a type or function of `runtime.rs`:
// those of the std item `from` with the same names. std's allocator has none.
fn model_args<'tcx>(
    tcx: TyCtxt<'tcx>,
    from: DefId,
    args: ty::GenericArgsRef<'tcx>,
    to: DefId,
) -> Option<ty::GenericArgsRef<'tcx>> {
    let [from, to] = [from, to].map(|def| tcx.generics_of(def));
    let arg = |i| {
        let param = to.param_at(i, tcx);
        if matches!(param.kind, ty::GenericParamDefKind::Lifetime) {
            return Some(tcx.lifetimes.re_erased.into());
        }
        (0..from.count())
            .find(|&j| from.param_at(j, tcx).name == param.name)
            .map(|j| args[j])
    };
    Some(tcx.mk_args(&(0..to.count()).map(arg).collect::<Option<Vec<_>>>()?))
}
// The type of `runtime.rs` that stands for `t`, or `t` itself.
fn modelled<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Ty<'tcx> {
    let ty::Adt(def, args) = t.kind() else {
        return t;
    };
    model_type(tcx, def.did())
        .and_then(|model| {
            let args = model_args(tcx, def.did(), args, model)?;
            Some(Ty::new_adt(tcx, tcx.adt_def(model), args))
        })
        .unwrap_or(t)
}
// Whether a value of type `t` is or leads to a `HashMap` or `HashSet`.
fn holds_map<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let model =
        |t: Ty<'tcx>| matches!(t.kind(), ty::Adt(def, _) if hash_model(tcx, def.did()).is_some());
    model(t) || reaches(tcx, t, model) != Some(false)
}
// Whether the crate has an impl of one of `traits`, not a derived one, for `t` or
// a type it leads to. A `dyn` may hide one.
fn implements<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, traits: &[Option<DefId>]) -> bool {
    let written = |t: Ty<'tcx>| {
        let mut found = t.is_trait();
        for &of in traits.iter().flatten() {
            tcx.for_each_relevant_impl(of, t, |i| {
                found |= i.is_local() && !tcx.is_automatically_derived(i)
            });
        }
        found
    };
    written(t) || reaches(tcx, t, written) != Some(false)
}
// The formatting traits that the runtime handles: the end of the name of the
// constructor of `fmt::Argument`, which is also that of the function of `runtime.rs`
// that calls an impl of the crate; the trait; and the `style` for `Append::append`.
const FORMATS: [(&str, &str, u8); 6] = [
    ("display", "Display", b'd'),
    ("debug", "Debug", b'?'),
    ("lower_hex", "LowerHex", b'x'),
    ("upper_hex", "UpperHex", b'X'),
    ("octal", "Octal", b'o'),
    ("binary", "Binary", b'b'),
];
// Whether `runtime.rs` has an impl of `Append` for `t`.
fn appends<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    // The impl does not depend on the output, for which any type will do.
    let generics = tcx.mk_args(&[t.into(), tcx.types.unit.into()]);
    runtime_item(tcx, &["format", "Append", "append"]).is_some_and(|append| {
        matches!(
            ty::Instance::try_resolve(tcx, env, append, generics),
            Ok(Some(_))
        )
    })
}
// The inherent method of the type `t` with that name.
fn named_method(tcx: TyCtxt<'_>, t: DefId, name: &str) -> Option<DefId> {
    let mut items = tcx
        .inherent_impls(t)
        .iter()
        .flat_map(|&i| tcx.associated_items(i).in_definition_order());
    Some(items.find(|item| item.name().as_str() == name)?.def_id)
}
// An impl behind alloc's `to_string`: one for a type that does not use its `Display` impl,
// or the generic one, which `format_instance` replaces before anything lowers it.
fn specialized_to_string(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx
            .def_path_str(def)
            .ends_with(" as std::string::SpecToString>::spec_to_string")
}
// The function of `runtime.rs` to call instead of `callee`: a method of `Formatter` or of
// a builder, an impl in core of a formatting trait for a type that `Append` formats, or
// `to_string` of an integer, a `bool` or a type with a `Display` impl. None if there is
// none for a method of `Formatter` or of a builder. Any other callee is returned.
fn format_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    callee: ty::Instance<'tcx>,
) -> Option<ty::Instance<'tcx>> {
    let def = callee.def_id();
    let Some(implementation) = tcx.impl_of_assoc(def).filter(|_| !def.is_local()) else {
        return Some(callee);
    };
    if tcx.def_path_str(def) == "<T as std::string::SpecToString>::spec_to_string" {
        let model = runtime_item(tcx, &["format", "to_string"])?;
        return Some(ty::Instance::new_raw(model, callee.args));
    }
    let owner = tcx.type_of(implementation).instantiate(tcx, callee.args);
    let owner = owner.skip_normalization();
    if (owner.is_integral() || owner.is_bool()) && specialized_to_string(tcx, def) {
        let model = runtime_item(tcx, &["format", "specialized_to_string"])?;
        return Some(ty::Instance::new_raw(model, tcx.mk_args(&[owner.into()])));
    }
    if let Some(owner) = owner.ty_adt_def().filter(|a| is_format_type(tcx, a.did())) {
        let method = named_method(
            tcx,
            model_type(tcx, owner.did())?,
            tcx.item_name(def).as_str(),
        )?;
        let args = model_args(tcx, def, callee.args, method)?;
        return Some(ty::Instance::new_raw(method, args));
    }
    let format = tcx.impl_opt_trait_id(implementation).and_then(|t| {
        let path = tcx.def_path_str(t);
        let name = path.strip_prefix("std::fmt::")?;
        FORMATS.into_iter().find(|format| format.1 == name)
    });
    match format {
        Some((_, _, style)) if !owner.is_ref() && appends(tcx, owner) => {
            let style = ty::Const::from_bits(
                tcx,
                style.into(),
                ty::TypingEnv::fully_monomorphized(),
                tcx.types.u8,
            );
            let model = runtime_item(tcx, &["format", "forward"])?;
            let args = tcx.mk_args(&[owner.into(), style.into()]);
            Some(ty::Instance::new_raw(model, args))
        }
        _ => Some(callee),
    }
}
// core's `ptr_rotate`, under `rotate_left` and `rotate_right`. It moves the shorter part
// through a buffer of `usize`s, which symex can retype for integers only.
fn slice_rotation(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx.def_path(def).to_string_no_crate_verbose() == "::slice::rotate::ptr_rotate"
}
// The function of `runtime.rs` to call instead of the `raw_eq` intrinsic, under `==` of
// arrays, for elements that `scalar_slice_eq` does not handle: arrays, `NonZero`,
// `Option<NonZero>` and `Ordering`.
fn array_eq_model<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: DefId,
    args: ty::GenericArgsRef<'tcx>,
) -> Option<ty::Instance<'tcx>> {
    if tcx.intrinsic(def)?.name.as_str() != "raw_eq" || scalar_slice_eq(tcx, def, args) {
        return None;
    }
    let &ty::Array(element, len) = args.type_at(0).kind() else {
        return None;
    };
    let model = runtime_item(tcx, &["equality", "arrays"])?;
    let args = tcx.mk_args(&[element.into(), len.into()]);
    Some(ty::Instance::new_raw(model, args))
}
// The function of `runtime.rs` to call instead of `callee`: core's `ptr_rotate` of elements
// that are not integers, core's comparison of the bytes of two arrays, or the method of std's
// `HashMap` or `HashSet` or of one of their iterators or entries to which the call
// of `id` with `args` resolves. None if there is none, or if the keys or hasher are
// not modelled. Any other callee is returned.
fn model_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    id: DefId,
    args: ty::GenericArgsRef<'tcx>,
    callee: ty::Instance<'tcx>,
) -> Option<ty::Instance<'tcx>> {
    let env = ty::TypingEnv::fully_monomorphized();
    let def = callee.def_id();
    for [module, _] in HASH_MODELS {
        if runtime_item(tcx, &[module, "hash"]) == Some(def)
            && std_hasher(tcx, callee.args.type_at(1))
        {
            let skip = runtime_item(tcx, &[module, "skip_hash"])?;
            return Some(ty::Instance::new_raw(skip, callee.args));
        }
    }
    if slice_rotation(tcx, def) && !callee.args.type_at(0).is_integral() {
        let model = runtime_item(tcx, &["rotation", "rotate"])?;
        let bytes = ty::Const::from_bool(tcx, crate_unsafe(tcx));
        let args = tcx.mk_args(&[callee.args[0], bytes.into()]);
        return Some(ty::Instance::new_raw(model, args));
    }
    if let Some(model) = array_eq_model(tcx, def, callee.args) {
        return Some(model);
    }
    if hash_model(tcx, def).is_none() {
        return format_instance(tcx, callee);
    }
    let generics = tcx.generics_of(def);
    let generic = |name| {
        (0..generics.count())
            .find(|&i| generics.param_at(i, tcx).name.as_str() == name)
            .and_then(|i| callee.args[i].as_type())
    };
    // `K: Borrow<Q>` written in the crate may give keys and queries that are
    // equal but hash differently.
    let borrows = |k, q| {
        let borrow = tcx.get_diagnostic_item(rustc_span::sym::Borrow)?;
        let method = tcx.associated_item_def_ids(borrow)[0];
        let args = tcx.mk_args(&[ty::GenericArg::from(k), ty::GenericArg::from(q)]);
        let found = ty::Instance::try_resolve(tcx, env, method, args).ok()??;
        Some(!found.def_id().is_local())
    };
    // std names the element of a `HashSet` `T`, and `K` in its iterators.
    let key = generic("K").or_else(|| generic("T"))?;
    let equal = tcx.lang_items().eq_trait();
    let hash = tcx.get_diagnostic_item(rustc_span::sym::Hash);
    // The model finds a key by `==` alone, and clones and compares the entries in its
    // own order, which code of the crate could observe.
    let observed = match tcx.item_name(def).as_str() {
        "clone" | "clone_from" | "bitor" | "bitand" | "bitxor" | "sub" => {
            tcx.lang_items().clone_trait()
        }
        "eq" | "ne" => equal,
        _ => None,
    };
    // `Cow` calls the `ToOwned` impl when cloned, and otherwise the `Borrow` impl of
    // its owned type, which is the crate's only if the former is.
    let to_owned = tcx.get_diagnostic_item(rustc_span::Symbol::intern("ToOwned"));
    let observes = |v| observed.is_some() && implements(tcx, v, &[observed, to_owned]);
    if implements(tcx, key, &[equal, hash, observed, to_owned])
        || generic("V").is_some_and(observes)
        || !generic("Q").is_none_or(|q| borrows(key, q) == Some(true))
        || !generic("S").is_none_or(|s| models_hasher(tcx, s, &[key, generic("Q").unwrap_or(key)]))
    {
        return None;
    }
    let implementation = tcx.impl_of_assoc(def)?;
    if tcx.trait_item_of(def).is_none() {
        let owner = tcx.type_of(implementation).instantiate_identity();
        let model = model_type(tcx, owner.skip_normalization().ty_adt_def()?.did())?;
        let method = named_method(tcx, model, tcx.item_name(def).as_str())?;
        let args = model_args(tcx, def, callee.args, method)?;
        return Some(ty::Instance::new_raw(method, args));
    }
    let args: Vec<ty::GenericArg<'tcx>> = args
        .iter()
        .map(|arg| match arg.as_type().map(|t| (t, t.kind())) {
            Some((_, &ty::Ref(region, inner, mutability))) => {
                Ty::new_ref(tcx, region, modelled(tcx, inner), mutability).into()
            }
            Some((t, _)) => modelled(tcx, t).into(),
            None => arg,
        })
        .collect();
    ty::Instance::try_resolve(tcx, env, id, tcx.mk_args(&args)).ok()?
}
// An intrinsic whose fallback body in core is plain Rust over the integer
// types, which a backend may replace: `carrying_mul_add` (the body behind
// `widening_mul` and `carrying_mul`) and `disjoint_bitor` (behind
// `carrying_add` and `borrowing_sub`).
fn fallback_intrinsic(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && matches!(
            tcx.item_name(def).as_str(),
            "carrying_mul_add" | "disjoint_bitor"
        )
        && tcx.intrinsic(def).is_some_and(|i| !i.must_be_overridden)
}
// `core::hint::select_unpredictable`, whose body drops the unselected value
// through raw pointers.
fn hint_select_unpredictable(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx.item_name(def).as_str() == "select_unpredictable"
        && tcx.intrinsic(def).is_none()
}
// A tuple-struct or variant constructor as a function.
fn constructor(tcx: TyCtxt<'_>, def: DefId) -> bool {
    matches!(tcx.def_kind(def), DefKind::Ctor(..))
}
// A `const fn` of core, or a constructor of a library type, that exports only
// its const-evaluation MIR.
fn ctfe_only(tcx: TyCtxt<'_>, def: DefId) -> bool {
    !def.is_local()
        && !tcx.is_mir_available(def)
        && (constructor(tcx, def)
            || tcx.crate_name(def.krate).as_str() == "core" && tcx.is_const_fn(def))
}
// For alloc's `from_iter_in_place`, which collects into the source's buffer, the
// ordinary `from_iter` that alloc takes when the elements do not fit there. It
// decides by rustc's sizes, which say nothing of types laid out differently here.
fn collect_fallback<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: ty::Instance<'tcx>,
) -> Option<ty::Instance<'tcx>> {
    let id = instance.def_id();
    if tcx.crate_name(id.krate).as_str() != "alloc"
        || tcx.def_path(id).to_string_no_crate_verbose()
            != "::vec::in_place_collect::from_iter_in_place"
    {
        return None;
    }
    let env = ty::TypingEnv::fully_monomorphized();
    let (iterator, element) = (instance.args.type_at(0), instance.args.type_at(1));
    let alloc_trait = |path: &str| {
        let mut traits = tcx.traits(id.krate).iter().copied();
        traits.find(|&t| tcx.def_path(t).to_string_no_crate_verbose() == path)
    };
    let item = |of: DefId| tcx.associated_item_def_ids(of).first().copied();
    let source = item(alloc_trait("::vec::in_place_collect::InPlaceCollect")?)?;
    let source = Ty::new_projection(tcx, source, [iterator]);
    let source = tcx
        .try_normalize_erasing_regions(env, ty::Unnormalized::new(source))
        .ok();
    if rust_layout(tcx, element, 0) && source.is_some_and(|t| rust_layout(tcx, t, 0)) {
        return None;
    }
    let nested = alloc_trait("::vec::spec_from_iter_nested::SpecFromIterNested")?;
    let vec = tcx.fn_sig(id).instantiate(tcx, instance.args);
    let vec = tcx
        .normalize_erasing_regions(env, vec)
        .output()
        .skip_binder();
    let args = tcx.mk_args(&[vec.into(), element.into(), iterator.into()]);
    ty::Instance::try_resolve(tcx, env, item(nested)?, args).ok()?
}
fn instance_body<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: ty::InstanceKind<'tcx>,
) -> rustc_middle::mir::Body<'tcx> {
    match def {
        ty::InstanceKind::Item(id) if let Some(model) = body_model(tcx, id) => {
            tcx.instance_mir(ty::InstanceKind::Item(model)).clone()
        }
        ty::InstanceKind::Item(id) if ctfe_only(tcx, id) => tcx.mir_for_ctfe(id).clone(),
        ty::InstanceKind::Item(id) if string_clone_method(tcx, id) => {
            forwarding_body(tcx, id, "vec")
        }
        ty::InstanceKind::Item(id) if string_drain_method(tcx, id, &["drop"]) => {
            string_drain_drop_body(tcx, id)
        }
        ty::InstanceKind::Item(id) if string_retain_guard_drop(tcx, id) => {
            string_retain_guard_body(tcx, id)
        }
        ty::InstanceKind::Item(id) if string_drain_method(tcx, id, &["size_hint", "as_str"]) => {
            forwarding_body(tcx, id, "iter")
        }
        ty::InstanceKind::Item(id) if box_error_from_text(tcx, id) => box_error_from_body(tcx, id),
        ty::InstanceKind::Item(id) if let Some(field) = forwarded_error(tcx, id) => {
            forwarding_body(tcx, id, field)
        }
        ty::InstanceKind::Item(id) if str_searcher_new(tcx, id) => str_searcher_body(tcx, id),
        ty::InstanceKind::Item(id) if simd_contains(tcx, id) => simd_contains_body(tcx, id),
        ty::InstanceKind::Item(id) if utf16_error(tcx, id) => utf16_error_body(tcx, id),
        ty::InstanceKind::Item(id) if tcx.is_diagnostic_item(rustc_span::sym::box_new, id) => {
            box_new_body(tcx, id)
        }
        ty::InstanceKind::Item(id) if let Some(model) = once_model(tcx, id) => {
            once_body(tcx, id, model)
        }
        ty::InstanceKind::Item(id) if errno_kind(tcx, id) => errno_kind_body(tcx, id),
        _ => tcx.instance_mir(def).clone(),
    }
}
fn is_string(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(adt, _) if tcx.is_lang_item(adt.did(), LangItem::String))
}
// `String::clone` and `String::clone_from`, for which rustc exports no MIR.
fn string_clone_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.impl_of_assoc(def).is_some_and(|i| {
        is_string(
            tcx,
            tcx.type_of(i).instantiate_identity().skip_normalization(),
        )
    }) && tcx
        .trait_item_of(def)
        .is_some_and(|m| tcx.is_lang_item(tcx.parent(m), LangItem::Clone))
}
// The methods called `names` of `string::Drain`, `String::drain`'s iterator. rustc
// exports no MIR for `drop`, `size_hint` and `as_str`.
fn string_drain_method(tcx: TyCtxt<'_>, def: DefId, names: &[&str]) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.impl_of_assoc(def).is_some_and(|i| {
            matches!(
                tcx.type_of(i).instantiate_identity().skip_normalization().kind(),
                ty::Adt(adt, _)
                    if tcx.def_path(adt.did()).to_string_no_crate_verbose() == "::string::Drain"
            )
        })
        && names.contains(&tcx.item_name(def).as_str())
}
// `SetLenOnDrop::drop` in `String::retain`, for which rustc exports no MIR.
fn string_retain_guard_drop(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.def_path_str(def)
            == "<std::string::String::retain::SetLenOnDrop<'a> as std::ops::Drop>::drop"
}
fn field_named<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, name: &str) -> (PlaceElem<'tcx>, Ty<'tcx>) {
    let index = t
        .ty_adt_def()
        .and_then(|adt| {
            let mut fields = adt.non_enum_variant().fields.iter();
            fields.position(|f| f.name.as_str() == name)
        })
        .unwrap();
    let field = components(tcx, t)[index];
    (PlaceElem::Field(index.into(), field), field)
}
fn inherent_method<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, name: &str) -> DefId {
    named_method(tcx, t.ty_adt_def().unwrap().did(), name).unwrap()
}
// The MIR of a function without exported MIR, under construction.
struct BodyBuilder<'tcx> {
    tcx: TyCtxt<'tcx>,
    def: DefId,
    source_info: SourceInfo,
    sig: ty::FnSig<'tcx>,
    locals: Vec<Ty<'tcx>>,
    blocks: Vec<BasicBlockData<'tcx>>,
    statements: Vec<rustc_middle::mir::Statement<'tcx>>,
}
impl<'tcx> BodyBuilder<'tcx> {
    fn new(tcx: TyCtxt<'tcx>, def: DefId) -> Self {
        let sig = tcx.instantiate_bound_regions_with_erased(
            tcx.fn_sig(def).instantiate_identity().skip_normalization(),
        );
        let sig = tcx.erase_and_anonymize_regions(sig);
        let mut locals = vec![sig.output()];
        locals.extend(sig.inputs());
        BodyBuilder {
            tcx,
            def,
            source_info: SourceInfo::outermost(tcx.def_span(def)),
            sig,
            locals,
            blocks: vec![],
            statements: vec![],
        }
    }
    // Continues `body` with blocks that replace the call of `callee` in block `id`.
    fn extend(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, callee: DefId, id: BasicBlock) -> Self {
        let mut new = BodyBuilder::new(tcx, callee);
        new.source_info = body.basic_blocks[id].terminator().source_info;
        new.locals = body.local_decls.iter().map(|decl| decl.ty).collect();
        new.blocks = body.basic_blocks.iter().cloned().collect();
        let first = BasicBlock::from_usize(new.blocks.len());
        new.blocks[id.as_usize()].terminator_mut().kind = TerminatorKind::Goto { target: first };
        new
    }
    // Ends the blocks added by `extend` with a jump to `target`, and stores them in `body`.
    fn splice(mut self, body: &mut Body<'tcx>, target: BasicBlock) {
        self.terminate(TerminatorKind::Goto { target });
        for &t in &self.locals[body.local_decls.len()..] {
            body.local_decls
                .push(LocalDecl::with_source_info(t, self.source_info));
        }
        *body.basic_blocks_mut() = self.blocks.into_iter().collect();
    }
    fn local(&mut self, t: Ty<'tcx>) -> Place<'tcx> {
        self.locals.push(t);
        rustc_middle::mir::Local::from_usize(self.locals.len() - 1).into()
    }
    // A new local of type `t` holding `value`.
    fn assign(&mut self, t: Ty<'tcx>, value: Rvalue<'tcx>) -> Place<'tcx> {
        let place = self.local(t);
        self.assign_to(place, value);
        place
    }
    fn assign_to(&mut self, place: Place<'tcx>, value: Rvalue<'tcx>) {
        self.statements.push(rustc_middle::mir::Statement::new(
            self.source_info,
            StatementKind::Assign(Box::new((place, value))),
        ));
    }
    fn constant(&mut self, t: Ty<'tcx>, bits: u128) -> Place<'tcx> {
        let constant = body_constant(self.tcx, self.def, t, bits);
        self.assign(t, Rvalue::Use(constant))
    }
    fn borrow(&mut self, t: Ty<'tcx>, mutability: Mutability, place: Place<'tcx>) -> Place<'tcx> {
        let kind = match mutability {
            Mutability::Not => BorrowKind::Shared,
            Mutability::Mut => BorrowKind::Mut {
                kind: MutBorrowKind::Default,
            },
        };
        let erased = self.tcx.lifetimes.re_erased;
        self.assign(
            Ty::new_ref(self.tcx, erased, t, mutability),
            Rvalue::Ref(erased, kind, place),
        )
    }
    // A value of the ADT `t`: the variant of that name, or the struct if `name`
    // is empty, with every field given by name.
    fn aggregate(&self, t: Ty<'tcx>, name: &str, fields: &[(&str, Operand<'tcx>)]) -> Rvalue<'tcx> {
        let ty::Adt(def, args) = t.kind() else {
            unreachable!()
        };
        let (index, variant) = def
            .variants()
            .iter_enumerated()
            .find(|(_, v)| name.is_empty() || v.name.as_str() == name)
            .unwrap();
        let operand = |field: &ty::FieldDef| {
            let given = fields.iter().find(|(n, _)| *n == field.name.as_str());
            given.unwrap().1.clone()
        };
        Rvalue::Aggregate(
            Box::new(AggregateKind::Adt(def.did(), index, args, None, None)),
            variant.fields.iter().map(operand).collect(),
        )
    }
    // Ends the current block.
    fn terminate(&mut self, kind: TerminatorKind<'tcx>) {
        self.blocks.push(BasicBlockData::new_stmts(
            std::mem::take(&mut self.statements),
            Some(rustc_middle::mir::Terminator {
                source_info: self.source_info,
                kind,
            }),
            false,
        ));
    }
    // Ends the current block with a call that returns to the next one.
    fn call(
        &mut self,
        callee: DefId,
        generics: impl IntoIterator<Item = ty::GenericArg<'tcx>>,
        args: Vec<Place<'tcx>>,
        destination: Place<'tcx>,
    ) {
        let span = self.source_info.span;
        let args = args.into_iter().map(|place| rustc_span::Spanned {
            node: Operand::Move(place),
            span,
        });
        self.terminate(TerminatorKind::Call {
            func: Operand::function_handle(self.tcx, callee, generics, span),
            args: args.collect(),
            destination,
            target: Some(BasicBlock::from_usize(self.blocks.len() + 1)),
            unwind: UnwindAction::Continue,
            call_source: CallSource::Normal,
            fn_span: span,
        });
    }
    // Ends the current block with a jump to `end` unless `low <= high`.
    fn skip_unless_le(&mut self, low: Place<'tcx>, high: Place<'tcx>, end: BasicBlock) {
        let operands = Box::new((Operand::Copy(low), Operand::Copy(high)));
        let in_order = Rvalue::BinaryOp(BinOp::Le, operands);
        let in_order = self.assign(self.tcx.types.bool, in_order);
        let next = BasicBlock::from_usize(self.blocks.len() + 1);
        self.terminate(TerminatorKind::SwitchInt {
            discr: Operand::Move(in_order),
            targets: SwitchTargets::static_if(0, end, next),
        });
    }
    fn finish(mut self) -> Body<'tcx> {
        self.terminate(TerminatorKind::Return);
        let source_info = self.source_info;
        Body::new(
            MirSource::item(self.def),
            self.blocks.into_iter().collect(),
            Default::default(),
            self.locals
                .into_iter()
                .map(|t| LocalDecl::with_source_info(t, source_info))
                .collect(),
            Default::default(),
            self.sig.inputs().len(),
            vec![],
            source_info.span,
            None,
            None,
        )
    }
}
// `Box::new` called as a function value: a direct call of it, which `lower` replaces.
fn box_new_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let value = rustc_middle::mir::Local::from_usize(1).into();
    let generics = ty::GenericArgs::identity_for_item(tcx, def);
    body.call(def, generics, vec![value], RETURN_PLACE.into());
    body.finish()
}
// A body that calls the method of `def`'s name on the field `name` of each parameter that has the
// type of the first, and the other parameters. A result of that type (`String::clone`) is built
// from that field.
fn forwarding_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, name: &str) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let owner = body.sig.inputs()[0].peel_refs();
    let (projection, field) = field_named(tcx, owner, name);
    let mut args = Vec::new();
    for (i, input) in body.sig.inputs().iter().enumerate() {
        let parameter = Place::from(rustc_middle::mir::Local::from_usize(i + 1));
        if input.peel_refs() != owner {
            args.push(parameter);
            continue;
        }
        let parameter = tcx.mk_place_deref(parameter);
        let mutability = input.ref_mutability().unwrap_or(Mutability::Not);
        args.push(body.borrow(
            field,
            mutability,
            parameter.project_deeper(&[projection], tcx),
        ));
    }
    let result = Place::from(RETURN_PLACE);
    let destination = if body.sig.output() == owner {
        result.project_deeper(&[projection], tcx)
    } else {
        result
    };
    let (callee, generics) = match tcx.trait_item_of(def) {
        Some(method) => (method, vec![field.into()]),
        // Its generics are those of the impl, all lifetimes here.
        None => {
            let method = inherent_method(tcx, field, tcx.item_name(def).as_str());
            let count = tcx.generics_of(method).count();
            (method, vec![tcx.lifetimes.re_erased.into(); count])
        }
    };
    body.call(callee, generics, args, destination);
    body.finish()
}
// The place, type and generic arguments of the `Vec` in the `String`, of type
// `string`, that `pointer` points to.
fn string_bytes<'tcx>(
    tcx: TyCtxt<'tcx>,
    pointer: Place<'tcx>,
    string: Ty<'tcx>,
) -> (Place<'tcx>, Ty<'tcx>, ty::GenericArgsRef<'tcx>) {
    let (projection, vec) = field_named(tcx, string, "vec");
    let place = tcx.mk_place_deref(pointer);
    let ty::Adt(_, args) = vec.kind() else {
        unreachable!()
    };
    (place.project_deeper(&[projection], tcx), vec, args)
}
// The body alloc gives `string::Drain::drop`: with `vec` the string's bytes,
//   if self.start <= self.end && self.end <= vec.len() {
//       vec.drain(self.start..self.end);
//   }
fn string_drain_drop_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let usize_type = tcx.types.usize;
    let drain = body.sig.inputs()[0].peel_refs();
    let this = tcx.mk_place_deref(rustc_middle::mir::Local::from_usize(1).into());
    let mut read = |name| {
        let (projection, field) = field_named(tcx, drain, name);
        let place = this.project_deeper(&[projection], tcx);
        (body.assign(field, Rvalue::Use(Operand::Copy(place))), field)
    };
    let ((string, pointer), (start, _), (end, _)) = (read("string"), read("start"), read("end"));
    let (vec_place, vec, vec_args) = string_bytes(tcx, string, pointee(pointer).unwrap());
    let end_block = BasicBlock::from_usize(5);
    body.skip_unless_le(start, end, end_block);
    let shared = body.borrow(vec, Mutability::Not, vec_place);
    let len = body.local(usize_type);
    body.call(
        inherent_method(tcx, vec, "len"),
        vec_args.iter(),
        vec![shared],
        len,
    );
    body.skip_unless_le(end, len, end_block);
    let bounds = tcx.require_lang_item(LangItem::Range, body.source_info.span);
    let range_args = tcx.mk_args(&[usize_type.into()]);
    let range = Ty::new_adt(tcx, tcx.adt_def(bounds), range_args);
    let range_value = Rvalue::Aggregate(
        Box::new(AggregateKind::Adt(
            bounds,
            0u32.into(),
            range_args,
            None,
            None,
        )),
        [Operand::Copy(start), Operand::Copy(end)]
            .into_iter()
            .collect(),
    );
    let range_place = body.assign(range, range_value);
    let exclusive = body.borrow(vec, Mutability::Mut, vec_place);
    let vec_drain = inherent_method(tcx, vec, "drain");
    let generics = tcx.mk_args_from_iter(vec_args.iter().chain([range.into()]));
    let guard_type = tcx
        .fn_sig(vec_drain)
        .instantiate(tcx, generics)
        .skip_normalization()
        .output();
    let guard_type = tcx.instantiate_bound_regions_with_erased(guard_type);
    let guard = body.local(tcx.erase_and_anonymize_regions(guard_type));
    body.call(vec_drain, generics, vec![exclusive, range_place], guard);
    body.terminate(TerminatorKind::Drop {
        place: guard,
        target: end_block,
        unwind: UnwindAction::Continue,
        replace: false,
        drop: None,
        async_fut: None,
    });
    body.finish()
}
// The body alloc gives the guard of `String::retain`:
//   self.s.vec.set_len(self.idx - self.del_bytes);
// Its `debug_assert!` is off in the distributed alloc, and `set_len` checks the
// length against the capacity.
fn string_retain_guard_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let guard = body.sig.inputs()[0].peel_refs();
    let this = tcx.mk_place_deref(rustc_middle::mir::Local::from_usize(1).into());
    let field = |name| {
        let (projection, t) = field_named(tcx, guard, name);
        (this.project_deeper(&[projection], tcx), t)
    };
    let kept = Box::new((
        Operand::Copy(field("idx").0),
        Operand::Copy(field("del_bytes").0),
    ));
    let len = body.assign(tcx.types.usize, Rvalue::BinaryOp(BinOp::Sub, kept));
    let (string, pointer) = field("s");
    let (vec_place, vec, vec_args) = string_bytes(tcx, string, pointer.peel_refs());
    let exclusive = body.borrow(vec, Mutability::Mut, vec_place);
    let set_len = inherent_method(tcx, vec, "set_len");
    body.call(
        set_len,
        vec_args.iter(),
        vec![exclusive, len],
        RETURN_PLACE.into(),
    );
    body.finish()
}
// The body alloc gives `From<&str>`, `From<Cow<str>>` and `From<String>` for `Box<dyn Error>`: the
// first two convert `String::from(text)`, the last unsizes the `Box<dyn Error + Send + Sync>` made
// from the string.
fn box_error_from_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let from = tcx.trait_item_of(def).unwrap();
    let string_def = tcx.require_lang_item(LangItem::String, body.source_info.span);
    let string = Ty::new_adt(tcx, tcx.adt_def(string_def), ty::List::empty());
    let text = body.sig.inputs()[0];
    let error = body.sig.output();
    let parameter = Place::from(rustc_middle::mir::Local::from_usize(1));
    let result = Place::from(RETURN_PLACE);
    if text != string {
        let owned = body.local(string);
        body.call(from, [string.into(), text.into()], vec![parameter], owned);
        body.call(from, [error.into(), string.into()], vec![owned], result);
        return body.finish();
    }
    let sendable = tcx
        .all_impls(tcx.parent(from))
        .filter(|i| i.krate == def.krate)
        .map(|i| {
            tcx.impl_trait_ref(i)
                .instantiate_identity()
                .skip_normalization()
        })
        .map(|t| tcx.erase_and_anonymize_regions(t))
        .find(|t| {
            t.args.type_at(1) == string
                && t.self_ty() != error
                && t.self_ty().boxed_ty().is_some_and(|b| b.is_trait())
        })
        .unwrap()
        .self_ty();
    let boxed = body.local(sendable);
    body.call(
        from,
        [sendable.into(), string.into()],
        vec![parameter],
        boxed,
    );
    let unsize = CastKind::PointerCoercion(
        adjustment::PointerCoercion::Unsize,
        CoercionSource::Implicit,
    );
    body.assign_to(result, Rvalue::Cast(unsize, Operand::Move(boxed), error));
    body.finish()
}
// The field that the `Display` or `Debug` impl of an error of alloc formats with the same
// trait, where rustc exports no MIR for the impl. `StringError` is the error in a
// `Box<dyn Error>` made from a `&str` or a `String`.
fn forwarded_error(tcx: TyCtxt<'_>, def: DefId) -> Option<&'static str> {
    // The crate may be called `alloc` too.
    if def.is_local()
        || tcx.is_mir_available(def)
        || tcx.crate_name(def.krate).as_str() != "alloc"
        || !format_method(tcx, def)
    {
        return None;
    }
    let error = tcx.type_of(tcx.impl_of_assoc(def)?).instantiate_identity();
    let error = error.skip_normalization().ty_adt_def()?.did();
    match tcx.item_name(error).as_str() {
        "StringError" => Some("0"),
        "FromUtf8Error" => Some("error"),
        _ => None,
    }
}
// `StrSearcher::new`, which every search of a `str` for a `&str` calls and for
// which rustc exports no MIR.
fn str_searcher_new(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx.def_path_str(def) == "std::str::pattern::StrSearcher::<'a, 'b>::new"
}
// The vector search `<&str as Pattern>::is_contained_in` tries first.
fn simd_contains(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx.def_path_str(def) == "std::str::pattern::simd_contains"
}
// `None`, by which the vector search leaves the answer to the `StrSearcher`.
fn simd_contains_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let none = body.aggregate(body.sig.output(), "None", &[]);
    body.assign_to(RETURN_PLACE.into(), none);
    body.finish()
}
// The state core gives an empty needle; otherwise that of a Two-Way search which
// tries every position: the forward search compares the last byte of the needle
// first and the backward search the first one, and any mismatch moves the needle
// by `period`, 1. Core's critical factorization only skips positions that cannot
// match, so the matches are the same.
fn str_searcher_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let usize_type = tcx.types.usize;
    let result = body.sig.output();
    let [haystack, needle] =
        [1, 2].map(|i| Operand::Copy(rustc_middle::mir::Local::from_usize(i).into()));
    let [end, length] = [&haystack, &needle].map(|text| {
        let length = Rvalue::UnaryOp(UnOp::PtrMetadata, text.clone());
        Operand::Copy(body.assign(usize_type, length))
    });
    let state = field_named(tcx, result, "searcher").1;
    let [empty, two_way, done] = [1, 2, 3].map(BasicBlock::from_usize);
    body.terminate(TerminatorKind::SwitchInt {
        discr: length.clone(),
        targets: SwitchTargets::static_if(0, empty, two_way),
    });
    let number = |value| body_constant(tcx, def, usize_type, value);
    let flag = |value| body_constant(tcx, def, tcx.types.bool, value);
    let maximum = || number(u64::MAX.into());
    let last = Rvalue::BinaryOp(BinOp::Sub, Box::new((length, number(1))));
    let cases = [
        (
            "Empty",
            vec![
                ("position", number(0)),
                ("end", end.clone()),
                ("is_match_fw", flag(1)),
                ("is_match_bw", flag(1)),
                ("is_finished", flag(0)),
            ],
        ),
        (
            "TwoWay",
            vec![
                ("crit_pos_back", number(1)),
                ("period", number(1)),
                // Every byte may be in the needle.
                (
                    "byteset",
                    body_constant(tcx, def, tcx.types.u64, u64::MAX.into()),
                ),
                ("position", number(0)),
                ("end", end),
                // The mark of a search without memory.
                ("memory", maximum()),
                ("memory_back", maximum()),
            ],
        ),
    ];
    for (variant, mut fields) in cases {
        if variant == "TwoWay" {
            let last = body.assign(usize_type, last.clone());
            fields.push(("crit_pos", Operand::Copy(last)));
        }
        let ty::Adt(states, args) = state.kind() else {
            unreachable!()
        };
        let payload = states
            .variants()
            .iter()
            .find(|v| v.name.as_str() == variant);
        let payload = payload.unwrap().fields.iter().next().unwrap().ty(tcx, args);
        let inner = body.aggregate(payload, "", &fields);
        let inner = Operand::Copy(body.assign(payload, inner));
        let searcher = body.aggregate(state, variant, &[("0", inner)]);
        let searcher = Operand::Copy(body.assign(state, searcher));
        let fields = [
            ("haystack", haystack.clone()),
            ("needle", needle.clone()),
            ("searcher", searcher),
        ];
        let value = body.aggregate(result, "", &fields);
        body.assign_to(RETURN_PLACE.into(), value);
        body.terminate(TerminatorKind::Goto { target: done });
    }
    body.finish()
}
fn body_constant<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, t: Ty<'tcx>, value: u128) -> Operand<'tcx> {
    let env = ty::TypingEnv::fully_monomorphized();
    let size = tcx.layout_of(env.as_query_input(t)).unwrap().size;
    let value = interpret::Scalar::from_uint(value, size);
    Operand::const_from_scalar(tcx, t, value, tcx.def_span(def))
}
// The free functions of `alloc::alloc` that wrap the global allocator's
// symbols, which the driver lowers.
fn global_allocator_function(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::alloc::alloc"
                | "std::alloc::alloc_zeroed"
                | "std::alloc::realloc"
                | "std::alloc::dealloc"
        )
}
// The `alloc::slice` and `alloc::str` bodies that build an owned `Vec` or
// `String` from a slice (`to_vec`, `str::to_owned`, `str::to_string`):
// `Vec::with_capacity`, one `copy_nonoverlapping`, `set_len`. Also the bodies
// behind `Vec::clone_from` and `ToOwned`, which copy only through other methods.
fn string_helper(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let str_to_owned = tcx.impl_of_assoc(def).is_some_and(|i| {
        tcx.type_of(i)
            .instantiate_identity()
            .skip_normalization()
            .is_str()
            && tcx.item_name(def).as_str() == "to_owned"
    });
    !def.is_local()
        && (str_to_owned
            || specialized_to_string(tcx, def)
            || matches!(
                tcx.def_path_str(def).as_str(),
                "<T as std::string::ToString>::to_string"
                    | "<T as std::borrow::ToOwned>::to_owned"
                    | "<T as std::borrow::ToOwned>::clone_into"
                    | "<[T] as std::slice::SpecCloneIntoVec<T, A>>::clone_into"
                    | "std::slice::<impl std::borrow::ToOwned for [T]>::to_owned"
                    | "std::slice::<impl std::borrow::ToOwned for [T]>::clone_into"
            )
            || tcx.def_path_str(def).contains("ConvertVec")
            || tcx
                .def_path_str(def)
                .starts_with("std::slice::<impl [T]>::to_vec"))
}
// alloc's stable sorts of a slice and their closures: `sort`, `sort_by`,
// `sort_by_key` and the `stable_sort` they share, which calls core's driftsort,
// and `sort_by_cached_key`, which sorts a `Vec` of the keys and indices.
fn slice_sort_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let def = tcx.typeck_root_def_id(def);
    tcx.crate_name(def.krate).as_str() == "alloc"
        && (tcx.def_path(def).to_string_no_crate_verbose() == "::slice::stable_sort"
            || matches!(
                tcx.def_path_str(def).as_str(),
                "std::slice::<impl [T]>::sort"
                    | "std::slice::<impl [T]>::sort_by"
                    | "std::slice::<impl [T]>::sort_by_key"
                    | "std::slice::<impl [T]>::sort_by_cached_key"
            ))
}
// `concat` and `join` of a slice, alloc's impls for slices of strings and of
// slices, the function the former share, and their closures.
fn slice_join_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let def = tcx.typeck_root_def_id(def);
    tcx.crate_name(def.krate).as_str() == "alloc"
        && (tcx.def_path(def).to_string_no_crate_verbose() == "::str::join_generic_copy"
            || matches!(
                tcx.def_path_str(def).as_str(),
                "std::slice::<impl [T]>::concat"
                    | "std::slice::<impl [T]>::join"
                    | "std::str::<impl std::slice::Concat<str> for [S]>::concat"
                    | "std::str::<impl std::slice::Join<&str> for [S]>::join"
                    | "<[V] as std::slice::Concat<T>>::concat"
                    | "<[V] as std::slice::Join<&T>>::join"
                    | "<[V] as std::slice::Join<&[T]>>::join"
            ))
}
// The methods of `str` and slices that build a changed or repeated copy, and the
// function and closure behind `replace` of one ASCII character by another.
fn str_builder_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let def = tcx.typeck_root_def_id(def);
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::str::<impl str>::replace"
                | "std::str::<impl str>::replacen"
                | "std::str::<impl str>::repeat"
                | "std::str::<impl str>::to_ascii_uppercase"
                | "std::str::<impl str>::to_ascii_lowercase"
                | "std::str::replace_ascii"
                | "std::slice::<impl [T]>::repeat"
                | "std::slice::<impl [u8]>::to_ascii_uppercase"
                | "std::slice::<impl [u8]>::to_ascii_lowercase"
        )
}
fn is_cow(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _)
        if tcx.is_diagnostic_item(rustc_span::sym::Cow, def.did()))
}
// A method of `Cow`, or of an impl for or with one (`From<Cow<str>> for String`).
fn cow_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.impl_of_assoc(def).is_some_and(|i| {
            let owner = tcx.type_of(i).instantiate_identity().skip_normalization();
            is_cow(tcx, owner)
                || tcx.impl_opt_trait_ref(i).is_some_and(|of| {
                    let of = of.instantiate_identity().skip_normalization();
                    of.args.types().any(|t| is_cow(tcx, t))
                })
        })
}
// An item of core's `slice::sort`, the sorts themselves.
fn core_sort_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx
            .def_path(def)
            .to_string_no_crate_verbose()
            .starts_with("::slice::sort::")
}
fn sized_or_slice<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    t.is_slice() || t.is_str() || t.is_sized(tcx, ty::TypingEnv::fully_monomorphized())
}
// `Rc::from_raw`, `increment_strong_count`, `decrement_strong_count` and
// `rc::Weak::from_raw`, the same four of `Arc` and `sync::Weak` (`ArcInner`
// has the layout of `RcInner`), and their forms that take an allocator, of a `T` that is
// sized, a slice or `str`, with the global allocator: alloc's own bodies run, so the offset
// back to the allocation and the count updates are checked by the pointer checks.
fn rc_raw_method<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, fn_args: ty::GenericArgsRef<'tcx>) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::rc::Rc::<T>::from_raw"
                | "std::rc::Rc::<T, A>::from_raw_in"
                | "std::rc::Rc::<T>::increment_strong_count"
                | "std::rc::Rc::<T, A>::increment_strong_count_in"
                | "std::rc::Rc::<T>::decrement_strong_count"
                | "std::rc::Rc::<T, A>::decrement_strong_count_in"
                | "std::rc::Weak::<T>::from_raw"
                | "std::rc::Weak::<T, A>::from_raw_in"
                | "std::sync::Arc::<T>::from_raw"
                | "std::sync::Arc::<T, A>::from_raw_in"
                | "std::sync::Arc::<T>::increment_strong_count"
                | "std::sync::Arc::<T, A>::increment_strong_count_in"
                | "std::sync::Arc::<T>::decrement_strong_count"
                | "std::sync::Arc::<T, A>::decrement_strong_count_in"
                | "std::sync::Weak::<T>::from_raw"
                | "std::sync::Weak::<T, A>::from_raw_in"
        )
        && sized_or_slice(tcx, fn_args.type_at(0))
}
// `get_mut_unchecked` of an `Rc` or `Arc` of a `T` that is sized, a slice or `str`.
// alloc's body borrows the value, so what it writes is seen through every other
// pointer to it. That no other borrow is active is not checked, as for `&mut *p`.
// Another pointer may have a type with other valid values (`shared_text`).
fn rc_get_mut_unchecked<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: DefId,
    fn_args: ty::GenericArgsRef<'tcx>,
) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.item_name(def).as_str() == "get_mut_unchecked"
        && sized_or_slice(tcx, fn_args.type_at(0))
}
// The `str`, or struct that ends in a slice or `str` (`CStr`), that an `Rc`, `Arc` or
// `Weak` points to. Its value is more than bytes that were written, which no read checks.
fn shared_text<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    use rustc_span::sym;
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    let name = tcx.get_diagnostic_name(def.did())?;
    let shared = matches!(name, sym::Rc | sym::RcWeak | sym::Arc | sym::ArcWeak);
    let text = shared.then(|| args.type_at(0))?;
    (text.is_str() || !text.is_trait() && !sized_or_slice(tcx, text)).then_some(text)
}
// `Box::into_raw`, `Box::from_raw` and the methods that use them or
// `into_raw_with_allocator`, of a box with the global allocator: alloc's own
// bodies run.
fn box_raw_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::boxed::Box::<T>::into_raw"
                | "std::boxed::Box::<T>::from_raw"
                | "std::boxed::Box::<T, A>::from_raw_in"
                | "std::boxed::Box::<T, A>::into_raw_with_allocator"
                | "std::boxed::Box::<T, A>::into_non_null_with_allocator"
                | "std::boxed::Box::<T, A>::leak"
                | "std::boxed::Box::<T, A>::into_pin"
                | "std::boxed::Box::<T>::pin"
                | "std::boxed::Box::<T, A>::pin_in"
                | "std::boxed::Box::<T>::from_non_null"
                | "std::boxed::Box::<T>::into_non_null"
                | "std::boxed::Box::<T, A>::from_non_null_in"
                | "std::boxed::Box::<T, A>::into_boxed_slice"
                | "std::boxed::Box::<[T], A>::into_array"
        )
        || box_downcast(tcx, def)
        || box_deref_method(tcx, def)
        || pin_box_from(tcx, def)
}
// `Box::write`, `Box::default` and `Box::clone` of a box with the global
// allocator, which write the value before they call `assume_init`, the functions
// that allocate a box of a `MaybeUninit`, and `assume_init`, whose contract is
// checked where the crate calls it.
fn box_init_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::boxed::Box::<std::mem::MaybeUninit<T>, A>::write"
                | "<std::boxed::Box<T> as std::default::Default>::default"
                | "<std::boxed::Box<T, A> as std::clone::Clone>::clone"
                | "std::boxed::Box::<T, A>::new_in"
                | "std::boxed::Box::<T, A>::try_new_in"
                | "std::boxed::Box::<T>::try_new"
                | "std::boxed::Box::<T>::try_new_uninit"
                | "std::boxed::Box::<T>::try_new_zeroed"
                | "std::boxed::Box::<T, A>::new_uninit_in"
                | "std::boxed::Box::<T, A>::try_new_uninit_in"
                | "std::boxed::Box::<T>::new_zeroed"
                | "std::boxed::Box::<T, A>::new_zeroed_in"
                | "std::boxed::Box::<T, A>::try_new_zeroed_in"
                | "std::boxed::Box::<[T]>::new_uninit_slice"
                | "std::boxed::Box::<[T]>::new_zeroed_slice"
                | "std::boxed::Box::<[T]>::try_new_uninit_slice"
                | "std::boxed::Box::<[T]>::try_new_zeroed_slice"
                | "std::boxed::Box::<[T], A>::new_uninit_slice_in"
                | "std::boxed::Box::<[T], A>::new_zeroed_slice_in"
                | "std::boxed::Box::<[T], A>::try_new_uninit_slice_in"
                | "std::boxed::Box::<[T], A>::try_new_zeroed_slice_in"
        )
        || assume_init_owner(tcx, def).is_some()
}
// `Box::from` a value, the conversions between `Box<[T]>` or `Box<str>` and slices,
// `Vec`, `String`, arrays and iterators, and `clone`, `default` and `into_iter` of a
// `Box<[T]>`.
fn boxed_slice_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let of_boxed_slice = tcx.impl_of_assoc(def).is_some_and(|i| {
        tcx.type_of(i)
            .instantiate_identity()
            .skip_normalization()
            .peel_refs()
            .boxed_ty()
            .is_some_and(|inner| inner.is_slice() || inner.is_str())
    });
    let path = tcx.def_path_str(def);
    tcx.crate_name(def.krate).as_str() == "alloc"
        && (of_boxed_slice
            && matches!(
                tcx.item_name(def).as_str(),
                "clone" | "clone_from" | "default" | "from" | "from_iter" | "into_iter"
            )
            || path.starts_with("std::boxed::convert::<impl std::convert::TryFrom<")
            || matches!(
                path.as_str(),
                "std::slice::<impl [T]>::into_vec"
                    | "std::str::<impl str>::into_string"
                    | "std::str::<impl str>::into_boxed_bytes"
                    | "std::boxed::convert::<impl std::convert::From<T> for std::boxed::Box<T>>::from"
                    | "std::boxed::Box::<T>::clone_from_ref"
                    | "std::boxed::Box::<T, A>::clone_from_ref_in"
                    | "std::boxed::Box::<T, A>::try_clone_from_ref_in"
                    | "std::boxed::convert::boxed_slice_as_array_unchecked"
            ))
}
// An item of alloc's `ThinBox`, or of the allocation with a header behind it.
fn thin_box_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx
            .def_path(def)
            .to_string_no_crate_verbose()
            .starts_with("::boxed::thin::")
}
// `downcast` of a `Box<dyn Any>` or `Box<dyn Error>` and the unchecked form it
// calls once the `TypeId`s agree: the box's pointer, retyped.
fn box_downcast(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.def_path(def)
        .to_string_no_crate_verbose()
        .starts_with("::boxed::convert::")
        && tcx
            .opt_item_name(def)
            .is_some_and(|n| matches!(n.as_str(), "downcast" | "downcast_unchecked"))
}
// `downcast_unchecked` of a `Box`, `Rc` or `Arc` of a `dyn Any`, and
// `downcast_unchecked_ref` and `_mut` of `dyn Any`.
fn downcast_unchecked(tcx: TyCtxt<'_>, def: DefId) -> bool {
    matches!(
        (
            tcx.crate_name(def.krate).as_str(),
            tcx.item_name(def).as_str()
        ),
        ("alloc", "downcast_unchecked")
            | ("core", "downcast_unchecked_ref" | "downcast_unchecked_mut")
    )
}
// `From<Box<T, A>> for Pin<Box<T, A>>`, which `Box::pin` uses.
fn pin_box_from(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.opt_item_name(def).is_some_and(|n| n.as_str() == "from")
        && tcx.impl_of_assoc(def).is_some_and(|i| {
            matches!(
                tcx.type_of(i).instantiate_identity().skip_normalization().kind(),
                ty::Adt(pin, args) if tcx.is_lang_item(pin.did(), LangItem::Pin)
                    && matches!(args.type_at(0).kind(), ty::Adt(b, _) if b.is_box())
            )
        })
}
// `From` for `Box<dyn Error>` and `Box<dyn Error + Send + Sync>`: `Box::new` of the error, or of a
// private struct that holds the text.
fn box_error_from(tcx: TyCtxt<'_>, def: DefId) -> bool {
    box_impl_trait(tcx, def).is_some_and(|t| tcx.item_name(t).as_str() == "From")
        && tcx.impl_of_assoc(def).is_some_and(|i| {
            let implementor = tcx.type_of(i).instantiate_identity().skip_normalization();
            implementor.boxed_ty().is_some_and(|b| b.is_trait())
        })
}
// Those from `&str` and `String` for which rustc exports no MIR.
fn box_error_from_text(tcx: TyCtxt<'_>, def: DefId) -> bool {
    box_error_from(tcx, def) && !tcx.is_mir_available(def) && {
        let sig = tcx.fn_sig(def).instantiate_identity().skip_normalization();
        let text = sig.skip_binder().inputs()[0].peel_refs();
        text.is_str() || is_string(tcx, text) || is_cow(tcx, text)
    }
}
// `Deref::deref` and `DerefMut::deref_mut` of a box, which `Pin<Box<T>>`
// calls: `&**self`.
fn box_deref_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    box_impl_trait(tcx, def).is_some_and(|t| {
        tcx.is_lang_item(t, LangItem::Deref) || tcx.is_lang_item(t, LangItem::DerefMut)
    })
}
// `Drop::drop` of a box. It frees nothing when the contents, whose size it
// computes, have none.
fn box_drop_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    box_impl_trait(tcx, def).is_some_and(|t| tcx.is_lang_item(t, LangItem::Drop))
}
// Whether a box of `t` owns no memory. One of an uninhabited type cannot exist.
fn zero_sized<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(env.as_query_input(t))
        .is_ok_and(|layout| layout.is_zst() && !layout.is_uninhabited())
}
// The size and alignment with which a box of `t` is allocated and freed: those
// of std's type, also if a model replaces it.
fn heap_layout<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<[FfiOperand; 2]> {
    let env = ty::TypingEnv::fully_monomorphized();
    let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
    let bytes = [layout.size.bytes(), layout.align.abi.bytes()];
    Some(bytes.map(|bytes| FfiOperand::bits(Type::U64, bytes.into())))
}
// The size and alignment a box passes to `dealloc` when dropped. None for a
// pointee without a size, which is never allocated.
fn box_layout<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<[FfiOperand; 2]> {
    let env = ty::TypingEnv::fully_monomorphized();
    let inner = freed_globally(tcx, t)?;
    let layout = tcx.layout_of(env.as_query_input(inner)).ok()?;
    heap_layout(tcx, inner).filter(|_| !layout.is_zst())
}
// `Box::from_raw` of a sized `T`, a slice or a `str`, and its forms that take an
// allocator or a `NonNull`: the caller's `unsafe` call, which asserts that the
// pointer is the start of a heap object of the value's size and alignment. A slice
// of elements without values is rejected, as no check covers them.
fn box_from_raw<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, fn_args: ty::GenericArgsRef<'tcx>) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && matches!(
            tcx.def_path_str(def).as_str(),
            "std::boxed::Box::<T>::from_raw"
                | "std::boxed::Box::<T, A>::from_raw_in"
                | "std::boxed::Box::<T>::from_non_null"
                | "std::boxed::Box::<T, A>::from_non_null_in"
        )
        && {
            let env = ty::TypingEnv::fully_monomorphized();
            let t = fn_args.type_at(0);
            t.is_str()
                || t.is_sized(tcx, env)
                || t.is_slice()
                    && tcx
                        .layout_of(env.as_query_input(slice_element(tcx, t)))
                        .is_ok_and(|element| !element.is_uninhabited())
        }
}
// How to drop a box of a sized `T` once its contents are dropped: one of a
// zero-sized `T` owns no memory, whatever pointer it was made from.
fn free_op<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Op {
    match freed_globally(tcx, t) {
        Some(inner) if zero_sized(tcx, inner) => Op::Goto,
        _ => Op::Free,
    }
}
// `Vec::from_raw_parts`, whose element type is always sized.
fn vec_from_raw_parts(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.def_path_str(def) == "std::vec::Vec::<T>::from_raw_parts"
}
fn vec_set_len(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx.def_path_str(def) == "std::vec::Vec::<T, A>::set_len"
}
// The function of `utf8` in `runtime.rs` that asserts the contract of `def`, an `unsafe`
// function of `str` or `String` whose result must be UTF-8.
fn utf8_model(tcx: TyCtxt<'_>, def: DefId) -> Option<DefId> {
    let owner = tcx
        .inherent_impl_of_assoc(def)
        .map(|i| tcx.type_of(i).instantiate_identity().skip_normalization());
    // Not by its printed path, which has the name that the crate gives to `core`.
    let of_str = owner.map_or_else(
        || {
            tcx.crate_name(def.krate).as_str() == "core"
                && tcx
                    .def_path(def)
                    .to_string_no_crate_verbose()
                    .starts_with("::str::converts::")
        },
        |t| t.is_str(),
    );
    let of_string = owner
        .and_then(|t| t.ty_adt_def())
        .is_some_and(|adt| tcx.is_lang_item(adt.did(), LangItem::String));
    let name = tcx.item_name(def);
    let model = match name.as_str() {
        "from_utf8_unchecked" if of_string => "string",
        "from_utf8_unchecked" | "from_utf8_unchecked_mut" | "get_unchecked"
        | "get_unchecked_mut"
            if of_str =>
        {
            name.as_str()
        }
        _ => return None,
    };
    runtime_item(tcx, &["utf8", model])
}
// `ManuallyDrop::drop` and `ManuallyDrop::take`, whose bodies drop or read the value
// through a reference to it.
fn manually_drop_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    matches!(tcx.item_name(def).as_str(), "drop" | "take")
        && tcx
            .inherent_impl_of_assoc(def)
            .and_then(|i| {
                tcx.type_of(i)
                    .instantiate_identity()
                    .skip_norm_wip()
                    .ty_adt_def()
            })
            .is_some_and(|adt| adt.is_manually_drop())
}
// The slice or `str` a struct wraps when it is the struct's only field
// (`CStr`'s `inner: [c_char]`, `OsStr`, `Path`) and does not raise its alignment.
fn slice_newtype<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    if !def.is_struct() || def.repr().align.is_some() || def.non_enum_variant().fields.len() != 1 {
        return None;
    }
    let field = tcx
        .try_normalize_erasing_regions(
            ty::TypingEnv::fully_monomorphized(),
            ty::Unnormalized::new(
                def.non_enum_variant().fields[rustc_abi::FieldIdx::from_u32(0)].ty(tcx, args),
            ),
        )
        .ok()?;
    (field.is_slice() || field.is_str()).then_some(field)
}
// The type of the last field of the struct `t`.
fn last_field<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    if !def.is_struct() {
        return None;
    }
    tcx.try_normalize_erasing_regions(
        ty::TypingEnv::fully_monomorphized(),
        ty::Unnormalized::new(def.non_enum_variant().fields.iter().last()?.ty(tcx, args)),
    )
    .ok()
}
// The slice, `str` or `dyn` type at the end of the unsized struct `t`
// (`RcInner<[T]>`, `Mutex<dyn Trait>`), unless `t` is a `slice_newtype`.
fn unsized_tail<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    if slice_newtype(tcx, t).is_some() {
        return None;
    }
    let last = last_field(tcx, t)?;
    if last.is_slice() || last.is_str() || last.is_trait() {
        return Some(last);
    }
    slice_newtype(tcx, last).or_else(|| unsized_tail(tcx, last))
}
fn dyn_tail<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    unsized_tail(tcx, t).filter(|tail| tail.is_trait())
}
fn slice_tail<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    unsized_tail(tcx, t).filter(|tail| !tail.is_trait())
}
fn slice_element<'tcx>(tcx: TyCtxt<'tcx>, slice: Ty<'tcx>) -> Ty<'tcx> {
    if slice.is_str() {
        tcx.types.u8
    } else {
        slice.sequence_element_type(tcx)
    }
}
// A slice, a `str`, single-field structs around one (`ManuallyDrop<[T]>`), or an
// `RcInner` or `ArcInner` of one. alloc casts a pointer to the first to one to the
// last once it has allocated memory for it. Those are `repr(C)`: the slice follows
// two counts, at 16 unless `repr(align)` gives its elements a larger alignment,
// which the C++ side does not know.
fn alloc_slice<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    if t.is_slice() || t.is_str() || slice_newtype(tcx, t).is_some() {
        return true;
    }
    let (ty::Adt(def, _), Some(last)) = (t.kind(), last_field(tcx, t)) else {
        return false;
    };
    let counted = matches!(
        tcx.def_path_str(def.did()).as_str(),
        "std::rc::RcInner" | "alloc::sync::ArcInner"
    );
    let env = ty::TypingEnv::fully_monomorphized();
    counted
        && (last.is_slice() || last.is_str() || slice_newtype(tcx, last).is_some())
        && tcx
            .layout_of(env.as_query_input(last))
            .is_ok_and(|layout| layout.align.abi.bytes() <= 16)
        || slice_tail(tcx, t).is_some_and(|tail| wrapped(tcx, t, tail, false).is_some())
}
// A raw pointer or `NonNull` to an `alloc_slice`.
fn alloc_slice_pointer<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    match t.kind() {
        ty::RawPtr(pointee, _) => alloc_slice(tcx, *pointee),
        ty::Adt(def, args) => {
            tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did())
                && alloc_slice(tcx, args.type_at(0))
        }
        _ => false,
    }
}
// Whether a slice of `from` may be read as the struct `to` that ends in a
// slice or `str`: both hold only integers, and the fields of `to` are in
// declaration order at their natural offsets, as the C++ side lays them out. A
// sized field has the struct's alignment, so `check_slice_like` checks it.
fn slice_as_struct<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    if !(from.is_slice() || from.is_str()) || slice_tail(tcx, to).is_none() {
        return false;
    }
    let (Ok(layout), Some((tail, sized))) = (
        tcx.layout_of(env.as_query_input(to)),
        components(tcx, to)
            .split_last()
            .map(|(t, s)| (*t, s.to_vec())),
    ) else {
        return false;
    };
    if !(tail.is_slice() || tail.is_str()) {
        return false;
    }
    let mut end = rustc_abi::Size::ZERO;
    let mut align = rustc_abi::Align::ONE;
    for (i, &field) in sized.iter().enumerate() {
        let element = match field.kind() {
            ty::Array(element, _) => *element,
            _ => field,
        };
        let Ok(field) = tcx.layout_of(env.as_query_input(field)) else {
            return false;
        };
        if !element.is_integral() || layout.fields.offset(i) != end.align_to(field.align.abi) {
            return false;
        }
        // A zero-sized field is not read, so its alignment is not checked.
        if field.size != rustc_abi::Size::ZERO {
            align = align.max(field.align.abi);
        }
        end = layout.fields.offset(i) + field.size;
    }
    let element = slice_element(tcx, tail);
    slice_element(tcx, from).is_integral()
        && element.is_integral()
        && tcx
            .layout_of(env.as_query_input(element))
            .is_ok_and(|e| layout.fields.offset(sized.len()) == end.align_to(e.align.abi))
        && align == layout.align.abi
}
// How many single-field structs `from`'s pointee, which ends in a `dyn`, nests
// around the pointee of the raw pointer or `NonNull` `to`.
fn dyn_field_depth<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> Option<usize> {
    let ty::RawPtr(outer, _) = *from.kind() else {
        return None;
    };
    let inner = match to.kind() {
        ty::RawPtr(inner, _) => *inner,
        ty::Adt(def, args) if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()) => {
            args.type_at(0)
        }
        _ => return None,
    };
    dyn_tail(tcx, outer)?;
    wrapped(tcx, outer, inner, false)
}
// The path from a pointer or smart pointer to the thin or wide pointer it
// holds, and that pointer's pointee before and after the unsize coercion from
// `from` to `to` (`Rc<S>` to `Rc<dyn Trait>`). None if a smart pointer has
// another field that is not zero-sized.
fn coerced_pointer<'tcx>(
    tcx: TyCtxt<'tcx>,
    from: Ty<'tcx>,
    to: Ty<'tcx>,
) -> Option<(Vec<Projection>, Ty<'tcx>, Ty<'tcx>)> {
    let env = ty::TypingEnv::fully_monomorphized();
    match (from.kind(), to.kind()) {
        (ty::Pat(from, _), ty::Pat(to, _)) => coerced_pointer(tcx, *from, *to),
        (ty::Ref(_, from, _) | ty::RawPtr(from, _), ty::Ref(_, to, _) | ty::RawPtr(to, _)) => {
            Some((vec![], *from, *to))
        }
        (ty::Adt(def, from_args), ty::Adt(other, to_args)) if def == other && def.is_struct() => {
            let mut fields = Vec::new();
            for (i, f) in def.non_enum_variant().fields.iter().enumerate() {
                let field = |args| {
                    let field = ty::Unnormalized::new(f.ty(tcx, args));
                    tcx.try_normalize_erasing_regions(env, field).ok()
                };
                let from = field(from_args)?;
                if !tcx.layout_of(env.as_query_input(from)).ok()?.is_zst() {
                    fields.push((i as u32, from, field(to_args)?));
                }
            }
            let [(i, from, to)] = fields[..] else {
                return None;
            };
            let (mut path, from, to) = coerced_pointer(tcx, from, to)?;
            path.insert(0, Projection::Field(i));
            Some((path, from, to))
        }
        _ => None,
    }
}
fn dyn_metadata<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(t.kind(), ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::DynMetadata))
}
// The size and alignment of the `t` whose `dyn` tail holds a `concrete`, by
// the rule codegen applies to the size and alignment in the vtable. None for a
// packed struct, whose tail is not aligned.
fn dyn_layout<'tcx>(
    tcx: TyCtxt<'tcx>,
    t: Ty<'tcx>,
    concrete: Ty<'tcx>,
) -> Option<(rustc_abi::Size, rustc_abi::Align)> {
    let env = ty::TypingEnv::fully_monomorphized();
    if t.is_trait() {
        let layout = tcx.layout_of(env.as_query_input(concrete)).ok()?;
        return Some((layout.size, layout.align.abi));
    }
    if matches!(t.kind(), ty::Adt(def, _) if def.repr().packed()) {
        return None;
    }
    let (size, tail_align) = dyn_layout(tcx, last_field(tcx, t)?, concrete)?;
    let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
    let offset = layout.fields.offset(layout.fields.count().checked_sub(1)?);
    let align = tail_align.max(layout.align.abi);
    Some(((offset.align_to(tail_align) + size).align_to(align), align))
}
// `size_of_val` or `align_of_val` of a value whose type ends in a `dyn`.
fn dyn_layout_intrinsic(tcx: TyCtxt<'_>, def: ty::InstanceKind<'_>) -> bool {
    matches!(def, ty::InstanceKind::Intrinsic(id)
        if matches!(tcx.item_name(id).as_str(), "size_of_val" | "align_of_val"))
}
// `mem::zeroed::<T>()`.
fn mem_zeroed(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "core"
        && tcx.def_path(def).to_string_no_crate_verbose() == "::mem::zeroed"
}
// Whether the all-zero bit pattern is a valid value of `t`: integers, `bool`,
// `char`, floats, thin raw pointers (null) and raw slice pointers (null, length
// 0), and arrays, tuples and structs of them. A struct with a restricted
// scalar range (`NonZero`, `NonNull`) is excluded.
fn zero_valid<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    match t.kind() {
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) => true,
        ty::RawPtr(pointee, _) => {
            pointee.is_sized(tcx, ty::TypingEnv::fully_monomorphized())
                || pointee.is_slice()
                || pointee.is_str()
        }
        ty::Array(element, _) => zero_valid(tcx, *element),
        ty::Tuple(fields) => fields.iter().all(|f| zero_valid(tcx, f)),
        ty::Adt(def, args) if def.is_struct() => {
            !def.repr().simd()
                && tcx
                    .layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(t))
                    .is_ok_and(|layout| match layout.backend_repr {
                        rustc_abi::BackendRepr::Scalar(s)
                        | rustc_abi::BackendRepr::ScalarPair(s, _) => {
                            s.valid_range(&tcx).contains(0)
                        }
                        _ => true,
                    })
                && def
                    .non_enum_variant()
                    .fields
                    .iter()
                    .all(|f| zero_valid(tcx, f.ty(tcx, args)))
        }
        _ => false,
    }
}
// The field `f` of the union below.
const LAZY_FUNCTION: rustc_abi::FieldIdx = rustc_abi::FieldIdx::from_u32(1);
// The union in a `LazyLock`: its value, or the function that computes it. std
// reads only the field it wrote last, so it is represented by a struct of both.
fn lazy_data(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _)
        if def.is_union() && is_std_item(tcx, def.did(), "std::sync::lazy_lock::Data"))
}
// The crate may have a module `std` of its own, whose items have the same paths.
fn is_std_item(tcx: TyCtxt<'_>, def: DefId, path: &str) -> bool {
    tcx.crate_name(def.krate).as_str() == "std" && tcx.def_path_str(def) == path
}
fn maybe_uninit(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::MaybeUninit))
}
// The `assume_init` methods of a `MaybeUninit`: core's bodies read or borrow the
// value through a pointer, which is checked for initialised and valid contents.
// Those of a slice of them are asserted to be initialised where they are called.
fn assume_init_method(tcx: TyCtxt<'_>, id: DefId) -> bool {
    matches!(
        tcx.item_name(id).as_str(),
        "assume_init"
            | "assume_init_read"
            | "assume_init_ref"
            | "assume_init_mut"
            | "assume_init_drop"
    ) && tcx
        .impl_of_assoc(id)
        .is_some_and(|i| maybe_uninit(tcx, tcx.type_of(i).skip_binder()))
}
// Those methods of `[MaybeUninit<T>]`. No element of a `T` without values can be
// initialised.
fn assume_init_slice<'tcx>(tcx: TyCtxt<'tcx>, id: DefId, args: ty::GenericArgsRef<'tcx>) -> bool {
    tcx.impl_of_assoc(id).is_some_and(|i| {
        matches!(tcx.type_of(i).skip_binder().kind(),
            ty::Slice(element) if maybe_uninit(tcx, *element))
    }) && matches!(
        tcx.item_name(id).as_str(),
        "assume_init_ref" | "assume_init_mut" | "assume_init_drop"
    ) && !tcx
        .layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(args.type_at(0)))
        .is_ok_and(|layout| layout.is_uninhabited())
}
// `assume_init` of a `Box`, `Rc` or `Arc` of a `MaybeUninit<T>` or of a slice of
// them: the way to the contents.
fn assume_init_owner(tcx: TyCtxt<'_>, id: DefId) -> Option<Vec<Projection>> {
    if tcx.crate_name(id.krate).as_str() != "alloc"
        || tcx.opt_item_name(id)?.as_str() != "assume_init"
    {
        return None;
    }
    let owner = tcx.type_of(tcx.impl_of_assoc(id)?);
    let ty::Adt(def, args) = owner.instantiate_identity().skip_normalization().kind() else {
        return None;
    };
    let contents = args.type_at(0);
    if !maybe_uninit(tcx, contents) && !contents.is_slice() {
        return None;
    }
    owner_contents(tcx, def.did())
}
// The way from a `Box`, `Rc` or `Arc` to its contents.
fn owner_contents(tcx: TyCtxt<'_>, owner: DefId) -> Option<Vec<Projection>> {
    match tcx.def_path_str(owner).as_str() {
        "std::boxed::Box" => Some([&BOX_POINTER[..], &[Projection::Deref]].concat()),
        // `RcInner` and `ArcInner` hold two counts, then the value.
        "std::rc::Rc" | "std::sync::Arc" => Some(vec![
            Projection::Field(0),
            Projection::Field(0),
            Projection::Deref,
            Projection::Field(2),
        ]),
        _ => None,
    }
}
// `[T; N]` and `[MaybeUninit<T>; N]`: `Some(false)` from the first to the
// second, `Some(true)` from the second to the first (`array::IntoIter`).
fn maybe_uninit_array<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> Option<bool> {
    let (ty::Array(a, n), ty::Array(b, m)) = (from.kind(), to.kind()) else {
        return None;
    };
    let inner = |t: Ty<'tcx>| match t.kind() {
        ty::Adt(_, args) if maybe_uninit(tcx, t) => Some(args.type_at(0)),
        _ => None,
    };
    if n != m {
        None
    } else if inner(*b) == Some(*a) {
        Some(false)
    } else if inner(*a) == Some(*b) {
        Some(true)
    } else {
        None
    }
}
// The functions `vec![..]` expands to and what they call: the boxed array,
// `from_elem` and its specialisations, and the checks and reservations nested
// in `Vec` methods.
fn vec_macro_helper(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    path == "::vec::from_elem"
        || [
            "::vec::spec_from_elem",
            "::vec::is_zero",
            "::vec::set_len_on_drop",
        ]
        .iter()
        .any(|module| path.starts_with(module))
        || matches!(
            tcx.def_path_str(def).as_str(),
            "std::boxed::Box::<T>::new_uninit"
                | "std::boxed::box_new_uninit"
                | "std::boxed::box_assume_init_into_vec_unsafe"
        )
        || (matches!(
            tcx.def_kind(tcx.parent(def)),
            DefKind::Fn | DefKind::AssocFn
        ) && vec_method(tcx, tcx.parent(def)))
}
// An item of the `alloc::vec` modules that collect an iterator into a `Vec` or
// remove elements from one through an iterator.
fn vec_iterator_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    tcx.crate_name(def.krate).as_str() == "alloc"
        && [
            "::vec::spec_from_iter::",
            "::vec::in_place_collect::",
            "::vec::extract_if::",
        ]
        .iter()
        .any(|module| path.starts_with(module))
}
// An item of `alloc::vec::drain` or `alloc::vec::splice`: `Vec`'s `Drain`, the
// guard whose drop moves the tail back, and `Vec`'s `Splice`.
fn vec_drain_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    tcx.crate_name(def.krate).as_str() == "alloc"
        && ["::vec::drain::", "::vec::splice::"]
            .iter()
            .any(|module| path.starts_with(module))
}
// An item of `alloc::rc` or `alloc::sync`, or a method of a trait impl for one
// of its types: `Rc`, `Arc` and `Weak` methods and the `RcInnerPtr` methods
// that touch the counts.
fn rc_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let in_rc = |def: DefId| {
        let path = tcx.def_path_str(def);
        path.starts_with("std::rc::")
            || path.starts_with("std::sync::")
            || path.starts_with("alloc::sync::")
    };
    tcx.crate_name(def.krate).as_str() == "alloc"
        && (in_rc(def)
            || tcx
                .trait_item_of(def)
                .is_some_and(|method| in_rc(tcx.parent(method)))
            || tcx.impl_of_assoc(def).is_some_and(|i| {
                matches!(
                    tcx.type_of(i).instantiate_identity().skip_normalization().kind(),
                    ty::Adt(adt, _) if in_rc(adt.did())
                )
            }))
}
// An item of std's `Mutex`, `RwLock`, `Once`, `OnceLock` or `LazyLock`: the lock, its
// poison flag and the futex word, or a method of a trait impl for one of their types.
fn sync_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let in_mutex = |def: DefId| {
        let path = tcx.def_path_str(def);
        path.starts_with("std::sync::poison::")
            || path.starts_with("std::sys::sync::mutex::")
            || path.starts_with("std::sys::sync::rwlock::")
            || path.starts_with("std::sync::Mutex")
            || path.starts_with("std::sync::RwLock")
            || path.starts_with("std::sys::sync::once::futex::")
            || path.starts_with("std::sync::Once")
            || path.starts_with("std::sync::LazyLock")
            || path.starts_with("std::sync::lazy_lock::")
    };
    in_mutex(def)
        || tcx.impl_of_assoc(def).is_some_and(|i| {
            matches!(
                tcx.type_of(i).instantiate_identity().skip_normalization().kind(),
                ty::Adt(adt, _) if in_mutex(adt.did())
            )
        })
}
// The model of a function of Linux's `Once` for which rustc exports no MIR, and the
// path from the function's `self` to the futex word.
fn once_model(tcx: TyCtxt<'_>, def: DefId) -> Option<(DefId, &'static [&'static str])> {
    if !cfg!(target_os = "linux") || tcx.crate_name(def.krate).as_str() != "std" {
        return None;
    }
    let (model, path): (_, &[_]) = match tcx.def_path_str(def).as_str() {
        "std::sys::sync::once::futex::Once::call" => ("call", &["state_and_queued"]),
        "std::sync::Once::wait" | "std::sync::Once::wait_force" => {
            ("wait", &["inner", "state_and_queued"])
        }
        _ => return None,
    };
    Some((runtime_item(tcx, &["once", model])?, path))
}
// Calls the model on the futex word of the `Once`, and on the closure that `call` runs.
fn once_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId, (model, path): (DefId, &[&str])) -> Body<'tcx> {
    let mut body = BodyBuilder::new(tcx, def);
    let [this, closure] = [1, 3].map(rustc_middle::mir::Local::from_usize);
    let once = (
        tcx.mk_place_deref(this.into()),
        body.sig.inputs()[0].peel_refs(),
    );
    let (word, t) = path.iter().fold(once, |(place, t), name| {
        let (field, t) = field_named(tcx, t, name);
        (place.project_deeper(&[field], tcx), t)
    });
    let mut args = vec![body.borrow(t, Mutability::Not, word)];
    if body.sig.inputs().len() == 3 {
        args.push(closure.into());
    }
    body.call(model, [], args, RETURN_PLACE.into());
    body.finish()
}
// macOS's `pthread_mutex_t`, whose destructor frees nothing.
fn is_pthread_mutex<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(t.kind(), ty::Adt(def, _)
        if tcx.def_path_str(def.did()) == "std::sys::pal::unix::sync::mutex::Mutex")
}
// The `pthread_mutex_t` of macOS's `Mutex` if `t` is a reference to one or to the
// `OnceBox` in it.
fn pthread_mutex_of<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = *t.builtin_deref(true)?.kind() else {
        return None;
    };
    match tcx.def_path_str(def.did()).as_str() {
        "std::sys::sync::mutex::pthread::Mutex" => {
            let field = def.non_enum_variant().fields[rustc_abi::FieldIdx::ZERO].ty(tcx, args);
            pthread_mutex_of(tcx, Ty::new_imm_ptr(tcx, field))
        }
        "std::sys::sync::once_box::OnceBox" => {
            Some(args.type_at(0)).filter(|&t| is_pthread_mutex(tcx, t))
        }
        _ => None,
    }
}
// A method of std's `LocalKey` or of the storage `thread_local!` declares.
fn thread_local_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    path.starts_with("::thread::local::") || path.starts_with("::sys::thread_local::native::")
}
// An item of std's `io` that needs no operating system: `io::Error`, the impls of `Read`,
// `BufRead` and `Write` for types in memory, and the methods that these traits provide.
fn io_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    let of_std = tcx.crate_name(def.krate).as_str() == "std";
    let items = [
        "::io::error::",
        "::io::impls::",
        "::io::Read::",
        "::io::BufRead::",
        "::io::Write::",
        "::io::default_read_exact",
        "::io::read_until",
        "::sys::io::error::unix::is_interrupted",
    ];
    of_std && items.iter().any(|item| path.starts_with(item))
}
// The function behind `io::Error::kind` that maps an `errno`, without exported MIR.
fn errno_kind(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "std"
        && tcx.def_path(def).to_string_no_crate_verbose()
            == "::sys::io::error::unix::decode_error_kind"
}
// A `match` with an arm for each `errno` to which the driver's own std, that of the pinned
// toolchain on the same host, gives a kind.
fn errno_kind_body<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> Body<'tcx> {
    let kind = |errno| std::io::Error::from_raw_os_error(errno).kind();
    let other = kind(0);
    let errnos: Vec<i32> = (1..4096).filter(|&errno| kind(errno) != other).collect();
    let mut body = BodyBuilder::new(tcx, def);
    let block = |index: usize| BasicBlock::from_usize(index + 1);
    let arms = errnos.iter().enumerate();
    let arms = arms.map(|(index, &errno)| (errno as u128, block(index)));
    let errno = rustc_middle::mir::Local::from_usize(1).into();
    body.terminate(TerminatorKind::SwitchInt {
        discr: Operand::Copy(errno),
        targets: SwitchTargets::new(arms, block(errnos.len())),
    });
    let target = block(errnos.len() + 1);
    for errno in errnos.into_iter().chain([0]) {
        let value = body.aggregate(body.sig.output(), &format!("{:?}", kind(errno)), &[]);
        body.assign_to(RETURN_PLACE.into(), value);
        body.terminate(TerminatorKind::Goto { target });
    }
    body.finish()
}
// Whether `t` is the storage of a thread-local whose drop glue std registers to
// run at thread exit: `EagerStorage<T>` or `LazyStorage<T, ()>`. One without
// drop glue is a plain `T` or a `LazyStorage<T, !>`.
fn drops_at_thread_exit<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(t.kind(), ty::Adt(adt, args)
        if tcx.crate_name(adt.did().krate).as_str() == "std"
            && thread_local_item(tcx, adt.did())
            && args.types().last().is_some_and(|state| !state.is_never()))
}
// An associated item of alloc's `BinaryHeap`, its `PeekMut` guard or its
// `Hole` (the sift functions and the iterators over the heap), or of its
// `VecDeque` or `LinkedList` and that type's iterators.
fn collection_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    let in_collection = |def: DefId| {
        tcx.crate_name(def.krate).as_str() == "alloc"
            && tcx.def_path(def).data.iter().any(|d| {
                d.data.get_opt_name().is_some_and(|n| {
                    matches!(n.as_str(), "binary_heap" | "vec_deque" | "linked_list")
                })
            })
    };
    tcx.impl_of_assoc(tcx.typeck_root_def_id(def))
        .is_some_and(|i| {
            let self_ty = tcx.type_of(i).instantiate_identity().skip_normalization();
            matches!(self_ty.peel_refs().kind(), ty::Adt(adt, _) if in_collection(adt.did()))
        })
        // A function nested in such a method body (`Drain`'s
        // `join_head_and_tail_wrapping`).
        || (tcx.impl_of_assoc(def).is_none()
            && tcx.opt_parent(def).is_some_and(|p| {
                tcx.def_kind(p).is_fn_like() && in_collection(def)
            }))
}
// An item of `BTreeMap` and `BTreeSet`, whose code is spread over free functions,
// closures and impls for core's types.
fn btree_item(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.crate_name(def.krate).as_str() == "alloc"
        && tcx
            .def_path(def)
            .to_string_no_crate_verbose()
            .starts_with("::collections::btree::")
}
// A raw pointer to a node of a `BTreeMap`. Its type is private to alloc, whose
// pointers are to the start of a node.
fn btree_node_pointer(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    let node = t.builtin_deref(true).and_then(|t| t.ty_adt_def());
    node.is_some_and(|def| {
        btree_item(tcx, def.did()) && tcx.item_name(def.did()).as_str() == "LeafNode"
    })
}
// A method of `Vec`, `String` or a reference to one (`IntoIterator for &Vec`,
// `Pattern for &String`), of the `RawVec` a `Vec` holds, or the conversion of a
// `Vec` to an array. Their bodies are field reads and pointer casts, except the
// growth and the free that the driver replaces.
fn vec_method(tcx: TyCtxt<'_>, def: DefId) -> bool {
    tcx.impl_of_assoc(def).is_some_and(|i| {
        let self_ty = tcx
            .type_of(i)
            .instantiate_identity()
            .skip_normalization()
            .peel_refs();
        let ty::Adt(adt, _) = self_ty.kind() else {
            // `TryFrom<Vec<T>> for [T; N]`; core's impls for an array are not alloc's.
            return self_ty.is_array()
                && tcx.item_name(def).as_str() == "try_from"
                && tcx.crate_name(def.krate).as_str() == "alloc";
        };
        tcx.crate_name(adt.did().krate).as_str() == "alloc"
            && (matches!(
                tcx.item_name(adt.did()).as_str(),
                "Vec" | "RawVec" | "RawVecInner" | "Global" | "IntoIter" | "String"
            ) || (tcx.item_name(adt.did()).as_str() == "DropGuard"
                && tcx
                    .def_path_str(adt.did())
                    .starts_with("<std::vec::IntoIter<")))
    })
}
// From a `Box<T>` to the raw pointer it holds: `Box.0: Unique`,
// `Unique.pointer: NonNull`, `NonNull.pointer`.
const BOX_POINTER: [Projection; 3] = [Projection::Field(0); 3];
// T, if t is a `Box<T>` of the global allocator laid out as BOX_POINTER says.
fn boxed<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    freed_globally(tcx, t)
        .filter(|_| matches!(t.kind(), ty::Adt(_, args) if !args.type_at(1).is_ref()))
}
// As `boxed`, but also T of a `Box<T, &Global>` (a `LinkedList` node): dropping one
// frees its pointer like a `Box<T>`, but its allocator field is not zero-sized.
fn freed_globally<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let ty::Adt(def, args) = t.kind() else {
        return None;
    };
    if !def.is_box()
        || !matches!(args.type_at(1).peel_refs().kind(),
        ty::Adt(a, _) if tcx.is_lang_item(a.did(), LangItem::GlobalAlloc))
    {
        return None;
    }
    let mut field = t;
    for _ in 0..3 {
        let ty::Adt(def, args) = field.kind() else {
            return None;
        };
        field = def.non_enum_variant().fields.iter().next()?.ty(tcx, args);
    }
    let pointee = args.type_at(0);
    if let ty::Pat(base, _) = field.kind() {
        field = *base;
    }
    match field.kind() {
        ty::RawPtr(p, _) if *p == pointee => Some(pointee),
        _ => None,
    }
}
// How many single-field structs `outer` nests around `inner` (`Atomic<T>`
// holds `UnsafeCell<Align8<T>>`); with `widen`, a `bool` may sit in a `u8`.
fn wrapped<'tcx>(
    tcx: TyCtxt<'tcx>,
    mut outer: Ty<'tcx>,
    inner: Ty<'tcx>,
    widen: bool,
) -> Option<usize> {
    let env = ty::TypingEnv::fully_monomorphized();
    let mut depth = 0;
    // `NonNull::as_ptr` transmutes the `*const T` inside to a `*mut T`, and
    // core's precondition checks to a `*const ()`.
    let same = |a: Ty<'tcx>, b: Ty<'tcx>| match (a.kind(), b.kind()) {
        (ty::RawPtr(p, _), ty::RawPtr(q, _)) => {
            p == q || (thin_pointer(tcx, a) && thin_pointer(tcx, b))
        }
        _ => a == b,
    };
    while !same(outer, inner) && !(widen && inner.is_bool() && outer == tcx.types.u8) {
        if let ty::Pat(base, _) = outer.kind() {
            outer = *base;
            continue;
        }
        let ty::Adt(def, args) = outer.kind() else {
            return None;
        };
        if !def.is_struct() {
            return None;
        }
        let [field] = &def.non_enum_variant().fields.raw[..] else {
            return None;
        };
        outer = tcx
            .try_normalize_erasing_regions(env, ty::Unnormalized::new(field.ty(tcx, args)))
            .ok()?;
        depth += 1;
    }
    (depth > 0).then_some(depth)
}
// `&[T]` to `&[MaybeUninit<T>]`, as core's `write_copy_of_slice` reads its source.
fn slice_to_uninit<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    let (ty::Ref(_, from, ty::Mutability::Not), ty::Ref(_, to, ty::Mutability::Not)) =
        (from.kind(), to.kind())
    else {
        return false;
    };
    matches!((from.kind(), to.kind()), (ty::Slice(from), ty::Slice(to))
        if maybe_uninit(tcx, *to)
            && matches!(to.kind(), ty::Adt(_, args) if args.type_at(0) == *from))
}
// `Option<NonZero<T>>`, the result of `NonZero::new`.
fn nonzero_option<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(t.kind(), ty::Adt(option, args)
        if tcx.is_diagnostic_item(rustc_span::sym::Option, option.did())
            && matches!(args.type_at(0).kind(), ty::Adt(nonzero, _)
                if tcx.item_name(nonzero.did()).as_str() == "NonZero"
                    && tcx.crate_name(nonzero.did().krate).as_str() == "core"))
}
// A raw pointer to a sized type: an address without metadata.
// A pointer to a zero-sized type: moving it by any count leaves the address.
fn zst_pointee<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    t.builtin_deref(true)
        .and_then(|pointee| tcx.layout_of(env.as_query_input(pointee)).ok())
        .is_some_and(|layout| layout.is_zst())
}

// `byte_add`, `byte_sub`, `byte_offset` and `byte_offset_from` of core.
fn byte_offset_method(tcx: TyCtxt<'_>, id: DefId) -> bool {
    tcx.crate_name(id.krate).as_str() == "core"
        && matches!(
            tcx.item_name(id).as_str(),
            "byte_add" | "byte_sub" | "byte_offset" | "byte_offset_from"
        )
}

// The pointees of a raw pointer cast that changes them; a slice pointer's is
// its element. The alignment check rustc inserts at a dereference casts to
// `*const ()` and takes the address; a `()` pointee reads no byte.
fn retyped<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> Option<[Ty<'tcx>; 2]> {
    let env = ty::TypingEnv::fully_monomorphized();
    let element = |t: Ty<'tcx>| match t.kind() {
        ty::RawPtr(inner, _) if inner.is_slice() => inner.sequence_element_type(tcx),
        ty::RawPtr(inner, _) => *inner,
        _ => t,
    };
    let (from, to) = (element(from), element(to));
    (from != to && !to.is_unit() && from.is_sized(tcx, env) && to.is_sized(tcx, env))
        .then_some([from, to])
}

// What the words of a type are to `retypes_vtable`: the address of a vtable, or
// that of a value which holds or points to one.
#[derive(PartialEq, Eq, Hash)]
enum VtableWord<'tcx> {
    Vtable,
    Pointer(Ty<'tcx>),
}
// Those words by their byte offsets in `t`, added to `at`. None if there may be others.
fn vtable_words<'tcx>(
    tcx: TyCtxt<'tcx>,
    layout: ty::layout::TyAndLayout<'tcx>,
    at: u64,
    words: &mut std::collections::HashSet<(u64, VtableWord<'tcx>)>,
) -> Option<()> {
    let cx = ty::layout::LayoutCx::new(tcx, ty::TypingEnv::fully_monomorphized());
    if let ty::Pat(base, _) = *layout.ty.kind() {
        let base = tcx.layout_of(cx.typing_env.as_query_input(base)).ok()?;
        return vtable_words(tcx, base, at, words);
    }
    if let ty::Ref(_, t, _) | ty::RawPtr(t, _) = *layout.ty.kind() {
        if has_vtable(tcx, layout.ty) {
            let word = tcx.data_layout.pointer_size().bytes();
            words.insert((at + word, VtableWord::Vtable));
        } else if leads_to_vtable(tcx, t) {
            words.insert((at, VtableWord::Pointer(t)));
        }
        return Some(());
    }
    if let ty::Array(element, length) = *layout.ty.kind() {
        if !leads_to_vtable(tcx, element) {
            return Some(());
        }
        // Longer ones are left out to bound the walk.
        if length.try_to_target_usize(tcx)? > 64 {
            return None;
        }
    }
    let fields = |layout: ty::layout::TyAndLayout<'tcx>, words: &mut _| {
        (0..layout.fields.count()).try_for_each(|i| {
            let offset = layout.fields.offset(i).bytes();
            vtable_words(tcx, layout.field(&cx, i), at + offset, words)
        })
    };
    if let rustc_abi::Variants::Multiple { variants, .. } = &layout.variants {
        for index in variants.indices() {
            fields(layout.for_variant(&cx, index), words)?;
        }
    }
    fields(layout, words)
}
// Whether `t` is a pointer whose second word is the address of a vtable.
fn has_vtable<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(*t.kind(), ty::Ref(_, t, _) | ty::RawPtr(t, _)
        if t.is_trait() || dyn_tail(tcx, t).is_some())
}
// Whether `t` is, holds or points to such a pointer, or may do so.
fn leads_to_vtable<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    has_vtable(tcx, t) || reaches(tcx, t, |t| has_vtable(tcx, t)) != Some(false)
}
// Whether a raw pointer to `from`, cast to one to `to`, could access the address of
// a vtable as another value, which would show that a tag stands for it (esbmc#14493).
// Words of different variants are not told apart; `foreign_layout_cast` rejects casts
// between different enums that hold pointers.
fn retypes_vtable<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    if !leads_to_vtable(tcx, from) && !leads_to_vtable(tcx, to) {
        return false;
    }
    let env = ty::TypingEnv::fully_monomorphized();
    let layout = |mut t: Ty<'tcx>| {
        while let ty::Array(element, _) | ty::Slice(element) = *t.kind() {
            t = element;
        }
        let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
        let mut words = Default::default();
        vtable_words(tcx, layout, 0, &mut words)?;
        Some((layout.size, words))
    };
    let (Some(a), Some(b)) = (layout(from), layout(to)) else {
        return true;
    };
    a != b
}
// The types that raw pointers in the crate point to, from its expressions and
// bindings, also those that are coerced.
fn raw_pointees<'tcx>(tcx: TyCtxt<'tcx>) -> std::collections::HashSet<Ty<'tcx>> {
    let mut found = std::collections::HashSet::new();
    let mut add = |t: Ty<'tcx>| {
        let types = t.walk().filter_map(|arg| arg.as_type());
        found.extend(types.filter_map(|t| match *t.kind() {
            ty::RawPtr(inner, _) => Some(inner),
            ty::Adt(def, args) if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()) => {
                Some(args.type_at(0))
            }
            _ => None,
        }));
    };
    for id in tcx.hir_body_owners() {
        let results = tcx.typeck(id);
        let types = results.node_types().items_in_stable_order();
        types.into_iter().for_each(|(_, t)| add(*t));
        for (_, list) in results.adjustments().items_in_stable_order() {
            list.iter().for_each(|adjustment| add(adjustment.target));
        }
    }
    found
}
// The rejection of the first of `types.vtable_casts` that could reach a vtable.
fn vtable_read<'tcx>(tcx: TyCtxt<'tcx>, types: &Types<'tcx>) -> Option<String> {
    let fields = types
        .field_pointers
        .iter()
        .filter(|_| types.pointers_change);
    let mut casts = types.vtable_casts.iter().chain(fields).peekable();
    if types.dyn_sources.is_empty() || casts.peek().is_none() {
        return None;
    }
    // A generic function's pointers may lead to one in some instance.
    let (generic, pointees): (Vec<_>, Vec<_>) = raw_pointees(tcx)
        .into_iter()
        .partition(ty::TypeVisitableExt::has_param);
    let env = ty::TypingEnv::fully_monomorphized();
    let pointees: Vec<_> = pointees
        .into_iter()
        .map(|t| {
            tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
                .unwrap_or(t)
        })
        .collect();
    // Behind a pointer to a `dyn` is a value of a type coerced to it.
    let exposed = |from: Ty<'tcx>, to: Ty<'tcx>| {
        let concrete = |object| dyn_cases(tcx, types, object).into_iter().map(|(_, t)| t);
        if from.is_trait() {
            return concrete(from).any(|t| retypes_vtable(tcx, t, to));
        }
        retypes_vtable(tcx, from, to)
            || dyn_tail(tcx, from)
                .is_some_and(|tail| concrete(tail).any(|t| leads_to_vtable(tcx, t)))
    };
    let cast = casts.find(|(from, to, _)| match *from {
        Some(from) => exposed(from, *to),
        None => !generic.is_empty() || pointees.iter().any(|&from| exposed(from, *to)),
    });
    cast.map(|(.., rejection)| rejection.clone())
}

// A raw pointer cast between pointees of different types where the layout of
// either is not rustc's (esbmc#12851): an access through the new type could pass
// a bounds check that Rust's layout fails.
fn foreign_layout_cast<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    retyped(tcx, from, to).is_some_and(|ts| ts.iter().any(|&t| !rust_layout(tcx, t, 0)))
}

// `<[T]>::get_disjoint_unchecked_mut::<I, N>`: the index type `I` is the
// second type argument, after the element type. `usize` is 0, `Range<usize>`
// 1 and `RangeInclusive<usize>` 2.
fn get_disjoint_unchecked_mut_index<'tcx>(
    tcx: TyCtxt<'tcx>,
    id: DefId,
    args: ty::GenericArgsRef<'tcx>,
) -> Option<usize> {
    if tcx.crate_name(id.krate).as_str() != "core"
        || tcx.item_name(id).as_str() != "get_disjoint_unchecked_mut"
    {
        return None;
    }
    let index = args.types().nth(1)?;
    if index == tcx.types.usize {
        return Some(0);
    }
    let ty::Adt(def, range_args) = index.kind() else {
        return None;
    };
    if range_args.types().next() != Some(tcx.types.usize) {
        return None;
    }
    if tcx.is_lang_item(def.did(), LangItem::Range) {
        Some(1)
    } else if tcx.is_lang_item(def.did(), LangItem::RangeInclusiveStruct) {
        Some(2)
    } else {
        None
    }
}

// `copy_to`, `copy_from` and their `_nonoverlapping` forms on a raw pointer
// or a `NonNull` of a sized pointee: whether the copy may overlap, and whether
// the receiver is the source.
fn pointer_copy_method(tcx: TyCtxt<'_>, id: DefId) -> Option<(bool, bool)> {
    let method = match tcx.item_name(id).as_str() {
        "copy_to" => (true, true),
        "copy_to_nonoverlapping" => (false, true),
        "copy_from" => (true, false),
        "copy_from_nonoverlapping" => (false, false),
        _ => return None,
    };
    (tcx.crate_name(id.krate).as_str() == "core"
        && tcx.impl_of_assoc(id).is_some_and(|i| {
            matches!(tcx.type_of(i).skip_binder().kind(), ty::RawPtr(..))
                || matches!(tcx.type_of(i).skip_binder().kind(),
                    ty::Adt(def, _) if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))
        }))
    .then_some(method)
}

// `slice::from_raw_parts` and `from_raw_parts_mut`.
fn slice_from_raw_parts(tcx: TyCtxt<'_>, id: DefId) -> bool {
    tcx.crate_name(id.krate).as_str() == "core"
        && matches!(
            tcx.item_name(id).as_str(),
            "from_raw_parts" | "from_raw_parts_mut"
        )
        && tcx
            .fn_sig(id)
            .skip_binder()
            .output()
            .skip_binder()
            .builtin_deref(true)
            .is_some_and(|pointee| pointee.is_slice())
}
// The pointee of a thin raw pointer or a `NonNull` of a sized type.
fn thin_pointee<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    let sized = |p: Ty<'tcx>| p.is_sized(tcx, ty::TypingEnv::fully_monomorphized());
    match t.kind() {
        ty::RawPtr(pointee, _) if sized(*pointee) => Some(*pointee),
        ty::Adt(def, args)
            if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did())
                && sized(args.type_at(0)) =>
        {
            Some(args.type_at(0))
        }
        _ => None,
    }
}
// The pointee whose drop glue `drop_in_place` runs: a sized type, a slice, a
// `dyn` value or a struct that ends in either.
fn dropped_pointee<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<Ty<'tcx>> {
    match t.kind() {
        ty::RawPtr(pointee, _)
            if pointee.is_slice()
                || pointee.is_trait()
                || unsized_tail(tcx, *pointee).is_some() =>
        {
            Some(*pointee)
        }
        _ => thin_pointee(tcx, t),
    }
}
// A copy in a `core` or `vec_iterator_item` body, or in one that
// shifts the bytes of a `String`, between raw pointers to integers is one `memcpy`
// or `memmove`, so it is modelled without a loop. The copies that move elements in
// `copy_from_slice`, `ptr::swap`, `VecDeque`, `Vec::insert`, `remove`, `swap_remove`, `split_off`,
// `<[T]>::repeat`, the drop of a `Drain`, core's sorts and the conversion of a slice or
// `Vec` to an `Rc`, `Arc` or `Box` are modelled for every sized element: a loop if it is
// not an integer. `make_mut` and `from` a `Box` of `Rc` and `Arc` copy the bytes of the value,
// and `clone_one` the value that `make_mut` or the `clone` of a `Box` clones.
// alloc's growth of a `Vec` copies a symbolic size from another alignment and stays unmodelled.
fn core_copy<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, src: &Ty<'tcx>, dst: &Ty<'tcx>) -> bool {
    let owner = body.source.def_id();
    let integer = |t: &Ty<'tcx>| matches!(t.kind(), ty::RawPtr(p, _) if p.is_integral());
    let in_vec_deque = || {
        tcx.crate_name(owner.krate).as_str() == "alloc"
            && tcx
                .def_path(owner)
                .to_string_no_crate_verbose()
                .starts_with("::collections::vec_deque::")
    };
    if matches!(
        tcx.def_path_str(owner).as_str(),
        "std::ptr::swap"
            | "std::vec::Vec::<T, A>::insert_mut"
            | "std::vec::Vec::<T, A>::try_remove"
            | "std::vec::Vec::<T, A>::swap_remove"
            | "std::vec::Vec::<T, A>::split_off"
            | "std::slice::<impl [T]>::repeat"
            | "std::rc::Rc::<T, A>::make_mut"
            | "std::sync::Arc::<T, A>::make_mut"
            | "std::rc::Rc::<T, A>::from_box_in"
            | "std::sync::Arc::<T, A>::from_box_in"
            | "std::rc::Rc::<[T]>::copy_from_slice"
            | "std::sync::Arc::<[T]>::copy_from_slice"
            | "<std::rc::Rc<[T], A> as std::convert::From<std::vec::Vec<T, A>>>::from"
            | "<std::sync::Arc<[T], A> as std::convert::From<std::vec::Vec<T, A>>>::from"
            | "<T as std::clone::uninit::CopySpec>::clone_one"
            | "<T as std::clone::uninit::CopySpec>::clone_slice"
    ) || tcx.def_path(owner).to_string_no_crate_verbose() == "::slice::copy_from_slice_impl"
        || core_sort_item(tcx, owner)
        || vec_drain_item(tcx, owner)
        || btree_item(tcx, owner)
        || in_vec_deque()
    {
        return thin_pointer(tcx, *src) && thin_pointer(tcx, *dst);
    }
    let in_string_shift = || {
        matches!(
            tcx.def_path_str(owner).as_str(),
            "std::string::String::insert"
                | "std::string::String::insert_str"
                | "std::string::String::remove"
                | "std::string::String::remove_matches"
        )
    };
    let krate = tcx.crate_name(owner.krate);
    (krate.as_str() == "core"
        || krate.as_str() == "alloc" && in_string_shift()
        || vec_iterator_item(tcx, owner))
        && integer(src)
        && integer(dst)
}
// Asserts that the raw pointer `pointer` is a multiple of `align`.
fn aligned(pointer: FfiOperand, align: rustc_abi::Align) -> Statement {
    Statement {
        op: Op::Aligned,
        lhs: pointer,
        variant: align.bytes() as usize,
        ..Default::default()
    }
}
// Size 0 and alignment 1: an access reads no byte and every address will do.
fn byteless<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    tcx.layout_of(env.as_query_input(t))
        .is_ok_and(|layout| layout.is_zst() && layout.align.abi.bytes() == 1)
}
// A raw pointer or `NonNull` to such a type.
fn byteless_pointee<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    thin_pointee(tcx, t).is_some_and(|pointee| byteless(tcx, pointee))
}
fn thin_pointer<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    matches!(t.kind(), ty::RawPtr(pointee, _)
        if pointee.is_sized(tcx, ty::TypingEnv::fully_monomorphized()))
}
// A cast or transmute of a function pointer to a raw pointer or to its address.
fn fn_to_pointer<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    from.is_fn_ptr() && (thin_pointer(tcx, to) || to == tcx.types.usize)
}
// Whether `f` has the signature of the `fn` pointer type `t`. A constant may hold
// one of another signature, which a `transmute` made of it.
fn has_signature<'tcx>(tcx: TyCtxt<'tcx>, f: ty::Instance<'tcx>, t: Ty<'tcx>) -> bool {
    let sig = match (f.def, f.args.types().next().map(|t| t.kind())) {
        (ty::InstanceKind::ClosureOnceShim { .. }, Some(ty::Closure(_, args))) => {
            tcx.signature_unclosure(args.as_closure().sig(), rustc_hir::Safety::Safe)
        }
        _ => tcx.normalize_erasing_regions(
            ty::TypingEnv::fully_monomorphized(),
            tcx.fn_sig(f.def_id()).instantiate(tcx, f.args),
        ),
    };
    let [sig, expected] = [sig, t.fn_sig(tcx)].map(|sig| {
        tcx.erase_and_anonymize_regions(tcx.instantiate_bound_regions_with_erased(sig))
    });
    sig.inputs_and_output == expected.inputs_and_output
        && sig.abi() == expected.abi()
        && sig.c_variadic() == expected.c_variadic()
}
// The static that alloc's `Default` of `Arc<str>`, `Arc<CStr>` and `Arc<[T]>` share.
fn empty_arc_static(tcx: TyCtxt<'_>, def: DefId) -> bool {
    !def.is_local() && static_name(tcx, def) == "alloc::sync::STATIC_INNER_SLICE"
}
fn static_symbol<'tcx>(tcx: TyCtxt<'tcx>, def: DefId) -> &'tcx str {
    tcx.symbol_name(ty::Instance::mono(tcx, def)).name
}
// The name of a static's global. Unlike `def_path_str`, it tells apart statics of
// one name declared in different blocks. The `extern` declarations of one symbol
// are one static. A crate may be named `alloc` itself.
fn static_name(tcx: TyCtxt<'_>, def: DefId) -> String {
    if tcx.is_foreign_item(def) {
        return static_symbol(tcx, def).to_string();
    }
    let path = tcx.def_path(def).to_string_no_crate_verbose();
    match tcx.crate_name(def.krate).as_str() {
        "alloc" if def.is_local() => format!("crate{path}"),
        name => format!("{name}{path}"),
    }
}
fn is_type_id(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::TypeId))
}
// Whether `t` is, holds or points to a `TypeId`, or may do so.
fn holds_type_id<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    is_type_id(tcx, t) || reaches(tcx, t, |t| is_type_id(tcx, t)) != Some(false)
}
// The two halves of a `TypeId`'s 128-bit hash, declared as pointers in core.
fn type_id_data<'tcx>(tcx: TyCtxt<'tcx>) -> Ty<'tcx> {
    Ty::new_array(tcx, tcx.types.usize, 2)
}
// Where the integers of a type lie, as ranges of bytes in order, if it is only
// integers, arrays, tuples and structs of them; the other bytes are padding.
// Every bit pattern of such a type is valid, unless `niches` also admits
// `bool`, `char` and enums without fields.
fn data_ranges<'tcx>(
    tcx: TyCtxt<'tcx>,
    t: Ty<'tcx>,
    niches: bool,
) -> Option<Vec<std::ops::Range<u64>>> {
    let env = ty::TypingEnv::fully_monomorphized();
    let t = tcx
        .try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
        .ok()?;
    let layout = tcx.layout_of(env.as_query_input(t)).ok()?;
    let size = layout.size.bytes();
    if size == 0 || !(niches || layout.largest_niche.is_none()) || !rust_layout(tcx, t, 0) {
        return None;
    }
    let mut parts = match t.kind() {
        ty::Int(_) | ty::Uint(_) => return Some(vec![0..size]),
        ty::Bool | ty::Char if niches => return Some(vec![0..size]),
        ty::Adt(def, _) if niches && def.is_enum() && def.all_fields().next().is_none() => {
            let tag = enum_layout(tcx, t, 0)?.tag?;
            let tag = tcx.layout_of(env.as_query_input(tag)).ok()?.size.bytes();
            return (tag == size).then(|| vec![0..size]);
        }
        ty::Adt(..) if is_type_id(tcx, t) => {
            return data_ranges(tcx, type_id_data(tcx), niches);
        }
        ty::Array(element, _) => {
            let inner = data_ranges(tcx, *element, niches)?;
            let stride = tcx
                .layout_of(env.as_query_input(*element))
                .ok()?
                .size
                .bytes();
            if inner == [0..stride] {
                return Some(vec![0..size]);
            }
            // The C++ side takes the array apart element by element.
            if size / stride > 1 << 16 {
                return None;
            }
            (0..size / stride)
                .map(|i| (i * stride, inner.clone()))
                .collect()
        }
        ty::Tuple(ts) => field_ranges(tcx, &layout, ts.iter(), niches)?,
        ty::Adt(def, args) if def.is_struct() && !def.repr().simd() => field_ranges(
            tcx,
            &layout,
            def.all_fields().map(|f| f.ty(tcx, args)),
            niches,
        )?,
        _ => return None,
    };
    parts.sort_by_key(|(offset, _)| *offset);
    let mut result: Vec<std::ops::Range<u64>> = Vec::new();
    for (offset, ranges) in parts {
        for r in ranges {
            match result.last_mut() {
                Some(last) if last.end == offset + r.start => last.end = offset + r.end,
                _ => result.push(offset + r.start..offset + r.end),
            }
        }
    }
    Some(result)
}
// The offset of each field and the ranges of its integers.
fn field_ranges<'tcx>(
    tcx: TyCtxt<'tcx>,
    layout: &ty::layout::TyAndLayout<'tcx>,
    fields: impl Iterator<Item = Ty<'tcx>>,
    niches: bool,
) -> Option<Vec<(u64, Vec<std::ops::Range<u64>>)>> {
    fields
        .enumerate()
        .map(|(i, t)| {
            Some((
                layout.fields.offset(i).bytes(),
                data_ranges(tcx, t, niches)?,
            ))
        })
        .collect()
}
// The size of a type of integers as above without padding.
fn data_bytes<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>, niches: bool) -> Option<u64> {
    match data_ranges(tcx, t, niches)?[..] {
        [std::ops::Range { start: 0, end }] => {
            let env = ty::TypingEnv::fully_monomorphized();
            (tcx.layout_of(env.as_query_input(t)).ok()?.size.bytes() == end).then_some(end)
        }
        _ => None,
    }
}
// An enum of one byte whose tag is a niche of its one `bool` or `u8` payload
// (`ControlFlow<bool>`, `Option<bool>`), transmuted to a `u8`: the index of
// the untagged variant, and the byte of variant `v` minus `v`.
fn niche_byte<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> Option<(usize, u8)> {
    let env = ty::TypingEnv::fully_monomorphized();
    let (ty::Adt(def, args), ty::Uint(ty::UintTy::U8)) = (from.kind(), to.kind()) else {
        return None;
    };
    let layout = tcx.layout_of(env.as_query_input(from)).ok()?;
    let rustc_abi::Variants::Multiple {
        tag_encoding:
            rustc_abi::TagEncoding::Niche {
                untagged_variant,
                ref niche_variants,
                niche_start,
            },
        ..
    } = layout.variants
    else {
        return None;
    };
    if !def.is_enum() || layout.size.bytes() != 1 {
        return None;
    }
    let mut payload = 0;
    for (index, variant) in def.variants().iter_enumerated() {
        for f in &variant.fields {
            let t = tcx
                .try_normalize_erasing_regions(env, ty::Unnormalized::new(f.ty(tcx, args)))
                .ok()?;
            if tcx.layout_of(env.as_query_input(t)).ok()?.size.bytes() != 0 {
                if index != untagged_variant || !(t.is_bool() || t == tcx.types.u8) {
                    return None;
                }
                payload += 1;
            }
        }
    }
    let base = niche_start.wrapping_sub(niche_variants.start().as_u32() as u128);
    (payload == 1).then_some((untagged_variant.as_usize(), base as u8))
}
// `&str` as `&[u8]`: every `str` is a valid byte slice (the reverse needs UTF-8).
fn str_to_bytes<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    matches!((from.kind(), to.kind()),
        (ty::Ref(_, f, ty::Mutability::Not), ty::Ref(_, t, ty::Mutability::Not))
            if f.is_str() && *t == Ty::new_slice(tcx, tcx.types.u8))
}
// `[*const T; N]` as `[&T; N]`, or `[*mut T; N]` as `[&mut T; N]`, of a sized T:
// both sides are arrays of the same pointers.
fn pointer_array<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    let (ty::Array(from, n), ty::Array(to, m)) = (from.kind(), to.kind()) else {
        return false;
    };
    n == m
        && thin_pointer(tcx, *from)
        && matches!((from.kind(), to.kind()),
            (ty::RawPtr(p, a), ty::Ref(_, q, b)) if p == q && a == b)
}
// A transmute between two plain-data types of the same size.
fn plain_transmute<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    same_bytes(tcx, from, to, false)
}
// Whether every byte of an integer in `to` is one of an integer in `from`: the
// padding of `from` has no value, so reading an integer from it is undefined.
fn same_bytes<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>, niches: bool) -> bool {
    let ranges = |t| data_ranges(tcx, t, niches);
    from != to
        && ranges(from).zip(ranges(to)).is_some_and(|(from, to)| {
            to.iter()
                .all(|t| from.iter().any(|f| f.start <= t.start && t.end <= f.end))
        })
}
fn alignment<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> Option<rustc_abi::Align> {
    let env = ty::TypingEnv::fully_monomorphized();
    Some(tcx.layout_of(env.as_query_input(t)).ok()?.align.abi)
}
// Whether `t` is or holds a union of the crate.
fn holds_union<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let t = tcx.try_normalize_erasing_regions(env, ty::Unnormalized::new(t));
    t.is_ok_and(|t| match t.kind() {
        ty::Array(inner, _) => holds_union(tcx, *inner),
        ty::Tuple(ts) => ts.iter().any(|t| holds_union(tcx, t)),
        ty::Adt(def, args) if def.is_struct() => {
            def.all_fields().any(|f| holds_union(tcx, f.ty(tcx, args)))
        }
        _ => t.is_union(),
    })
}
// Whether `t` is or holds an array of structs, tuples or enums.
fn struct_array<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let inside = || components(tcx, t).into_iter();
    let is_struct = |t: Ty<'tcx>| matches!(t.kind(), ty::Adt(..) | ty::Tuple(_)) && !t.is_union();
    (t.is_array() && inside().any(is_struct))
        || ((t.is_array() || is_struct(t)) && inside().any(|t| struct_array(tcx, t)))
}
// A transmute to or from a union, or data that holds one.
fn union_transmute<'tcx>(tcx: TyCtxt<'tcx>, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    let accepted = |t: Ty<'tcx>| match t.kind() {
        ty::Adt(def, args) if def.is_union() => {
            !maybe_uninit(tcx, t)
                && !lazy_data(tcx, t)
                && union_fields(tcx, t, *def, args).is_some()
        }
        _ => discrete_data(tcx, t, 0),
    };
    from != to && accepted(from) && accepted(to) && (holds_union(tcx, from) || holds_union(tcx, to))
}
// A float and the unsigned integer of its width.
fn float_bits<'tcx>(from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
    matches!(
        (from.kind(), to.kind()),
        (ty::Float(ty::FloatTy::F32), ty::Uint(ty::UintTy::U32))
            | (ty::Uint(ty::UintTy::U32), ty::Float(ty::FloatTy::F32))
            | (ty::Float(ty::FloatTy::F64), ty::Uint(ty::UintTy::U64))
            | (ty::Uint(ty::UintTy::U64), ty::Float(ty::FloatTy::F64))
    )
}
// A call through a fn pointer, directly or through rustc's shim for a fn
// pointer passed as `F: Fn`.
fn calls_pointer<'tcx>(tcx: TyCtxt<'tcx>, func: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    match *func.kind() {
        ty::FnPtr(..) => true,
        ty::FnDef(id, args) => matches!(
            ty::Instance::try_resolve(tcx, env, id, args),
            Ok(Some(ty::Instance { def: ty::InstanceKind::FnPtrShim(_, receiver), .. }))
                if receiver.is_fn_ptr()
        ),
        _ => false,
    }
}
// Marks a local that only carries panic-message data (see panic_metadata).
const METADATA: usize = usize::MAX;
// The target of a call that never returns.
const NO_TARGET: usize = usize::MAX;
// Instances of one definition allowed on a call chain before it is taken as
// polymorphic recursion.
const MAX_SAME_DEF_DEPTH: usize = 8;
// `assert_eq!` passes an `AssertKind` and an `Option<fmt::Arguments>` to
// `assert_failed`, and `format_args!` builds `fmt::Argument`s into an
// `fmt::Arguments` for `panic_fmt`; they only shape the panic message.
fn panic_metadata(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    match t.kind() {
        ty::Array(inner, _) | ty::Slice(inner) | ty::Ref(_, inner, _) => {
            panic_metadata(tcx, *inner)
        }
        ty::Adt(def, args) => {
            let id = def.did();
            tcx.is_lang_item(id, LangItem::FormatArguments)
                || tcx.is_lang_item(id, LangItem::FormatArgument)
                || (tcx.crate_name(id.krate).as_str() == "core"
                    && matches!(tcx.item_name(id).as_str(), "AssertKind" | "ArgumentType"))
                || ((tcx.is_lang_item(id, LangItem::Option)
                    || tcx.is_diagnostic_item(rustc_span::sym::NonNull, id))
                    && panic_metadata(tcx, args.type_at(0)))
        }
        // The `fmt` function `fmt::Argument::new` stores beside the value.
        ty::FnPtr(sig, _) => sig.skip_binder().inputs().last().is_some_and(|a| {
            matches!(a.kind(), ty::Ref(_, inner, _) if matches!(inner.kind(),
                ty::Adt(def, _) if tcx.crate_name(def.did().krate).as_str() == "core"
                    && tcx.item_name(def.did()).as_str() == "Formatter"))
        }),
        _ => false,
    }
}
// Whether formatting a `t` with the trait of `format`, the name in `fmt::Argument::new_*`, runs
// only code of the library and of derived `Debug` impls. That returns `Ok`, and has no effect
// but its output. In a crate with `unsafe` code it may read invalid memory.
fn formats_silently<'tcx>(tcx: TyCtxt<'tcx>, format: &str, t: Ty<'tcx>) -> bool {
    let plain = |t: Ty<'tcx>| t.is_primitive() || t.is_str();
    if plain(t.peel_refs()) || (format == "pointer" && t.is_any_ptr()) {
        return true;
    }
    if crate_unsafe(tcx) || !matches!(format, "display" | "debug") {
        return false;
    }
    let mut seen = std::collections::HashSet::new();
    let mut left = vec![t];
    while let Some(t) = left.pop() {
        if plain(t) || !seen.insert(t) {
            continue;
        }
        match t.kind() {
            _ if seen.len() > COMPONENT_LEVELS => return false,
            // The owned type of a `Cow` is not one of its arguments.
            ty::Ref(..) => left.extend(components(tcx, t)),
            ty::Adt(..) if is_cow(tcx, t) => left.extend(components(tcx, t)),
            ty::Adt(def, args) if library_format(tcx, format, def.did()) => {
                let generics = tcx.generics_of(def.did());
                let shown = args.iter().enumerate().filter(|(i, _)| {
                    // Not the allocator or the hasher.
                    !matches!(generics.param_at(*i, tcx).name.as_str(), "A" | "S")
                });
                left.extend(shown.filter_map(|(_, arg)| arg.as_type()));
            }
            ty::Array(..) | ty::Slice(_) | ty::Tuple(_) if format == "debug" => {
                left.extend(components(tcx, t))
            }
            ty::Adt(..) if format == "debug" && derives_debug(tcx, t) => {
                left.extend(components(tcx, t))
            }
            _ => return false,
        }
    }
    true
}
// Whether the library's impl for the type `def` of the trait of `format` only formats the values
// of its type arguments. `Cell` and `RefCell` are left out: through them a value may hold itself,
// and formatting it never ends.
fn library_format(tcx: TyCtxt<'_>, format: &str, def: DefId) -> bool {
    let path = tcx.def_path_str(def);
    let forwards = matches!(
        path.as_str(),
        "std::boxed::Box" | "std::rc::Rc" | "std::string::String" | "std::sync::Arc"
    );
    let shows_contents = matches!(
        path.as_str(),
        "std::collections::BTreeMap"
            | "std::collections::BTreeSet"
            | "std::collections::BinaryHeap"
            | "std::collections::HashMap"
            | "std::collections::HashSet"
            | "std::collections::LinkedList"
            | "std::collections::VecDeque"
            | "std::option::Option"
            | "std::result::Result"
            | "std::vec::Vec"
    );
    !def.is_local() && (forwards || format == "debug" && shows_contents)
}
// Whether the `Debug` impl for `t` is that of the standard `derive(Debug)`.
fn derives_debug<'tcx>(tcx: TyCtxt<'tcx>, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let resolve = |debug| {
        let method = tcx.associated_item_def_ids(debug)[0];
        ty::Instance::try_resolve(tcx, env, method, tcx.mk_args(&[t.into()])).ok()?
    };
    tcx.get_diagnostic_item(rustc_span::sym::Debug)
        .and_then(resolve)
        .and_then(|callee| tcx.impl_of_assoc(callee.def_id()))
        .is_some_and(|i| tcx.is_builtin_derived(i))
}
// A `&dyn Debug`.
fn debug_object(tcx: TyCtxt<'_>, t: Ty<'_>) -> bool {
    matches!(t.kind(), ty::Ref(_, inner, _) if matches!(inner.kind(),
        ty::Dynamic(predicates, ..) if predicates.principal_def_id()
            .is_some_and(|id| tcx.is_diagnostic_item(rustc_span::sym::Debug, id))))
}
// Whether `body` passes a `&dyn Debug` to core's `unwrap_failed`, as `Result::unwrap` and
// `expect` do, which only formats it into the panic message.
fn fails_unwrap<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>) -> bool {
    body.basic_blocks.iter().any(|block| {
        matches!(&block.terminator().kind, TerminatorKind::Call { func, .. }
            if matches!(*func.ty(&body.local_decls, tcx).kind(), ty::FnDef(id, _)
                if tcx.crate_name(id.krate).as_str() == "core"
                    && tcx.def_path(id).to_string_no_crate_verbose() == "::result::unwrap_failed"))
    })
}
// A part of a format template: literal text, or a placeholder for the argument
// of that index, whose options are None if the runtime does not format with them.
enum Piece {
    Text(String),
    Argument {
        index: usize,
        options: Option<FormatOptions>,
    },
}
// The width or precision of a placeholder: a constant, or that of the argument at this index.
#[derive(Clone, Copy)]
enum Count {
    Constant(u16),
    Argument(usize),
}
// core's `FormattingOptions`.
#[derive(Clone, Copy)]
struct FormatOptions {
    flags: u32,
    width: Count,
    precision: Count,
}
// The options of the placeholder that starts with `head` and has these `fields`.
fn format_options(head: u8, mut fields: &[u8]) -> Option<FormatOptions> {
    const FLAGS: u8 = 1;
    const WIDTH: u8 = 2;
    const PRECISION: u8 = 4;
    const WIDTH_ARGUMENT: u8 = 16;
    const PRECISION_ARGUMENT: u8 = 32;
    const FILL: u32 = (1 << 21) - 1;
    const DEBUG_HEX: u32 = 3 << 25;
    // Those of `{}`: filled with spaces, no alignment.
    let mut flags = 3 << 29 | ' ' as u32;
    if head & FLAGS != 0 {
        flags = u32::from_le_bytes(*fields.split_off(..4)?.first_chunk()?);
    }
    let mut count = |present, argument| {
        if head & present == 0 {
            return Some(Count::Constant(0));
        }
        let count = u16::from_le_bytes(*fields.split_off(..2)?.first_chunk()?);
        Some(if head & argument != 0 {
            Count::Argument(count.into())
        } else {
            Count::Constant(count)
        })
    };
    let options = FormatOptions {
        flags,
        width: count(WIDTH, WIDTH_ARGUMENT)?,
        precision: count(PRECISION, PRECISION_ARGUMENT)?,
    };
    (flags & FILL < 0x80 && flags & DEBUG_HEX == 0).then_some(options)
}
// The parts a format template encodes (see rustc_ast_lowering's format.rs).
fn format_template(mut bytes: &[u8]) -> Option<Vec<Piece>> {
    let mut pieces = Vec::new();
    let mut next = 0;
    let text = |bytes: &[u8]| Some(Piece::Text(String::from_utf8(bytes.to_vec()).ok()?));
    loop {
        let (&head, rest) = bytes.split_first()?;
        bytes = rest;
        let skip = match head {
            0 => return Some(pieces),
            1..0x80 => {
                pieces.push(text(bytes.get(..head.into())?)?);
                head.into()
            }
            0x80 => {
                let len: usize = u16::from_le_bytes(bytes.get(..2)?.try_into().ok()?).into();
                pieces.push(text(bytes.get(2..2 + len)?)?);
                2 + len
            }
            // A placeholder: optional flags (4 bytes), then width,
            // precision and argument position (2 bytes each).
            0xC0.. => {
                let skip = [0x01, 0x02, 0x04, 0x08]
                    .iter()
                    .zip([4, 2, 2, 2])
                    .filter(|(bit, _)| head & **bit != 0)
                    .map(|(_, n)| n)
                    .sum();
                if head & 0x08 != 0 {
                    let position = bytes.get(..skip)?.last_chunk()?;
                    next = u16::from_le_bytes(*position).into();
                }
                pieces.push(Piece::Argument {
                    index: next,
                    options: format_options(head, bytes.get(..skip)?),
                });
                next += 1;
                skip
            }
            _ => return None,
        };
        bytes = bytes.get(skip..)?;
    }
}
// The text of a `&str` constant.
fn constant_str<'tcx>(tcx: TyCtxt<'tcx>, op: &Operand<'tcx>) -> Option<String> {
    let Operand::Constant(c) = op else {
        return None;
    };
    let Const::Val(value @ (ConstValue::Slice { .. } | ConstValue::Indirect { .. }), _) = c.const_
    else {
        return None;
    };
    let bytes = value.try_get_slice_bytes_for_diagnostics(tcx)?;
    String::from_utf8(bytes.to_vec()).ok()
}
// The first value assigned to a place.
fn assigned<'a, 'tcx>(body: &'a Body<'tcx>, p: Place<'tcx>) -> Option<&'a Rvalue<'tcx>> {
    body.basic_blocks
        .iter()
        .flat_map(|bb| &bb.statements)
        .find_map(|s| match &s.kind {
            StatementKind::Assign(pair) if pair.0 == p => Some(&pair.1),
            _ => None,
        })
}
// Whether a pointer in a core body is the `end_or_len` of a slice iterator over
// elements of size zero, which is their number and not an address.
fn slice_iter_length<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, op: &Operand<'tcx>) -> bool {
    if body.source.def_id().is_local() || !zst_pointee(tcx, op.ty(&body.local_decls, tcx)) {
        return false;
    }
    let mut op = op.clone();
    while let Operand::Copy(p) | Operand::Move(p) = op {
        if let Some((base, ProjectionElem::Field(field, _))) = p.as_ref().last_projection() {
            return matches!(base.ty(&body.local_decls, tcx).ty.kind(), ty::Adt(def, _)
                if tcx.crate_name(def.did().krate).as_str() == "core"
                    && def.is_struct()
                    && def.non_enum_variant().fields[field].name.as_str() == "end_or_len");
        }
        let Some(Rvalue::Use(next)) = assigned(body, p) else {
            return false;
        };
        op = next.clone();
    }
    false
}
// The `&str` constant a pointer was derived from, through the
// temporaries of `str::as_ptr` and its casts.
fn traced_str<'tcx>(tcx: TyCtxt<'tcx>, body: &Body<'tcx>, op: &Operand<'tcx>) -> Option<String> {
    let uses = count_uses(body);
    let mut op = op.clone();
    while matches!(op, Operand::Copy(_) | Operand::Move(_)) {
        let p = temporary(&uses, &op)?;
        op = match assigned(body, p)? {
            Rvalue::Use(next) | Rvalue::Cast(_, next, _) => next.clone(),
            Rvalue::RawPtr(_, q) | Rvalue::Ref(_, _, q)
                if q.projection.as_slice() == [ProjectionElem::Deref] =>
            {
                Operand::Copy(q.local.into())
            }
            _ => return None,
        };
    }
    constant_str(tcx, &op)
}
// The parts of the `&[u8; N]` format template passed to
// `Arguments::new`, followed back through the temporaries holding it.
fn format_pieces<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    op: &Operand<'tcx>,
) -> Option<Vec<Piece>> {
    let mut op = op.clone();
    loop {
        match op {
            Operand::Constant(c) => {
                let env = ty::TypingEnv::fully_monomorphized();
                let ConstValue::Scalar(interpret::Scalar::Ptr(ptr, _)) =
                    c.const_.eval(tcx, env, c.span).ok()?
                else {
                    return None;
                };
                let &ty::Ref(_, pointee, _) = c.const_.ty().kind() else {
                    return None;
                };
                let len = tcx.layout_of(env.as_query_input(pointee)).ok()?.size;
                let (provenance, offset) = ptr.into_raw_parts();
                let interpret::GlobalAlloc::Memory(memory) =
                    tcx.global_alloc(provenance.alloc_id())
                else {
                    return None;
                };
                let start = offset.bytes_usize();
                let bytes = memory
                    .inner()
                    .inspect_with_uninit_and_ptr_outside_interpreter(
                        start..start + len.bytes_usize(),
                    );
                return format_template(bytes);
            }
            Operand::Copy(p) | Operand::Move(p) if p.projection.is_empty() => {
                op = match assigned(body, p)? {
                    Rvalue::Use(next) | Rvalue::Cast(CastKind::Transmute, next, _) => next.clone(),
                    Rvalue::Ref(_, _, q) if q.projection.as_slice() == [ProjectionElem::Deref] => {
                        Operand::Copy(q.local.into())
                    }
                    _ => return None,
                };
            }
            _ => return None,
        }
    }
}
// The message of a format template, each placeholder printed as `{}`.
fn format_message<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    op: &Operand<'tcx>,
) -> Option<String> {
    let text = |piece| match piece {
        Piece::Text(text) => text,
        Piece::Argument { .. } => "{}".into(),
    };
    Some(
        format_pieces(tcx, body, op)?
            .into_iter()
            .map(text)
            .collect(),
    )
}
// The block whose terminator assigns `p` the result of a call, with the callee,
// its generic arguments and its operands. None unless there is exactly one.
type CallSite<'a, 'tcx> = (
    BasicBlock,
    DefId,
    ty::GenericArgsRef<'tcx>,
    Vec<&'a Operand<'tcx>>,
);
fn assigning_call<'a, 'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    p: Place<'tcx>,
) -> Option<CallSite<'a, 'tcx>> {
    let mut calls = body.basic_blocks.iter_enumerated().filter_map(|(id, bb)| {
        let TerminatorKind::Call {
            func,
            args,
            destination,
            ..
        } = &bb.terminator().kind
        else {
            return None;
        };
        let &ty::FnDef(callee, generics) = func.ty(&body.local_decls, tcx).kind() else {
            return None;
        };
        let operands = args.iter().map(|a| &a.node).collect();
        (*destination == p).then_some((id, callee, generics, operands))
    });
    calls.next().filter(|_| calls.next().is_none())
}
// A step of a `format!`: text to append, or the call of `Argument::new_display`
// or the like in `block` for a value of type `t`. The runtime appends it, given the
// other parameters of its `Append::append`, or calls another impl through its
// function `format`.
enum FormatStep<'tcx> {
    Text(String),
    // A `print!` of a scalar or text only reads it.
    Read {
        block: BasicBlock,
        t: Ty<'tcx>,
    },
    Argument {
        block: BasicBlock,
        t: Ty<'tcx>,
        format: &'static str,
        style: Option<u8>,
        options: FormatOptions,
    },
}
// The `fmt::Arguments` of a call that the runtime replaces.
struct FormatCall<'tcx> {
    // The capacity `format!` starts with.
    capacity: usize,
    // The arguments that are a width or precision, with the block of `Argument::from_usize`.
    counts: Vec<(usize, BasicBlock)>,
    steps: Vec<FormatStep<'tcx>>,
}
// The capacity that std's `format!` first gives its `String` for these pieces: core's
// `Arguments::estimated_capacity`.
fn estimated_capacity(pieces: &[Piece]) -> usize {
    let length: usize = pieces
        .iter()
        .map(|piece| match piece {
            Piece::Text(text) => text.len(),
            Piece::Argument { .. } => 0,
        })
        .sum();
    if length < 16 && matches!(pieces.first(), Some(Piece::Argument { .. })) {
        0
    } else {
        length * 2
    }
}
// Whether the `format` trait for `t` has an impl in the crate, in a library with MIR or in the
// runtime, or is called through a `dyn`.
fn formats_itself<'tcx>(tcx: TyCtxt<'tcx>, format: &str, t: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let core = tcx.lang_items().sized_trait().unwrap().krate;
    let path = format!("std::fmt::{format}");
    let mut traits = tcx.traits(core).iter();
    let format = traits.find(|&&t| tcx.def_path_str(t) == path);
    format.is_some_and(|&format| {
        let method = tcx.associated_item_def_ids(format)[0];
        let args = tcx.mk_args(&[t.into()]);
        let callee = ty::Instance::try_resolve(tcx, env, method, args);
        let callee = callee.ok().flatten();
        callee
            .and_then(|callee| model_instance(tcx, method, args, callee))
            .is_some_and(|callee| {
                matches!(callee.def, ty::InstanceKind::Virtual(..)) || lowerable(tcx, callee.def)
            })
    })
}
// The call of an inherent method of `fmt::Arguments` that makes the one in `p`. A function of
// the crate can have the same name.
fn arguments_call<'a, 'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &'a Body<'tcx>,
    p: Place<'tcx>,
) -> Option<CallSite<'a, 'tcx>> {
    assigning_call(tcx, body, p).filter(|&(_, constructor, ..)| {
        method_owner(tcx, constructor)
            .is_some_and(|owner| tcx.is_lang_item(owner, LangItem::FormatArguments))
    })
}
// The constant `text`, of type `&str` or `&[u8]`.
fn text_constant<'tcx>(
    tcx: TyCtxt<'tcx>,
    text: &str,
    pointee: Ty<'tcx>,
    span: rustc_span::Span,
) -> Operand<'tcx> {
    let value = ConstValue::Slice {
        alloc_id: tcx.allocate_bytes_dedup(text.as_bytes(), 0),
        meta: text.len() as u64,
    };
    let t = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, pointee);
    Operand::Constant(Box::new(ConstOperand {
        span,
        user_ty: None,
        const_: Const::Val(value, t),
    }))
}
// The call whose steps append the `fmt::Arguments` in `arguments` to a `String`. If it is
// `printed`, only those with an effect beside the output. None if the runtime does not
// format one of them.
fn format_call<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    arguments: &Operand<'tcx>,
    printed: bool,
) -> Option<FormatCall<'tcx>> {
    let (_, constructor, _, operands) = arguments_call(tcx, body, arguments.place()?)?;
    let (template, array) = match (tcx.item_name(constructor).as_str(), &operands[..]) {
        ("from_str" | "from_str_nonconst", [text]) => {
            let mut call = FormatCall {
                capacity: 0,
                counts: vec![],
                steps: vec![],
            };
            if !printed {
                let text = constant_str(tcx, text)?;
                call.capacity = text.len();
                call.steps.push(FormatStep::Text(text));
            }
            return Some(call);
        }
        ("new", [template, array]) => (template, array),
        _ => return None,
    };
    let mut place = array.place()?;
    let arguments = loop {
        match assigned(body, place)? {
            // `&array`, or the reborrow `&*reference`.
            Rvalue::Ref(_, _, q) if matches!(q.projection[..], [] | [ProjectionElem::Deref]) => {
                place = q.local.into()
            }
            Rvalue::Use(op) => place = op.place()?,
            Rvalue::Aggregate(_, arguments) => break arguments,
            _ => return None,
        }
    };
    let step = |piece| {
        let (index, options) = match piece {
            Piece::Text(_) if printed => return Some(None),
            Piece::Text(text) => return Some(Some(FormatStep::Text(text))),
            Piece::Argument { index, options } => (index, options),
        };
        let argument = arguments.iter().nth(index)?.place()?;
        let (block, constructor, generics, _) = assigning_call(tcx, body, argument)?;
        let t = generics.types().next()?;
        let constructor = tcx.item_name(constructor);
        let name = constructor.as_str().strip_prefix("new_")?;
        if printed && formats_silently(tcx, name, t) {
            let read = crate_unsafe(tcx) && name != "pointer";
            return Some(read.then_some(FormatStep::Read { block, t }));
        }
        let (format, of, style) = FORMATS.into_iter().find(|format| format.0 == name)?;
        let style = appends(tcx, t.peel_refs()).then_some(style);
        if style.is_none() && !formats_itself(tcx, of, t.peel_refs()) {
            return None;
        }
        Some(Some(FormatStep::Argument {
            block,
            t,
            format,
            style,
            options: options?,
        }))
    };
    let pieces = format_pieces(tcx, body, template)?;
    let capacity = estimated_capacity(&pieces);
    let mut counts = Vec::new();
    for (index, argument) in arguments.iter().enumerate() {
        let (block, constructor, ..) = assigning_call(tcx, body, argument.place()?)?;
        if tcx.item_name(constructor).as_str() == "from_usize" {
            counts.push((index, block));
        }
    }
    let steps = pieces.into_iter().map(step).collect::<Option<Vec<_>>>()?;
    Some(FormatCall {
        capacity,
        counts,
        steps: steps.into_iter().flatten().collect(),
    })
}
// Replaces the calls of `Argument::from_usize` in the blocks of `counts` with that of the
// runtime, which returns the `u16`, and gives the local that holds it for each index.
fn convert_counts<'tcx>(
    new: &mut BodyBuilder<'tcx>,
    counts: &[(usize, BasicBlock)],
) -> std::collections::HashMap<usize, Place<'tcx>> {
    let convert = |&(index, block): &(usize, BasicBlock)| {
        let count = new.local(new.tcx.types.u16);
        let span = new.source_info.span;
        let callee = runtime_item(new.tcx, &["format", "count"]).unwrap();
        let TerminatorKind::Call {
            func, destination, ..
        } = &mut new.blocks[block.as_usize()].terminator_mut().kind
        else {
            unreachable!()
        };
        *func = Operand::function_handle(new.tcx, callee, [], span);
        *destination = count;
        (index, count)
    };
    counts.iter().map(convert).collect()
}
// Copies the reference of each argument where `Argument` captured it, which may be
// before its local's scope ends.
fn capture_arguments<'tcx>(
    new: &mut BodyBuilder<'tcx>,
    body: &Body<'tcx>,
    steps: &[FormatStep<'tcx>],
) -> Vec<Option<Place<'tcx>>> {
    let capture = |step: &FormatStep<'tcx>| {
        let (block, t) = match *step {
            FormatStep::Argument { block, t, .. } | FormatStep::Read { block, t } => (block, t),
            FormatStep::Text(_) => return None,
        };
        let TerminatorKind::Call { args, .. } = &body.basic_blocks[block].terminator().kind else {
            unreachable!()
        };
        let value = new.local(Ty::new_imm_ref(new.tcx, new.tcx.lifetimes.re_erased, t));
        let source = Rvalue::Use(Operand::Copy(args[0].node.place().unwrap()));
        let assign = StatementKind::Assign(Box::new((value, source)));
        new.blocks[block.as_usize()]
            .statements
            .push(rustc_middle::mir::Statement::new(new.source_info, assign));
        Some(value)
    };
    steps.iter().map(capture).collect()
}
// Reads the scalar or `&str` of type `t` behind the reference in `value`, which checks it.
fn read_argument<'tcx>(new: &mut BodyBuilder<'tcx>, t: Ty<'tcx>, value: Place<'tcx>) {
    let (mut t, mut value) = (t, value);
    while !t.is_str() {
        let pointee = Operand::Copy(new.tcx.mk_place_deref(value));
        value = new.assign(t, Rvalue::Use(pointee));
        let &ty::Ref(_, inner, _) = t.kind() else {
            return;
        };
        t = inner;
    }
}
// The references that `capture_arguments` made for the steps, and the result of
// `convert_counts`.
struct Captured<'tcx> {
    values: Vec<Option<Place<'tcx>>>,
    counts: std::collections::HashMap<usize, Place<'tcx>>,
}
// Calls that write the `steps` to `out`, an `Output` of the runtime of type `output`. An
// impl that the runtime does not replace assigns `result`, and the rest is skipped if that is an `Err`.
fn write_steps<'tcx>(
    new: &mut BodyBuilder<'tcx>,
    steps: &[FormatStep<'tcx>],
    captured: &Captured<'tcx>,
    output: Ty<'tcx>,
    out: Place<'tcx>,
    result: Option<Place<'tcx>>,
) {
    let tcx = new.tcx;
    let mut checks = Vec::new();
    let unset = BasicBlock::from_usize(0);
    let item = |path: &[&str]| runtime_item(tcx, &[&["format"], path].concat()).unwrap();
    for (step, value) in steps.iter().zip(&captured.values) {
        let unit = new.local(tcx.types.unit);
        let out = new.borrow(output, Mutability::Mut, out);
        match step {
            &FormatStep::Read { t, .. } => read_argument(new, t, value.unwrap()),
            FormatStep::Text(text) => {
                let u8s = Ty::new_slice(tcx, tcx.types.u8);
                let slice = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, u8s);
                let text = text_constant(tcx, text, u8s, new.source_info.span);
                let text = new.assign(slice, Rvalue::Use(text));
                let write = item(&["Output", "write"]);
                new.call(write, [output.into()], vec![out, text], unit);
            }
            &FormatStep::Argument {
                t,
                format,
                style,
                options,
                ..
            } => {
                let reference = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, t);
                let value = new.assign(reference, Rvalue::Use(Operand::Copy(value.unwrap())));
                let mut operands = vec![value, out];
                operands.extend(style.map(|style| new.constant(tcx.types.u8, style.into())));
                operands.push(new.constant(tcx.types.u32, options.flags.into()));
                for count in [options.width, options.precision] {
                    let count = match count {
                        Count::Constant(count) => new.constant(tcx.types.u16, count.into()),
                        Count::Argument(index) => {
                            let count = Operand::Copy(captured.counts[&index]);
                            new.assign(tcx.types.u16, Rvalue::Use(count))
                        }
                    };
                    operands.push(count);
                }
                if style.is_some() {
                    let append = item(&["Append", "append"]);
                    new.call(append, [t.into(), output.into()], operands, unit);
                } else {
                    let result = result.unwrap();
                    new.call(item(&[format]), [t.into(), output.into()], operands, result);
                    let discriminant = Rvalue::Discriminant(result);
                    let discriminant = new.assign(tcx.types.isize, discriminant);
                    checks.push(new.blocks.len());
                    new.terminate(TerminatorKind::SwitchInt {
                        discr: Operand::Move(discriminant),
                        targets: SwitchTargets::static_if(0, unset, unset),
                    });
                }
            }
        }
    }
    // Jump to the block that follows the steps.
    let end = BasicBlock::from_usize(new.blocks.len());
    for check in checks {
        let next = BasicBlock::from_usize(check + 1);
        if let TerminatorKind::SwitchInt { targets, .. } =
            &mut new.blocks[check].terminator_mut().kind
        {
            *targets = SwitchTargets::static_if(0, next, end);
        }
    }
}
// Replaces each `alloc::fmt::format(arguments)` whose arguments the runtime
// formats with
//     let mut size = size(estimated_capacity, literal_length);
//     size.write(b"text"); // or argument.append(&mut size, ..);
//     let mut text = text(size);
//     text.write(b"text"); // or argument.append(&mut text, ..);
//     string(text)
// and each `write_fmt(string, arguments)` of a `String` with the calls that write to
// `string.vec`, then `Ok(())`: a `String` never fails to grow. That of a `Formatter`
// writes to it. Any other impl is called only once, as it may have
// effects, so a `format!` with one is
//     let mut bytes = Vec::with_capacity(estimated_capacity);
//     let mut result = Ok(());
//     bytes.write(b"text"); // or result = display(argument, &mut bytes, ..);
//     finish(bytes, result)
// The output of `std::io::_print` and `_eprint` is not modelled: they are a `format!` whose
// `String` is dropped, without the arguments that have no other effect.
fn expand_format<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    for id in body.basic_blocks.indices() {
        let terminator = body.basic_blocks[id].terminator();
        let source_info = terminator.source_info;
        let TerminatorKind::Call {
            func,
            args,
            destination,
            target: Some(target),
            ..
        } = &terminator.kind
        else {
            continue;
        };
        let (destination, target) = (*destination, *target);
        let &ty::FnDef(callee, _) = func.ty(&body.local_decls, tcx).kind() else {
            continue;
        };
        let path = tcx.def_path_str(callee);
        let printed =
            !callee.is_local() && matches!(path.as_str(), "std::io::_print" | "std::io::_eprint");
        let (written, arguments) = match (path.as_str(), &args[..]) {
            ("std::fmt::format", [arguments]) => (None, arguments),
            (_, [arguments]) if printed => (None, arguments),
            (
                "std::fmt::Write::write_fmt" | "std::fmt::Formatter::<'a>::write_fmt",
                [out, arguments],
            ) if let ty::Ref(_, owner, _) = *out.node.ty(&body.local_decls, tcx).kind()
                && (is_string(tcx, owner) || is_formatter(tcx, owner)) =>
            {
                (Some(&out.node), arguments)
            }
            _ => continue,
        };
        let Some(call) = format_call(tcx, body, &arguments.node, printed) else {
            continue;
        };
        let (capacity, steps) = (call.capacity, call.steps);
        let mut new = BodyBuilder::extend(tcx, body, callee, id);
        let captured = Captured {
            values: capture_arguments(&mut new, body, &steps),
            counts: convert_counts(&mut new, &call.counts),
        };
        let item = |name| runtime_item(tcx, &["format", name]).unwrap();
        let calls_impl =
            |step: &FormatStep| matches!(step, FormatStep::Argument { style: None, .. });
        let calls_format = |step: &FormatStep| matches!(step, FormatStep::Argument { .. });
        let ok = |new: &mut BodyBuilder<'tcx>, result: Place<'tcx>| {
            let unit = Operand::Constant(Box::new(ConstOperand {
                span: source_info.span,
                user_ty: None,
                const_: Const::zero_sized(tcx.types.unit),
            }));
            let t = new.locals[result.local.as_usize()];
            let value = new.aggregate(t, "Ok", &[("0", unit)]);
            new.assign_to(result, value);
        };
        if let Some(out) = written {
            let reference = out.ty(&body.local_decls, tcx);
            let owner = reference.peel_refs();
            let out = new.assign(reference, Rvalue::Use(out.clone()));
            let (bytes, vec) = if is_formatter(tcx, owner) {
                (tcx.mk_place_deref(out), modelled(tcx, owner))
            } else {
                let (projection, vec) = field_named(tcx, owner, "vec");
                let string = tcx.mk_place_deref(out);
                (string.project_deeper(&[projection], tcx), vec)
            };
            let result = new.local(destination.ty(&body.local_decls, tcx).ty);
            ok(&mut new, result);
            write_steps(&mut new, &steps, &captured, vec, bytes, Some(result));
            new.assign_to(destination, Rvalue::Use(Operand::Move(result)));
        } else if printed && !steps.iter().any(calls_format) {
            for (step, value) in steps.iter().zip(captured.values) {
                if let (&FormatStep::Read { t, .. }, Some(value)) = (step, value) {
                    read_argument(&mut new, t, value);
                }
            }
        } else if printed || steps.iter().any(calls_impl) {
            let finish = item(if printed { "printed" } else { "finish" });
            let sig = tcx.fn_sig(finish).instantiate_identity();
            let sig = tcx.instantiate_bound_regions_with_erased(sig.skip_normalization());
            let [bytes, result] = [0, 1].map(|i| new.local(sig.inputs()[i]));
            let capacity = new.constant(tcx.types.usize, capacity as u128);
            let with_capacity = inherent_method(tcx, sig.inputs()[0], "with_capacity");
            new.call(with_capacity, [tcx.types.u8.into()], vec![capacity], bytes);
            ok(&mut new, result);
            let vec = sig.inputs()[0];
            write_steps(&mut new, &steps, &captured, vec, bytes, Some(result));
            new.call(finish, [], vec![bytes, result], destination);
        } else {
            let literal = steps.iter().map(|step| match step {
                FormatStep::Text(text) => text.len(),
                _ => 0,
            });
            let mut operands = [capacity, literal.sum()]
                .map(|n| new.constant(tcx.types.usize, n as u128))
                .to_vec();
            for constructor in ["size", "text"] {
                let constructor = item(constructor);
                let sig = tcx
                    .fn_sig(constructor)
                    .instantiate_identity()
                    .skip_normalization();
                let t = sig.output().skip_binder();
                let out = new.local(t);
                new.call(constructor, [], operands, out);
                write_steps(&mut new, &steps, &captured, t, out, None);
                operands = vec![out];
            }
            new.call(item("string"), [], operands, destination);
        }
        new.splice(body, target);
    }
}
// How often each local of a body is read, written or borrowed.
struct Uses(Vec<usize>);
impl<'tcx> rustc_middle::mir::visit::Visitor<'tcx> for Uses {
    fn visit_local(
        &mut self,
        local: rustc_middle::mir::Local,
        context: rustc_middle::mir::visit::PlaceContext,
        _: rustc_middle::mir::Location,
    ) {
        if context.is_use() {
            self.0[local.as_usize()] += 1;
        }
    }
}
fn count_uses(body: &Body<'_>) -> Uses {
    let mut uses = Uses(vec![0; body.local_decls.len()]);
    // The caller assigns the arguments.
    uses.0[1..=body.arg_count].fill(1);
    rustc_middle::mir::visit::Visitor::visit_body(&mut uses, body);
    uses
}
// The struct or enum whose inherent method `callee` is.
fn method_owner(tcx: TyCtxt<'_>, callee: DefId) -> Option<DefId> {
    let i = tcx.inherent_impl_of_assoc(callee)?;
    let owner = tcx.type_of(i).instantiate_identity().skip_normalization();
    Some(owner.ty_adt_def()?.did())
}
// The temporary in `op`, which is only assigned once and read here.
fn temporary<'tcx>(uses: &Uses, op: &Operand<'tcx>) -> Option<Place<'tcx>> {
    op.place()
        .filter(|p| p.projection.is_empty() && uses.0[p.local.as_usize()] == 2)
}
// The type `T` of the value behind the `&dyn Debug` in `op`, a temporary cast from `&T`.
fn debug_value<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    uses: &Uses,
    op: &Operand<'tcx>,
) -> Option<(Place<'tcx>, Ty<'tcx>)> {
    let place = temporary(uses, op)?;
    match assigned(body, place)? {
        Rvalue::Cast(
            CastKind::PointerCoercion(adjustment::PointerCoercion::Unsize, _),
            source,
            t,
        ) if debug_object(tcx, *t) => {
            let &ty::Ref(_, t, _) = source.ty(&body.local_decls, tcx).kind() else {
                return None;
            };
            (!t.is_trait()).then_some((place, t))
        }
        _ => None,
    }
}
// The operands of the array behind `op`, a `&[&dyn Debug]` that `derive(Debug)` makes,
// with the temporaries between them, the array last.
fn debug_array<'tcx>(
    body: &Body<'tcx>,
    uses: &Uses,
    op: &Operand<'tcx>,
) -> Option<(Vec<Place<'tcx>>, Vec<Operand<'tcx>>)> {
    let mut place = temporary(uses, op)?;
    let mut chain = vec![place];
    loop {
        let next = match assigned(body, place)? {
            Rvalue::Ref(_, _, q) if matches!(q.projection[..], [] | [ProjectionElem::Deref]) => {
                Operand::Copy(q.local.into())
            }
            Rvalue::Cast(
                CastKind::PointerCoercion(adjustment::PointerCoercion::Unsize, _),
                next,
                _,
            ) => next.clone(),
            Rvalue::Aggregate(_, values) => return Some((chain, values.iter().cloned().collect())),
            _ => return None,
        };
        place = temporary(uses, &next)?;
        chain.push(place);
    }
}
// Makes each of `values`, temporaries of type `&dyn Debug`, a reference to its type.
fn undo_debug_casts<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &mut Body<'tcx>,
    values: &[(Place<'tcx>, Ty<'tcx>)],
) {
    for &(place, t) in values {
        body.local_decls[place.local].ty = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, t);
    }
    let blocks = body.basic_blocks_mut().iter_mut();
    for s in blocks.flat_map(|bb| &mut bb.statements) {
        if let StatementKind::Assign(pair) = &mut s.kind {
            if let (true, Rvalue::Cast(_, source, _)) =
                (values.iter().any(|value| value.0 == pair.0), &pair.1)
            {
                pair.1 = Rvalue::Use(source.clone());
            }
        }
    }
}
// Replaces the array at the end of `chain` (see `debug_array`) with a local for each of its
// `values`, and removes the references to it.
fn split_debug_array<'tcx>(
    new: &mut BodyBuilder<'tcx>,
    chain: &[Place<'tcx>],
    values: &mut [(Place<'tcx>, Ty<'tcx>)],
) {
    let Some(array) = chain.last() else {
        return;
    };
    let mut copies = Vec::new();
    for (place, _) in values {
        let element = Rvalue::Use(Operand::Move(*place));
        *place = new.local(new.locals[place.local.as_usize()]);
        copies.push(StatementKind::Assign(Box::new((*place, element))));
    }
    for block in &mut new.blocks {
        let assigns = |s: &rustc_middle::mir::Statement<'tcx>, places: &[Place<'tcx>]| matches!(&s.kind, StatementKind::Assign(pair) if places.contains(&pair.0));
        if let Some(at) = block
            .statements
            .iter()
            .position(|s| assigns(s, std::slice::from_ref(array)))
        {
            let source_info = block.statements[at].source_info;
            let copies = copies
                .drain(..)
                .map(|kind| rustc_middle::mir::Statement::new(source_info, kind));
            block.statements.splice(at..at, copies);
        }
        block.statements.retain(|s| !assigns(s, chain));
    }
}
// Replaces the calls of core's `Formatter` and builder methods that take fields as `&dyn
// Debug` with calls of the generic `field`, `entry`, `key` or `value` of the builders of the
// runtime, for the type behind them if it is known or else `dyn Debug`. A derived impl makes
//     debug_struct_field2_finish(f, "S", "x", &self.x, "y", &self.y)
// which becomes
//     let mut builder = debug_struct(f, "S");
//     builder.field("x", &self.x);
//     builder.field("y", &self.y);
//     builder.finish()
// or, with more than 5 fields, passes arrays of the names and values.
fn expand_debug<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    let mut uses = None;
    for id in body.basic_blocks.indices() {
        let TerminatorKind::Call {
            func,
            args,
            destination,
            target: Some(target),
            ..
        } = &body.basic_blocks[id].terminator().kind
        else {
            continue;
        };
        let (destination, target) = (*destination, *target);
        let &ty::FnDef(callee, _) = func.ty(&body.local_decls, tcx).kind() else {
            continue;
        };
        let owner = method_owner(tcx, callee).filter(|&owner| is_format_type(tcx, owner));
        let Some(owner) = owner else {
            continue;
        };
        let args: Vec<_> = args.iter().map(|a| a.node.clone()).collect();
        // The builder, and where the operands for the fields start.
        let name = tcx.item_name(callee);
        let (builder_type, first) = match name.as_str() {
            "field" | "entry" | "key" | "value" => (tcx.item_name(owner).to_string(), 1),
            name if name.starts_with("debug_struct_field") => ("DebugStruct".into(), 2),
            name if name.starts_with("debug_tuple_field") => ("DebugTuple".into(), 2),
            _ => continue,
        };
        let named = builder_type == "DebugStruct";
        let uses = &*uses.get_or_insert_with(|| count_uses(body));
        let in_array = name.as_str().ends_with("_fields_finish");
        let found = if in_array {
            debug_array(body, uses, &args[args.len() - 1])
        } else {
            let step = 1 + usize::from(named);
            let values = args[first..].iter().skip(step - 1).step_by(step);
            Some((vec![], values.cloned().collect()))
        };
        let found = found.and_then(|(chain, values)| {
            let casts = values.iter().map(|op| debug_value(tcx, body, uses, op));
            let casts: Vec<_> = casts.collect();
            let objects = values.iter().map(|op| {
                let place = op.place().filter(|p| p.projection.is_empty())?;
                Some((place, op.ty(&body.local_decls, tcx).peel_refs()))
            });
            let values = casts.iter().zip(objects).map(|(cast, o)| cast.or(o));
            let values = values.collect::<Option<Vec<_>>>()?;
            Some((chain, casts, values))
        });
        let Some((chain, casts, mut values)) = found else {
            continue;
        };
        let casts: Vec<_> = casts.into_iter().flatten().collect();
        undo_debug_casts(tcx, body, &casts);
        let method = |owner: &str, name: &str, fields: &[Ty<'tcx>]| {
            let mut fields = fields.iter();
            let owner = runtime_item(tcx, &["format", owner]).unwrap();
            let method = named_method(tcx, owner, name).unwrap();
            let generics = ty::GenericArgs::for_item(tcx, method, |param, _| match param.kind {
                ty::GenericParamDefKind::Lifetime => tcx.lifetimes.re_erased.into(),
                _ => (*fields.next().unwrap()).into(),
            });
            (method, generics)
        };
        if first == 1 {
            let fields: Vec<_> = values.iter().map(|value| value.1).collect();
            let (field, generics) = method(&builder_type, name.as_str(), &fields);
            let terminator = body.basic_blocks_mut()[id].terminator_mut();
            let span = terminator.source_info.span;
            if let TerminatorKind::Call { func, .. } = &mut terminator.kind {
                *func = Operand::function_handle(tcx, field, generics, span);
            }
            continue;
        }
        let mut new = BodyBuilder::extend(tcx, body, callee, id);
        split_debug_array(&mut new, &chain, &mut values);
        for place in chain {
            body.local_decls[place.local].ty = tcx.types.unit;
        }
        let copy = |new: &mut BodyBuilder<'tcx>, op: &Operand<'tcx>| {
            new.assign(op.ty(&body.local_decls, tcx), Rvalue::Use(op.clone()))
        };
        let constructor = if named { "debug_struct" } else { "debug_tuple" };
        let (constructor, generics) = method("Formatter", constructor, &[]);
        let sig = tcx.fn_sig(constructor).instantiate_identity();
        let sig = tcx.instantiate_bound_regions_with_erased(sig.skip_normalization());
        let t = tcx.erase_and_anonymize_regions(sig.output());
        let builder = new.local(t);
        let inputs = args[..first].iter().map(|op| copy(&mut new, op)).collect();
        new.call(constructor, generics, inputs, builder);
        let names = (in_array && named).then(|| {
            let names = copy(&mut new, &args[first]);
            (new.locals[names.local.as_usize()], names)
        });
        for (i, &(value, field)) in values.iter().enumerate() {
            let mut inputs = vec![new.borrow(t, Mutability::Mut, builder)];
            let mut name = "field";
            if let Some((t, names)) = names {
                name = "nth_field";
                inputs.push(new.assign(t, Rvalue::Use(Operand::Copy(names))));
                inputs.push(new.constant(tcx.types.usize, i as u128));
            } else if named {
                inputs.push(copy(&mut new, &args[first + 2 * i]));
            }
            inputs.push(value);
            let result = new.local(Ty::new_mut_ref(tcx, tcx.lifetimes.re_erased, t));
            let (field, generics) = method(&builder_type, name, &[field]);
            new.call(field, generics, inputs, result);
        }
        let this = new.borrow(t, Mutability::Mut, builder);
        let (finish, generics) = method(&builder_type, "finish", &[]);
        new.call(finish, generics, vec![this], destination);
        new.splice(body, target);
    }
}
// The text of the `fmt::Arguments` in `place` if it is `format_args!` of a literal, with the
// block whose call of `Arguments::from_str` makes it unless that was inlined.
fn literal_arguments<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    place: Place<'tcx>,
) -> Option<(String, Option<BasicBlock>)> {
    if let Some(Rvalue::Aggregate(_, fields)) = assigned(body, place) {
        return Some((traced_str(tcx, body, fields.iter().next()?)?, None));
    }
    let (block, constructor, _, operands) = arguments_call(tcx, body, place)?;
    match (tcx.item_name(constructor).as_str(), &operands[..]) {
        ("from_str" | "from_str_nonconst", [text]) => Some((constant_str(tcx, text)?, Some(block))),
        _ => None,
    }
}
// Makes each `format_args!` of a literal that is cast to `&dyn Debug` a `Literal` of the
// runtime, whose impl writes the same text. core passes one to a builder for a borrowed
// `RefCell` or an empty `OnceCell`. Any other `fmt::Arguments` is left, and rejected later.
fn expand_literals<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    let is_arguments = |t: Ty<'tcx>| {
        t.ty_adt_def()
            .is_some_and(|def| tcx.is_lang_item(def.did(), LangItem::FormatArguments))
    };
    if !body.local_decls.iter().any(|local| is_arguments(local.ty)) {
        return;
    }
    let uses = count_uses(body);
    let erased = tcx.lifetimes.re_erased;
    for local in body.local_decls.indices() {
        if !debug_object(tcx, body.local_decls[local].ty) {
            continue;
        }
        let Some((cast, t)) = debug_value(tcx, body, &uses, &Operand::Copy(local.into())) else {
            continue;
        };
        if !is_arguments(t) {
            continue;
        }
        let Some(Rvalue::Cast(_, source, _)) = assigned(body, cast) else {
            unreachable!()
        };
        let Some((references, arguments)) = borrowed_temporary(body, &uses, source) else {
            continue;
        };
        let Some((text, call)) = literal_arguments(tcx, body, arguments) else {
            continue;
        };
        let model = runtime_item(tcx, &["format", "Literal"]).unwrap();
        let literal = Ty::new_adt(tcx, tcx.adt_def(model), tcx.mk_args(&[erased.into()]));
        for place in references {
            body.local_decls[place.local].ty = Ty::new_imm_ref(tcx, erased, literal);
        }
        body.local_decls[arguments.local].ty = literal;
        let source_info = body.local_decls[arguments.local].source_info;
        let text = text_constant(tcx, &text, tcx.types.str_, source_info.span);
        let value = Rvalue::Aggregate(
            Box::new(AggregateKind::Adt(
                model,
                rustc_abi::FIRST_VARIANT,
                tcx.mk_args(&[erased.into()]),
                None,
                None,
            )),
            std::iter::once(text).collect(),
        );
        let assign = StatementKind::Assign(Box::new((arguments, value)));
        let blocks = body.basic_blocks_mut();
        if let Some(block) = call {
            let terminator = blocks[block].terminator_mut();
            let TerminatorKind::Call {
                target: Some(target),
                ..
            } = terminator.kind
            else {
                unreachable!()
            };
            terminator.kind = TerminatorKind::Goto { target };
            blocks[block]
                .statements
                .push(rustc_middle::mir::Statement::new(source_info, assign));
            continue;
        }
        let mut statements = blocks.iter_mut().flat_map(|bb| &mut bb.statements);
        let old = statements
            .find(|s| matches!(&s.kind, StatementKind::Assign(pair) if pair.0 == arguments));
        old.unwrap().kind = assign;
    }
}
// Follows the reference in `op` through its reborrows to the temporary it borrows. None if
// anything else uses one of them.
fn borrowed_temporary<'tcx>(
    body: &Body<'tcx>,
    uses: &Uses,
    op: &Operand<'tcx>,
) -> Option<(Vec<Place<'tcx>>, Place<'tcx>)> {
    let mut references = vec![];
    let mut place = temporary(uses, op)?;
    loop {
        references.push(place);
        let Rvalue::Ref(_, _, q) = assigned(body, place)? else {
            return None;
        };
        let next = temporary(uses, &Operand::Copy(q.local.into()))?;
        match q.projection[..] {
            [] => return Some((references, next)),
            [ProjectionElem::Deref] => place = next,
            _ => return None,
        }
    }
}
// How `format_args!` passes a `&dyn Debug` to `Argument::new_debug`.
struct DebugArgument<'tcx> {
    // The `&dyn Debug`, and the type behind it.
    value: (Place<'tcx>, Ty<'tcx>),
    // The temporaries that refer to it.
    references: Vec<Place<'tcx>>,
    // The tuple of the arguments, which holds one of them, with its field and the temporary
    // that reads it.
    element: Option<(Place<'tcx>, usize, Place<'tcx>)>,
}
// Follows `op`, a `&&dyn Debug`, back to the cast. None if anything else uses a temporary.
fn debug_argument<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    uses: &Uses,
    op: &Operand<'tcx>,
) -> Option<DebugArgument<'tcx>> {
    let mut references = vec![];
    let mut element = None;
    let mut op = op.clone();
    loop {
        let place = temporary(uses, &op)?;
        references.push(place);
        op = match assigned(body, place)? {
            Rvalue::Ref(_, _, q) if q.projection.is_empty() => {
                let value = debug_value(tcx, body, uses, &Operand::Copy(*q))?;
                return Some(DebugArgument {
                    value,
                    references,
                    element,
                });
            }
            Rvalue::Ref(_, _, q) if matches!(q.projection[..], [ProjectionElem::Deref]) => {
                Operand::Copy(q.local.into())
            }
            Rvalue::Use(Operand::Copy(p) | Operand::Move(p)) if element.is_none() => {
                let [ProjectionElem::Field(field, _)] = p.projection[..] else {
                    return None;
                };
                let tuple = Place::from(p.local);
                let Rvalue::Aggregate(kind, values) = assigned(body, tuple)? else {
                    return None;
                };
                // It is assigned, and each argument is read. One formatted with several traits
                // is read more often.
                let read_once = uses.0[p.local.as_usize()] == 1 + values.len();
                if !matches!(**kind, AggregateKind::Tuple) || !read_once {
                    return None;
                }
                element = Some((tuple, field.as_usize(), place));
                values[field].clone()
            }
            _ => return None,
        };
    }
}
// Undoes the casts to `&dyn Debug` of the arguments of `format_args!`, which `dbg!` makes:
// `Argument::new_debug::<&dyn Debug>` of a cast `&T` becomes `new_debug::<&T>`. The impl for
// `dyn Debug` only calls that of `T`. Any other `&dyn Debug` is left, and calls it by its tag.
fn expand_debug_arguments<'tcx>(tcx: TyCtxt<'tcx>, body: &mut Body<'tcx>) {
    let mut uses = None;
    for id in body.basic_blocks.indices() {
        let TerminatorKind::Call { func, args, .. } = &body.basic_blocks[id].terminator().kind
        else {
            continue;
        };
        let &ty::FnDef(callee, generics) = func.ty(&body.local_decls, tcx).kind() else {
            continue;
        };
        let formats_object = tcx.item_name(callee).as_str() == "new_debug"
            && method_owner(tcx, callee)
                .is_some_and(|owner| tcx.is_lang_item(owner, LangItem::FormatArgument))
            && debug_object(tcx, generics.type_at(generics.len() - 1));
        if !formats_object {
            continue;
        }
        let uses = &*uses.get_or_insert_with(|| count_uses(body));
        let Some(argument) = debug_argument(tcx, body, uses, &args[0].node) else {
            continue;
        };
        let DebugArgument {
            value,
            references,
            element,
        } = argument;
        undo_debug_casts(tcx, body, &[value]);
        let t = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, value.1);
        let reference = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, t);
        for place in references {
            body.local_decls[place.local].ty = reference;
        }
        if let Some((tuple, field, reader)) = element {
            let old = body.local_decls[tuple.local].ty.tuple_fields().iter();
            let fields = old.enumerate();
            let fields = fields.map(|(i, t)| if i == field { reference } else { t });
            body.local_decls[tuple.local].ty = Ty::new_tup_from_iter(tcx, fields);
            let projection =
                ProjectionElem::Field(rustc_abi::FieldIdx::from_usize(field), reference);
            let read = tuple.project_deeper(&[projection], tcx);
            let blocks = body.basic_blocks_mut().iter_mut();
            for s in blocks.flat_map(|bb| &mut bb.statements) {
                if let StatementKind::Assign(pair) = &mut s.kind {
                    if pair.0 == reader {
                        pair.1 = Rvalue::Use(Operand::Copy(read));
                    }
                }
            }
        }
        let generics = generics.iter().map(|arg| match arg.as_type() {
            Some(_) => t.into(),
            None => arg,
        });
        let generics = tcx.mk_args_from_iter(generics);
        let terminator = body.basic_blocks_mut()[id].terminator_mut();
        let span = terminator.source_info.span;
        if let TerminatorKind::Call { func, .. } = &mut terminator.kind {
            *func = Operand::function_handle(tcx, callee, generics, span);
        }
    }
}
impl<'a, 'tcx> Lower<'a, 'tcx> {
    fn line(&self, span: rustc_span::Span) -> usize {
        let span = self.entry.unwrap_or(span);
        self.tcx
            .sess
            .source_map()
            .lookup_char_pos(span.source_callsite().lo())
            .line
    }
    fn fail<T>(&self, span: rustc_span::Span, what: &str) -> Result<T, String> {
        Err(format!(
            "unsupported Rust {} at {}",
            what,
            self.tcx.sess.source_map().span_to_diagnostic_string(span)
        ))
    }
    // Rejects a cast in the crate from the raw pointer type `from` to `to`
    // through which memory would be read in another layout than Rust's, or an
    // address of a function without the checks of its casts.
    fn check_retyping(
        &self,
        from: Ty<'tcx>,
        to: Ty<'tcx>,
        span: rustc_span::Span,
    ) -> Result<(), String> {
        let pointees = retyped(self.tcx, from, to);
        let holds = |wanted: fn(Ty<'tcx>) -> bool| {
            pointees.is_some_and(|ts| {
                ts.into_iter()
                    .any(|t| wanted(t) || reaches(self.tcx, t, wanted) != Some(false))
            })
        };
        if foreign_layout_cast(self.tcx, from, to) {
            return self.fail(
                span,
                "raw pointer cast of a type whose layout differs from Rust's",
            );
        }
        if holds(|t| t.is_fn_ptr()) {
            return self.fail(span, "raw pointer cast of a type that holds a fn pointer");
        }
        let concrete = matches!(from.kind(), ty::RawPtr(t, _) if t.is_trait())
            && matches!(to.kind(), ty::RawPtr(t, _) if thin_pointer(self.tcx, to) && !t.is_unit());
        if concrete || holds(|t| t.is_raw_ptr()) {
            self.fn_address_read(span);
        }
        if let (ty::RawPtr(from, _), ty::RawPtr(to, _)) = (from.kind(), to.kind()) {
            if from != to && !to.is_unit() && !to.is_trait() {
                self.types.borrow_mut().pointers_change = true;
                self.vtable_cast((!from.is_unit()).then_some(*from), *to, span);
            }
        }
        Ok(())
    }
    // Likewise for the `cast` methods of raw pointers and `NonNull` that the crate calls
    // or passes on as a function: those named in `t`. Any other library function that
    // takes a raw pointer may move it, but for those listed.
    fn check_pointer_methods(&self, t: Ty<'tcx>, span: rustc_span::Span) -> Result<(), String> {
        if !self.body.source.def_id().is_local() {
            return Ok(());
        }
        for t in t.walk().filter_map(|arg| arg.as_type()) {
            let ty::FnDef(id, args) = *t.kind() else {
                continue;
            };
            let name = self.tcx.item_name(id);
            let inputs = self.tcx.fn_sig(id).skip_binder().inputs().skip_binder();
            let kept = matches!(
                name.as_str(),
                "read" | "write" | "is_null" | "as_ref" | "as_mut" | "cast_mut" | "cast_const"
            );
            let raw = inputs.iter().any(|&t| holds_raw_pointer(self.tcx, t));
            if raw && !kept && !id.is_local() {
                self.types.borrow_mut().pointers_change = true;
            }
            if self.tcx.crate_name(id.krate).as_str() == "core" && name.as_str() == "cast" {
                if let [from, to] = args.types().collect::<Vec<_>>()[..] {
                    let pointer = |t| Ty::new_ptr(self.tcx, t, ty::Mutability::Not);
                    self.check_retyping(pointer(from), pointer(to), span)?;
                }
            }
        }
        Ok(())
    }
    // A raw pointer to a field may be moved to the other fields without a cast.
    fn check_field_pointer(&self, place: Place<'tcx>, span: rustc_span::Span) {
        if !self.body.source.def_id().is_local() {
            return;
        }
        let deref = place
            .projection
            .iter()
            .rposition(|p| p == ProjectionElem::Deref);
        let object = &place.projection[..deref.map_or(0, |i| i + 1)];
        let decls = &self.body.local_decls;
        let from = Place::ty_from(place.local, object, decls, self.tcx).ty;
        let to = place.ty(decls, self.tcx).ty;
        if from != to {
            let cast = self.vtable_access(Some(from), to, span);
            self.types.borrow_mut().field_pointers.push(cast);
        }
    }
    // Records a cast of a raw pointer that is rejected if a vtable's address could be
    // accessed through it. `from` is None if its pointee is not known.
    fn vtable_cast(&self, from: Option<Ty<'tcx>>, to: Ty<'tcx>, span: rustc_span::Span) {
        let cast = self.vtable_access(from, to, span);
        self.types.borrow_mut().vtable_casts.push(cast);
    }
    fn vtable_access(
        &self,
        from: Option<Ty<'tcx>>,
        to: Ty<'tcx>,
        span: rustc_span::Span,
    ) -> (Option<Ty<'tcx>>, Ty<'tcx>, String) {
        let rejection = self.fail::<()>(
            self.entry.unwrap_or(span),
            "raw pointer that could access the address of a vtable",
        );
        let erase = |t| self.tcx.erase_and_anonymize_regions(t);
        (from.map(erase), erase(to), rejection.unwrap_err())
    }
    // Records a statement that is rejected if the crate takes the address of a
    // function anywhere.
    fn fn_address_read(&self, span: rustc_span::Span) {
        let rejection = self.fail::<()>(
            self.entry.unwrap_or(span),
            "read of memory that may hold the address of a function",
        );
        self.types
            .borrow_mut()
            .fn_address_read
            .get_or_insert(rejection.unwrap_err());
    }
    // Records a cast that is rejected if the crate calls an `extern` function.
    fn expose(&self, span: rustc_span::Span) {
        let rejection = self.fail::<()>(
            self.entry.unwrap_or(span),
            "address exposed in a crate that calls an extern function",
        );
        self.types
            .borrow_mut()
            .exposed
            .get_or_insert(rejection.unwrap_err());
    }
    // Records a `get_mut_unchecked` of a `t`.
    fn share_write(&self, t: Ty<'tcx>, span: rustc_span::Span) {
        let rejection = self.fail::<()>(
            span,
            "get_mut_unchecked in a program with an Rc or Arc of a str or CStr",
        );
        self.types
            .borrow_mut()
            .shared_writes
            .push((t, rejection.unwrap_err()));
    }
    // The operator of an `AssertKind` constant.
    fn assert_kind(&self, c: &ConstOperand<'tcx>) -> Option<&'static str> {
        let env = ty::TypingEnv::fully_monomorphized();
        let bits = c
            .const_
            .eval(self.tcx, env, c.span)
            .ok()?
            .try_to_scalar_int()?;
        let ty::Adt(def, _) = c.const_.ty().kind() else {
            return None;
        };
        let (index, _) = def
            .discriminants(self.tcx)
            .find(|(_, d)| d.val == bits.to_bits(bits.size()))?;
        match def.variant(index).name.as_str() {
            "Eq" => Some("=="),
            "Ne" => Some("!="),
            _ => None,
        }
    }
    // Whether a constant is `Option::None`.
    fn none_constant(&self, c: &ConstOperand<'tcx>) -> bool {
        let env = ty::TypingEnv::fully_monomorphized();
        let ty::Adt(def, _) = c.const_.ty().kind() else {
            return false;
        };
        c.const_
            .eval(self.tcx, env, c.span)
            .ok()
            .is_some_and(|value| {
                self.tcx
                    .try_destructure_mir_constant_for_user_output(value, c.const_.ty())
                    .and_then(|parts| parts.variant)
                    .is_some_and(|v| {
                        self.tcx.is_lang_item(def.did(), LangItem::Option)
                            && def.variant(v).name.as_str() == "None"
                    })
            })
    }
    // A `()` field of a union has no bytes, so reading it gives `()`, writing it
    // does nothing, and nothing else may name it.
    fn unit_union_field(&self, p: Place<'tcx>) -> bool {
        p.iter_projections().last().is_some_and(|(base, e)| {
            matches!(e, ProjectionElem::Field(_, ty) if ty.is_unit())
                && base.ty(self.body, self.tcx).ty.is_union()
        })
    }
    // Whether `p` is in a field of a union that the crate can write as another.
    fn in_union(&self, p: Place<'tcx>) -> bool {
        p.iter_projections().any(|(base, _)| {
            let t = base.ty(self.body, self.tcx).ty;
            t.is_union() && !maybe_uninit(self.tcx, t) && !lazy_data(self.tcx, t)
        })
    }
    // Reading a value that is invalid for its type is undefined behaviour, and
    // `unsafe` code can write one through a pointer to the value or, whatever
    // the layout of the value's type, to a field of it. A write of another field
    // of a union, which is safe, can do so as well.
    fn check_validity(&self, p: Place<'tcx>, tag_only: bool) -> Result<(), String> {
        if p.is_indirect() || self.borrowed[p.local.as_usize()] || self.in_union(p) {
            let t = p.ty(self.body, self.tcx).ty;
            self.push_validity(self.local(p)?, t, tag_only)?;
        }
        Ok(())
    }
    fn push_validity(&self, lhs: FfiOperand, t: Ty<'tcx>, tag_only: bool) -> Result<(), String> {
        let env = ty::TypingEnv::fully_monomorphized();
        if self.crate_unsafe
            && restricted(self.tcx, t, 0)
            && t.is_sized(self.tcx, env)
            && (no_value(self.tcx, t).is_some() || !byteless(self.tcx, t))
        {
            let index = self
                .temp(self.tcx.types.usize, 0)
                .map_or_else(|| self.fail(self.body.span, "read"), Ok)?;
            self.pending.borrow_mut().push(Statement {
                op: Op::ValidValue,
                lhs,
                rhs: self.slot(index, vec![]),
                variant: tag_only.into(),
                ..Default::default()
            });
        }
        Ok(())
    }
    // The type of `*p`, or of a field of it, when `*p` is zero-sized. An access
    // of size zero is valid at every aligned address (`core::ptr`, "Safety"),
    // null included, so it does not use the pointer.
    fn zero_sized_pointee(&self, p: Place<'tcx>) -> Option<Ty<'tcx>> {
        let env = ty::TypingEnv::fully_monomorphized();
        let (ProjectionElem::Deref, fields) = p.projection.split_first()? else {
            return None;
        };
        let pointer = self.body.local_decls[p.local].ty;
        let pointee = pointer.builtin_deref(true)?;
        let layout = self.tcx.layout_of(env.as_query_input(pointee)).ok()?;
        if !fields
            .iter()
            .all(|e| matches!(e, ProjectionElem::Field(..)))
            || !layout.is_zst()
            || layout.is_uninhabited()
        {
            return None;
        }
        // A reference or a box (whose pointer is transmuted from its `NonNull`)
        // is never null; a raw pointer may be for an access of size zero.
        let raw = pointer.is_raw_ptr();
        let nullable = raw
            && !matches!(assigned(self.body, p.local.into()),
                Some(Rvalue::Cast(CastKind::Transmute, from, _))
                    if !from.ty(&self.body.local_decls, self.tcx).is_raw_ptr());
        let lhs = self.local(p.local.into()).ok()?;
        let mut pending = self.pending.borrow_mut();
        if !nullable {
            pending.push(Statement {
                op: Op::NonNull,
                lhs,
                ..Default::default()
            });
        }
        if raw {
            pending.push(aligned(lhs, layout.align.abi));
        }
        Some(p.ty(self.body, self.tcx).ty)
    }
    // Where a write of a `t` through a pointer to `place` goes. A write of a
    // zero-sized value changes no byte, so it may target an immutable static:
    // `place` is only read, which checks the pointer.
    fn destination(&self, place: FfiOperand, t: Ty<'tcx>) -> Result<FfiOperand, String> {
        let env = ty::TypingEnv::fully_monomorphized();
        let layout = self.tcx.layout_of(env.as_query_input(t));
        if !layout.is_ok_and(|layout| layout.is_zst()) {
            return Ok(place);
        }
        self.build(t, 0, Op::Use, place)
            .map_or_else(|| self.fail(self.body.span, "zero-sized write"), Ok)
    }
    // The element count of a copy to, or fill of, the raw pointer (or
    // `NonNull`) `dst`. A zero-sized element has no bytes, and an access of
    // size zero is valid at every address (`core::ptr`, "Safety"), but symex
    // checks the pointer of each element copied: copy none. Alignment is
    // required even so; an element that needs more than a byte keeps its count,
    // and so its checks.
    fn copy_count(&self, dst: &Operand<'tcx>, count: &Operand<'tcx>) -> Result<FfiOperand, String> {
        let dst = dst.ty(&self.body.local_decls, self.tcx);
        if byteless_pointee(self.tcx, dst) {
            return Ok(FfiOperand {
                ty: Type::U64,
                ..Default::default()
            });
        }
        self.operand(count)
    }
    // The alignment of what the raw pointer (or `NonNull`) points to.
    fn pointee_align(&self, pointer: &Operand<'tcx>) -> Result<usize, String> {
        let env = ty::TypingEnv::fully_monomorphized();
        thin_pointee(self.tcx, pointer.ty(&self.body.local_decls, self.tcx))
            .and_then(|t| self.tcx.layout_of(env.as_query_input(t)).ok())
            .map(|layout| layout.align.abi.bytes() as usize)
            .map_or_else(|| self.fail(self.body.span, "layout"), Ok)
    }
    // The field of the entry of `base` that holds its field `field`: another one
    // only in a coroutine, whose variants are the states it is suspended in.
    fn coroutine_field(&self, base: PlaceTy<'tcx>, field: rustc_abi::FieldIdx) -> Option<u32> {
        let ty::Coroutine(def, args) = *base.ty.kind() else {
            return Some(field.as_u32());
        };
        let Some(variant) = base.variant_index else {
            return Some(1 + field.as_u32());
        };
        let layout = self.tcx.coroutine_layout(def, args).ok()?;
        let captures = args.as_coroutine().upvar_tys().len() as u32;
        Some(1 + captures + layout.variant_fields[variant][field].as_u32())
    }
    // The number of the state the coroutine at `p` is suspended in.
    fn coroutine_state(&self, p: Place<'tcx>) -> Result<FfiOperand, String> {
        let (id, mut projection) = self.place(p)?;
        projection.push(Projection::Field(0));
        Ok(self.slot(id, projection))
    }
    // Returns the local and its projection.
    fn place(&self, p: Place<'tcx>) -> Result<(usize, Vec<Projection>), String> {
        let (id, overflow) = self.locals[p.local.as_usize()];
        let span = self.body.local_decls[p.local].source_info.span;
        if self.unit_union_field(p) {
            return self.fail(span, "unit field of a union");
        }
        if id == METADATA {
            return self.fail(span, "use of panic metadata");
        }
        if let Some(overflow) = overflow {
            return match p.projection.as_slice() {
                [ProjectionElem::Field(field, _)] if field.as_usize() == 0 => Ok((id, vec![])),
                [ProjectionElem::Field(field, _)] if field.as_usize() == 1 => {
                    Ok((overflow, vec![]))
                }
                _ => self.fail(span, "place"),
            };
        }
        if p.iter_projections().any(|(base, e)| {
            matches!(e, ProjectionElem::Field(..))
                && is_type_id(self.tcx, base.ty(self.body, self.tcx).ty)
        }) {
            return self.fail(span, "access to the data of a TypeId");
        }
        // In a body of core: the model has other fields.
        if p.iter_projections().any(|(base, e)| {
            matches!(e, ProjectionElem::Field(..))
                && matches!(base.ty(self.body, self.tcx).ty.kind(),
                    ty::Adt(def, _) if is_format_type(self.tcx, def.did()))
        }) {
            return self.fail(span, "access to a field of a Formatter or its builders");
        }
        let projection = p
            .iter_projections()
            .filter(|(base, e)| {
                let t = base.ty(self.body, self.tcx).ty;
                !(matches!(e, ProjectionElem::Field(..)) && slice_newtype(self.tcx, t).is_some())
                    && !(matches!(e, ProjectionElem::Downcast(..)) && t.is_coroutine())
            })
            .map(|(base, e)| match e {
                ProjectionElem::Deref => Ok(Projection::Deref),
                // `MaybeUninit<T>` holds only its `value` member (field 1).
                ProjectionElem::Field(field, _)
                    if maybe_uninit(self.tcx, base.ty(self.body, self.tcx).ty) =>
                {
                    match field.as_u32() {
                        1 => Ok(Projection::Field(0)),
                        _ => self.fail(span, "place"),
                    }
                }
                ProjectionElem::Field(field, _) => {
                    let base = base.ty(self.body, self.tcx);
                    match self.coroutine_field(base, field) {
                        Some(field) => Ok(Projection::Field(field)),
                        None => self.fail(span, "place"),
                    }
                }
                ProjectionElem::Index(i) => match self.locals[i.as_usize()] {
                    (id, None) => Ok(Projection::Index(id as u32)),
                    _ => self.fail(span, "place"),
                },
                ProjectionElem::Downcast(_, variant) => Ok(Projection::Downcast(variant.as_u32())),
                // Array and slice patterns; the C++ side checks the offset
                // against an array's length.
                ProjectionElem::ConstantIndex {
                    offset, from_end, ..
                } => match (u32::try_from(offset), from_end) {
                    (Ok(offset), false) => Ok(Projection::ConstantIndex(offset)),
                    (Ok(offset), true) => Ok(Projection::ConstantIndexFromEnd(offset)),
                    _ => self.fail(span, "place"),
                },
                // An array's `to` is absolute, a slice's counts back from its
                // end; the C++ side tells them apart by the base type.
                ProjectionElem::Subslice { from, to, from_end } => {
                    let base = base.ty(self.body, self.tcx);
                    let t = base.projection_ty(self.tcx, e).ty;
                    match (
                        from_end == base.ty.is_slice(),
                        u32::try_from(from),
                        u32::try_from(to),
                        self.types
                            .borrow_mut()
                            .index(self.tcx, t)
                            .map(u32::try_from),
                    ) {
                        (true, Ok(from), Ok(to), Some(Ok(ty))) => {
                            Ok(Projection::Subslice(from, to, ty))
                        }
                        _ => self.fail(span, "place"),
                    }
                }
                _ => self.fail(span, "place"),
            })
            .collect::<Result<_, _>>()?;
        Ok((id, projection))
    }
    fn slot(&self, id: usize, projection: Vec<Projection>) -> FfiOperand {
        let projection: Box<[Projection]> = projection.into();
        let slice = Slice::from_slice(&projection);
        self.arena.borrow_mut().projections.push(projection);
        FfiOperand {
            is_local: 1,
            value: id as u64,
            projection: slice,
            ..Default::default()
        }
    }
    fn operand(&self, op: &Operand<'tcx>) -> Result<FfiOperand, String> {
        match op {
            Operand::Copy(p) | Operand::Move(p) if self.unit_union_field(*p) => Ok(FfiOperand {
                ty: Type::Unit,
                ..Default::default()
            }),
            Operand::Copy(p) | Operand::Move(p) => match self.zero_sized_pointee(*p) {
                Some(t) => self
                    .materialize(ConstValue::ZeroSized, t)
                    .map_or_else(|| self.fail(self.body.span, "zero-sized read"), Ok),
                None => {
                    self.check_validity(*p, false)?;
                    self.local(*p)
                }
            },
            // Named constants such as `i8::MIN` arrive unevaluated.
            Operand::Constant(c) => {
                let env = ty::TypingEnv::fully_monomorphized();
                c.const_
                    .eval(self.tcx, env, c.span)
                    .ok()
                    .and_then(|value| self.materialize(value, c.const_.ty()))
                    .map_or_else(|| self.fail(c.span, "constant"), Ok)
            }
            // `ub_checks()` and its kin read the session that lowers the
            // body: UB and overflow checks are on, contract checks off.
            Operand::RuntimeChecks(checks) => Ok(FfiOperand {
                ty: Type::Boolean,
                value: checks.value(self.tcx.sess).into(),
                ..Default::default()
            }),
        }
    }
    // A zero-sized closure value: one operand per upvar, each zero-sized too
    // (a closure or a fn item), or none when it captures nothing.
    fn closure_constant(&self, t: Ty<'tcx>) -> Option<FfiOperand> {
        let ty::Closure(_, args) = t.kind() else {
            return None;
        };
        let operands = args
            .as_closure()
            .upvar_tys()
            .iter()
            .map(|upvar| {
                let zero_sized = upvar.is_closure() || upvar.is_fn();
                zero_sized.then(|| self.materialize(ConstValue::ZeroSized, upvar))?
            })
            .collect::<Option<Vec<_>>>()?;
        self.build_aggregate(t, operands.into())
    }
    // A scalar constant is an operand; a tuple, struct, enum or array constant
    // is built field by field into a fresh local, and a reference constant
    // borrows a static copy of its pointee.
    fn materialize(&self, value: ConstValue, t: Ty<'tcx>) -> Option<FfiOperand> {
        if let Some(ty) = scalar(t) {
            let bits = match ty {
                Type::Unit => 0,
                _ => {
                    let v = match value {
                        // The pointee of a borrowed constant.
                        ConstValue::Indirect { alloc_id, offset } => {
                            let interpret::GlobalAlloc::Memory(memory) =
                                self.tcx.global_alloc(alloc_id)
                            else {
                                return None;
                            };
                            let env = ty::TypingEnv::fully_monomorphized();
                            let size = self.tcx.layout_of(env.as_query_input(t)).ok()?.size;
                            let range = interpret::alloc_range(offset, size);
                            let bits = memory.inner().read_scalar(&self.tcx, range, false).ok()?;
                            bits.to_scalar_int().discard_err()?
                        }
                        _ => value.try_to_scalar_int()?,
                    };
                    v.to_bits(v.size())
                }
            };
            return Some(FfiOperand::bits(ty, bits));
        }
        if let ty::Ref(_, pointee, _) = *t.kind() {
            return self.borrow_constant(value, pointee, t);
        }
        if let (true, ty::Adt(_, args)) = (dyn_metadata(self.tcx, t), t.kind()) {
            let object = self.tcx.erase_and_anonymize_regions(args.type_at(0));
            let concrete = self.vtable_type(value, rustc_abi::Size::ZERO, object)?;
            return Some(self.dyn_tag(object, concrete));
        }
        let value = match value {
            ConstValue::Indirect { alloc_id, offset }
                if t.is_fn_ptr() || thin_pointer(self.tcx, t) =>
            {
                self.stored_pointer(alloc_id, offset)?
            }
            _ => value,
        };
        // The null pointer of a thin raw pointer type (`ptr::null`, `null_mut`). A
        // `*mut ()` may be the state of macOS's `RwLock`: an integer, which symex
        // propagates through the cast back only if it is made by one.
        if thin_pointer(self.tcx, t)
            && t.builtin_deref(true) != Some(self.tcx.types.unit)
            && value
                .try_to_scalar_int()
                .is_some_and(|v| v.to_bits(v.size()) == 0)
        {
            return self.build(t, 0, Op::NullPointer, FfiOperand::default());
        }
        // Any other address (`!0 as *mut T`) is an integer cast to a pointer.
        if thin_pointer(self.tcx, t) {
            if let Some(v) = value.try_to_scalar_int() {
                let address = FfiOperand::bits(Type::U64, v.to_bits(v.size()));
                return self.build(t, 0, Op::IntToPtr, address);
            }
        }
        // Otherwise only the address of a mutable static is a raw pointer constant.
        if let (ty::RawPtr(pointee, _), Some(_)) = (t.kind(), self.mutable_static(value)) {
            return self.borrow_constant(value, *pointee, t);
        }
        // A fn pointer constant is the address of a function.
        if t.is_fn_ptr() {
            let ConstValue::Scalar(interpret::Scalar::Ptr(ptr, _)) = value else {
                return None;
            };
            let interpret::GlobalAlloc::Function { instance, .. } =
                self.tcx.global_alloc(ptr.into_raw_parts().0.alloc_id())
            else {
                return None;
            };
            if !has_signature(self.tcx, instance, t) {
                return None;
            }
            let index = self.instance_address(instance, rustc_span::DUMMY_SP).ok()?;
            let address = self.build(t, 0, Op::FunctionAddress, FfiOperand::default())?;
            let ty = self.type_index(t, rustc_span::DUMMY_SP).ok()?;
            let mut pending = self.pending.borrow_mut();
            let statement = pending.last_mut().unwrap();
            (statement.variant, statement.overflow) = (index, ty);
            return Some(address);
        }
        // rustc cannot destructure a primitive such as a u128, a fn pointer
        // or a raw pointer.
        self.types.borrow_mut().index(self.tcx, t)?;
        if t.is_fn_ptr() || t.is_raw_ptr() || matches!(t.kind(), ty::Pat(..)) {
            return None;
        }
        // A niche type such as core's `UsizeNoHighBit` is a struct of one
        // pattern-typed integer, which rustc keeps as a bare scalar.
        let niche = match t.kind() {
            ty::Adt(def, args) if def.is_struct() => match &def.non_enum_variant().fields.raw[..] {
                [field] => match field.ty(self.tcx, args).kind() {
                    ty::Pat(base, _) => Some(*base),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        };
        if let Some(base) = niche {
            return self.build_aggregate(t, [self.materialize(value, base)?].into());
        }
        if is_type_id(self.tcx, t) {
            return self.type_id_constant(value, t);
        }
        // The `NonNull<()>` in an `io::Error` of std points to a `SimpleMessage`
        // (`io::Error::READ_EXACT_EOF`), or its address encodes an `ErrorKind`.
        if t.ty_adt_def()
            .is_some_and(|def| is_std_item(self.tcx, def.did(), "std::io::Error"))
        {
            if let Some(address) = self.materialize(value, self.tcx.types.usize) {
                return self.wrap_pointer(Op::IntToPtr, address, t);
            }
            let constructor = inherent_method(self.tcx, t, "from_static_message");
            let sig = self.tcx.fn_sig(constructor).instantiate_identity();
            let sig = sig.skip_normalization().skip_binder();
            let message = self.tcx.erase_and_anonymize_regions(sig.inputs()[0]);
            let message = self.borrow_constant(value, message.peel_refs(), message)?;
            return self.wrap_pointer(Op::Cast, message, t);
        }
        // A closure constant has no data: each upvar is itself a closure
        // constant (`map_fold`'s closure holds two).
        if t.is_closure() {
            return self.closure_constant(t);
        }
        if maybe_uninit(self.tcx, t) {
            return self.maybe_uninit_constant(value, t);
        }
        // `LazyLock::new` is the only `const fn` that makes one.
        if lazy_data(self.tcx, t) {
            let ty::Adt(def, args) = t.kind() else {
                return None;
            };
            let field = &def.non_enum_variant().fields[LAZY_FUNCTION];
            let f = self.materialize(value, field.ty(self.tcx, args))?;
            let temp = self.temp(t, 0)?;
            self.push_unwritten(temp, vec![Projection::Field(0)]);
            self.pending.borrow_mut().push(Statement {
                dst: self.slot(temp, vec![Projection::Field(LAZY_FUNCTION.as_u32())]),
                lhs: f,
                ..Default::default()
            });
            return Some(self.slot(temp, vec![]));
        }
        if t.is_union() {
            return self.union_constant(value, t);
        }
        let parts = self
            .tcx
            .try_destructure_mir_constant_for_user_output(value, t)?;
        let operands = parts
            .fields
            .iter()
            .map(|(v, ft)| self.materialize(*v, *ft))
            .collect::<Option<Vec<_>>>()?;
        let temp = self.build_aggregate(t, operands.into())?;
        self.pending.borrow_mut().last_mut()?.variant = parts.variant.map_or(0, |v| v.as_usize());
        // `OnceLock::new` is the only `const fn` that makes one.
        if t.ty_adt_def()
            .is_some_and(|def| is_std_item(self.tcx, def.did(), "std::sync::OnceLock"))
        {
            let (PlaceElem::Field(value, _), _) = field_named(self.tcx, t, "value") else {
                return None;
            };
            let value = Projection::Field(value.as_u32());
            self.push_unwritten(temp.value as usize, vec![value, Projection::Field(0)]);
        }
        Some(temp)
    }
    // The thin pointer that a static or a borrowed constant holds.
    fn stored_pointer(
        &self,
        alloc_id: interpret::AllocId,
        offset: rustc_abi::Size,
    ) -> Option<ConstValue> {
        let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
            return None;
        };
        let range = interpret::alloc_range(offset, self.tcx.data_layout.pointer_size());
        let pointer = memory.inner().read_scalar(&self.tcx, range, true);
        pointer.ok().map(ConstValue::Scalar)
    }
    // The struct `t` whose only data is the pointer that `op` makes of `value`.
    fn wrap_pointer(&self, op: Op, value: FfiOperand, t: Ty<'tcx>) -> Option<FfiOperand> {
        let ty::Adt(def, args) = t.kind() else {
            return self.build(t, 0, op, value);
        };
        let fields = def.non_enum_variant().fields.iter();
        let wrap = |field: &ty::FieldDef| match field.ty(self.tcx, args) {
            marker if marker.is_phantom_data() => self.materialize(ConstValue::ZeroSized, marker),
            field => self.wrap_pointer(op, value, field),
        };
        let operands = fields.map(wrap).collect::<Option<Vec<_>>>()?;
        self.build_aggregate(t, operands.into())
    }
    // A `TypeId` constant: each pointer it holds has the offset that is half
    // of the type's hash, the integer codegen emits.
    fn type_id_constant(&self, value: ConstValue, t: Ty<'tcx>) -> Option<FfiOperand> {
        let ConstValue::Indirect { alloc_id, offset } = value else {
            return None;
        };
        let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
            return None;
        };
        let size = self.tcx.data_layout.pointer_size();
        let half = |at| {
            let range = interpret::alloc_range(at, size);
            let half = memory.inner().read_scalar(&self.tcx, range, true).ok()?;
            let interpret::Scalar::Ptr(pointer, _) = half else {
                return None;
            };
            let (provenance, hash) = pointer.into_raw_parts();
            matches!(
                self.tcx.global_alloc(provenance.alloc_id()),
                interpret::GlobalAlloc::TypeId { .. }
            )
            .then(|| FfiOperand::bits(Type::U64, hash.bytes().into()))
        };
        let halves = [half(offset)?, half(offset + size)?];
        let data = self.build_aggregate(type_id_data(self.tcx), halves.into())?;
        self.build_aggregate(t, [data].into())
    }
    // The value of a `OnceLock` or `LazyLock` before std writes it, which only `unsafe`
    // code of the crate could read. Zeros keep a lock that is a constant one, so that
    // symex folds its state.
    fn push_unwritten(&self, local: usize, projection: Vec<Projection>) {
        if !self.crate_unsafe {
            self.pending.borrow_mut().push(Statement {
                op: Op::Zero,
                dst: self.slot(local, projection),
                ..Default::default()
            });
        }
    }
    // `MaybeUninit::uninit()` holds no initialised byte. Another constant may
    // hold bytes that are no value of `T` or lie in its padding, which reading
    // it as a `T` would lose, so `T` must be plain integer data or zero-sized.
    fn maybe_uninit_constant(&self, value: ConstValue, t: Ty<'tcx>) -> Option<FfiOperand> {
        let ty::Adt(def, args) = t.kind() else {
            return None;
        };
        let env = ty::TypingEnv::fully_monomorphized();
        let layout = self.tcx.layout_of(env.as_query_input(t)).ok()?;
        let uninit = match value {
            ConstValue::Indirect { alloc_id, offset } => {
                let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
                    return None;
                };
                let range = interpret::alloc_range(offset, layout.size);
                let mask = memory.inner().init_mask();
                matches!(mask.is_range_initialized(range), Err(hole) if hole.size == layout.size)
            }
            _ => false,
        };
        let operand = if uninit {
            FfiOperand::bits(Type::Unit, 0)
        } else if layout.is_zst() || data_bytes(self.tcx, args.type_at(0), false).is_some() {
            let field = &def.non_enum_variant().fields[rustc_abi::FieldIdx::from_u32(1)];
            self.materialize(value, field.ty(self.tcx, args))?
        } else {
            return None;
        };
        self.build_union(t, usize::from(!uninit), operand)
    }
    // A union `t` whose field number `field` was written.
    fn build_union(&self, t: Ty<'tcx>, field: usize, value: FfiOperand) -> Option<FfiOperand> {
        let temp = self.build_aggregate(t, [value].into())?;
        let mut pending = self.pending.borrow_mut();
        let statement = pending.last_mut()?;
        (statement.op, statement.variant) = (Op::UnionAggregate, field);
        Some(temp)
    }
    // The bytes of a union constant do not say which field was written. One whose
    // data are the initialised bytes leaves the same ones uninitialised, and symex
    // folds it. Without one, the bytes are copied if all are initialised.
    fn union_constant(&self, value: ConstValue, t: Ty<'tcx>) -> Option<FfiOperand> {
        let ConstValue::Indirect { alloc_id, offset } = value else {
            return None;
        };
        let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
            return None;
        };
        let env = ty::TypingEnv::fully_monomorphized();
        let size_of = |t| Some(self.tcx.layout_of(env.as_query_input(t)).ok()?.size.bytes());
        let size = size_of(t)?;
        let range = interpret::alloc_range(offset, rustc_abi::Size::from_bytes(size));
        let chunks = memory.inner().init_mask().range_as_init_chunks(range);
        let written: Vec<_> = chunks
            .filter(|chunk| chunk.is_init())
            .map(|chunk| chunk.range())
            .map(|r| (r.start - offset).bytes()..(r.end - offset).bytes())
            .collect();
        let full = written == [0..size];
        for (i, f) in components(self.tcx, t).into_iter().enumerate() {
            let end = size_of(f)?;
            let matches = match f.kind() {
                ty::Tuple(ts) if ts.is_empty() => written.is_empty(),
                // A NaN would lose its bits.
                ty::Float(_) => !full && written == [0..end],
                ty::Adt(def, _) if def.is_union() => written.iter().all(|r| r.end <= end),
                _ => data_ranges(self.tcx, f, false).is_some_and(|data| data == written),
            };
            if matches {
                if let Some(field) = self.materialize(value, f) {
                    return self.build_union(t, i, field);
                }
            }
        }
        if !full {
            return None;
        }
        let bytes = Ty::new_array(self.tcx, self.tcx.types.u8, size);
        let value = self.materialize(value, bytes)?;
        self.reinterpret(value, bytes, t)
    }
    // A transmute between `from` and `to`, one of which is or holds a union. An
    // array of structs is taken apart or put together by value, as symex reads
    // none through a pointer to scalars.
    fn transmute_union(
        &self,
        value: FfiOperand,
        from: Ty<'tcx>,
        to: Ty<'tcx>,
    ) -> Option<FfiOperand> {
        let viewed = |t| match struct_array(self.tcx, t) {
            true => Some(Ty::new_array(
                self.tcx,
                self.tcx.types.u8,
                data_bytes(self.tcx, t, true)?,
            )),
            false => Some(t),
        };
        let (source, target) = (viewed(from)?, viewed(to)?);
        let mut value = value;
        if source != from {
            value = self.build(source, 0, Op::Transmute, value)?;
        }
        value = self.reinterpret(value, source, target)?;
        if target != to {
            value = self.build(to, 0, Op::Transmute, value)?;
        }
        Some(value)
    }
    // `value`, of type `from`, as a `to` of the same size: a copy through a
    // pointer into the one of the two that has the greater alignment.
    fn reinterpret(&self, value: FfiOperand, from: Ty<'tcx>, to: Ty<'tcx>) -> Option<FfiOperand> {
        let view = |object: FfiOperand, t: Ty<'tcx>, viewed: Ty<'tcx>| {
            let address = self.build(Ty::new_mut_ptr(self.tcx, t), 0, Op::Ref, object)?;
            let pointer = self.build(Ty::new_mut_ptr(self.tcx, viewed), 0, Op::Cast, address)?;
            Some(self.slot(pointer.value as usize, vec![Projection::Deref]))
        };
        if alignment(self.tcx, from)? >= alignment(self.tcx, to)? {
            let object = self.build(from, 0, Op::Use, value)?;
            return self.build(to, 0, Op::Use, view(object, from, to)?);
        }
        let object = self.slot(self.temp(to, 0)?, vec![]);
        let dst = view(object, to, from)?;
        self.pending.borrow_mut().push(Statement {
            dst,
            lhs: value,
            ..Default::default()
        });
        Some(object)
    }
    // The mutable static whose address a constant is.
    fn mutable_static(&self, value: ConstValue) -> Option<DefId> {
        let ConstValue::Scalar(interpret::Scalar::Ptr(ptr, _)) = value else {
            return None;
        };
        let interpret::GlobalAlloc::Static(def_id) =
            self.tcx.global_alloc(ptr.into_raw_parts().0.alloc_id())
        else {
            return None;
        };
        self.types
            .borrow()
            .mutable_statics
            .contains(&def_id)
            .then_some(def_id)
    }
    // The global of a mutable static, whose initializer the entry function
    // assigned.
    fn static_object(&self, def_id: DefId, t: Ty<'tcx>) -> Option<FfiOperand> {
        let temp = self.temp(t, 2)?;
        self.temps.borrow_mut().last_mut()?.name = static_name(self.tcx, def_id);
        Some(self.slot(temp, vec![]))
    }
    // The static that an `Arc` of a `T` of `size` bytes, `offset` bytes into its
    // `ArcInner`, may point to instead of the heap: `Arc<[T; 0]>` from a default `Arc<[T]>`.
    fn empty_arc(&self, method: DefId, size: u64, offset: u64) -> Box<[FfiOperand]> {
        let of_arc = self.tcx.def_path_str(method).starts_with("std::sync::");
        if !of_arc || size != 0 || offset != 16 {
            return Box::default();
        }
        let library = self.types.borrow().library_static;
        let object = library.and_then(|def| {
            let object = self.types.borrow().statics.get(&def).copied();
            self.static_object(def, object?)
        });
        object.into_iter().collect()
    }
    // Assigns each of the crate's mutable statics its initializer. A static
    // whose type or initializer is not lowered is not registered, so a use of
    // it is rejected as a constant.
    fn initialise_statics(&self) {
        let items = self.tcx.hir_crate_items(());
        let library = self.types.borrow().library_static;
        for def_id in items.definitions().map(|id| id.to_def_id()).chain(library) {
            if !matches!(self.tcx.def_kind(def_id), DefKind::Static { .. }) {
                continue;
            }
            // Without `'static`, as in the bodies that use it.
            let object = self.tcx.erase_and_anonymize_regions(
                self.tcx
                    .type_of(def_id)
                    .instantiate_identity()
                    .skip_normalization(),
            );
            if self.tcx.is_foreign_item(def_id) {
                self.initialise_extern_static(def_id, object);
                continue;
            }
            let Ok(memory) = self.tcx.eval_static_initializer(def_id) else {
                continue;
            };
            // A thread-local one is a global too: threads are rejected.
            if !memory.inner().mutability.is_mut() && !self.tcx.is_thread_local_static(def_id) {
                continue;
            }
            let before = (
                self.pending.borrow().len(),
                self.temps.borrow().len(),
                self.types.borrow().dyn_sources.len(),
            );
            // rustc reads no discriminant from a mutable allocation.
            let mut initial = memory.inner().clone();
            initial.mutability = ty::Mutability::Not;
            let initial = self
                .tcx
                .reserve_and_set_memory_alloc(self.tcx.mk_const_alloc(initial));
            let contents = self.materialize(
                ConstValue::Indirect {
                    alloc_id: initial,
                    offset: rustc_abi::Size::ZERO,
                },
                object,
            );
            let global =
                contents.and_then(|c| self.global_object(static_name(self.tcx, def_id), object, c));
            let mut types = self.types.borrow_mut();
            if global.is_some() && types.statics.get(&def_id).is_none_or(|&t| t == object) {
                types.statics.insert(def_id, object);
                types.mutable_statics.insert(def_id);
            } else {
                types.dyn_sources.truncate(before.2);
                drop(types);
                self.pending.borrow_mut().truncate(before.0);
                self.temps.borrow_mut().truncate(before.1);
            }
        }
    }
    // An `extern` static has no definition the frontend can see, so it is a
    // global of any value, fixed until written. Only scalars are lowered. Every
    // declaration of a symbol names that global, so one whose symbol the crate
    // defines or declares with another type is not lowered.
    fn initialise_extern_static(&self, def_id: DefId, object: Ty<'tcx>) {
        if scalar(object).is_none() || object.is_char() {
            return;
        }
        let symbol = static_symbol(self.tcx, def_id);
        let mut declared = false;
        for id in self.tcx.hir_crate_items(()).definitions() {
            let other = id.to_def_id();
            if other == def_id
                || !matches!(self.tcx.def_kind(other), DefKind::Static { .. })
                || static_symbol(self.tcx, other) != symbol
            {
                continue;
            }
            let t = self.tcx.type_of(other).instantiate_identity();
            if !self.tcx.is_foreign_item(other) || t.skip_normalization() != object {
                return;
            }
            declared |= self.types.borrow().statics.contains_key(&other);
        }
        if declared {
            let mut types = self.types.borrow_mut();
            types.statics.insert(def_id, object);
            types.mutable_statics.insert(def_id);
            return;
        }
        if self.havoc_extern_static(def_id, object).is_some() {
            let mut types = self.types.borrow_mut();
            types.statics.insert(def_id, object);
            types.mutable_statics.insert(def_id);
        }
    }
    // Assigns any value to the global of the `extern` static `def_id`.
    fn havoc_extern_static(&self, def_id: DefId, object: Ty<'tcx>) -> Option<FfiOperand> {
        let value = FfiOperand {
            ty: scalar(object)?,
            ..Default::default()
        };
        let global = self.build(object, 2, Op::Nondet, value)?;
        self.temps.borrow_mut().last_mut()?.name = static_name(self.tcx, def_id);
        Some(global)
    }
    // Any value of `t`, built field by field. None if `t` holds anything but
    // integers, floats and bools in structs, tuples and arrays, or is larger than
    // 4096 bytes: each field takes a statement.
    fn any_value(&self, t: Ty<'tcx>) -> Option<FfiOperand> {
        let env = ty::TypingEnv::fully_monomorphized();
        let t = self
            .tcx
            .try_normalize_erasing_regions(env, ty::Unnormalized::new(t))
            .ok()?;
        let layout = self.tcx.layout_of(env.as_query_input(t)).ok()?;
        if layout.size.bytes() > 4096 {
            return None;
        }
        let fields = match t.kind() {
            _ if t.is_unit() => return Some(FfiOperand::bits(Type::Unit, 0)),
            ty::Bool | ty::Int(_) | ty::Uint(_) | ty::Float(_) => {
                let value = FfiOperand {
                    ty: scalar(t)?,
                    ..Default::default()
                };
                return self.build(t, 0, Op::Nondet, value);
            }
            ty::Array(element, len) => {
                let len = len.try_to_target_usize(self.tcx).filter(|&n| n <= 4096)?;
                vec![*element; len as usize]
            }
            ty::Tuple(ts) => ts.to_vec(),
            ty::Adt(def, args) if def.is_struct() && !has_model(self.tcx, t) => {
                def.all_fields().map(|f| f.ty(self.tcx, args)).collect()
            }
            _ => return None,
        };
        let values = fields.into_iter().map(|t| self.any_value(t));
        let values = values.collect::<Option<Vec<_>>>()?;
        self.build_aggregate(t, values.into())
    }
    // The effects of a call of an `extern` function of the crate, whose definition
    // the frontend cannot see: it may read what a reference points to and write
    // what a `&mut` one does and each `extern` `static mut`. Other memory of the
    // crate is out of its reach, since it gets no other pointer it may write
    // through, no address is exposed and it can name nothing of the crate but
    // `main`, which it is assumed not to call. It is also assumed not to keep a
    // `&mut` past the call, as a later one could then write through it. A `&mut`
    // whose declared lifetime may outlast the call is rejected: one that is not
    // late-bound, or that another part of the signature names, which can imply
    // that it is `'static` (`PhantomData<&'static &'a ()>`).
    fn extern_call(
        &self,
        id: DefId,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        result: Ty<'tcx>,
        span: rustc_span::Span,
    ) -> Result<(), String> {
        let tcx = self.tcx;
        let env = ty::TypingEnv::fully_monomorphized();
        if !matches!(
            tcx.fn_sig(id).skip_binder().abi(),
            rustc_abi::ExternAbi::C { unwind: false }
                | rustc_abi::ExternAbi::System { unwind: false }
        ) {
            return self.fail(span, "call of an extern function with this ABI");
        }
        if exports_symbol(tcx) {
            return self.fail(
                span,
                "call of an extern function in a crate that exports a symbol",
            );
        }
        if scalar(result).is_none() || result.is_char() {
            return self.fail(span, "result of an extern function");
        }
        let signature = tcx.liberate_late_bound_regions(id, tcx.fn_sig(id).skip_binder());
        let declared = signature.inputs();
        let lent = |t: Ty<'tcx>| {
            let ty::Ref(region, ..) = *t.kind() else {
                return false;
            };
            let named_inside = |t: &Ty<'tcx>| {
                let inside = t.builtin_deref(false).unwrap_or(*t);
                tcx.any_free_region_meets(&inside, |r| r == region)
            };
            matches!(region.kind(), ty::ReLateParam(_)) && !declared.iter().any(named_inside)
        };
        let mut written = vec![];
        for (i, arg) in args.iter().enumerate() {
            let t = arg.node.ty(&self.body.local_decls, tcx);
            let lent = declared.get(i).is_some_and(|&t| lent(t));
            let pointee = match *t.kind() {
                ty::Ref(_, pointee, ty::Mutability::Mut) if lent && pointee.is_sized(tcx, env) => {
                    Some(pointee)
                }
                ty::Ref(_, pointee, ty::Mutability::Not)
                    if pointee.is_sized(tcx, env) && pointee.is_freeze(tcx, env) =>
                {
                    Some(pointee)
                }
                _ => None,
            };
            if !pointer_free(tcx, pointee.unwrap_or(t), 0) {
                return self.fail(span, "argument of an extern function");
            }
            let value = self.operand(&arg.node)?;
            // Reading the pointee keeps the checks of a callee that does.
            if let Some(pointee) = pointee.filter(|&p| !zero_sized(tcx, p)) {
                let read = self
                    .build(t, 0, Op::Use, value)
                    .map(|copy| self.slot(copy.value as usize, vec![Projection::Deref]));
                let Some(read) = read else {
                    return self.fail(span, "argument of an extern function");
                };
                self.push_validity(read, pointee, false)?;
                if self.build(pointee, 0, Op::Use, read).is_none() {
                    return self.fail(span, "argument of an extern function");
                }
                if t.is_mutable_ptr() {
                    written.push((read, pointee));
                }
            }
        }
        for (dst, pointee) in written {
            let Some(lhs) = self.any_value(pointee) else {
                return self.fail(span, "argument of an extern function");
            };
            self.pending.borrow_mut().push(Statement {
                op: Op::Use,
                dst,
                lhs,
                ..Default::default()
            });
        }
        if self.types.borrow_mut().extern_calls.insert(id) {
            eprintln!(
                "warning: no body for extern function {}: it is assumed to return, with any value, and may write any extern static mut and what its &mut arguments point to, which it does not keep",
                tcx.item_name(id)
            );
        }
        let mut statics = Vec::from_iter(self.types.borrow().mutable_statics.clone());
        statics.retain(|&s| tcx.is_foreign_item(s) && tcx.is_mutable_static(s));
        statics.sort_by_key(|s| s.index.as_u32());
        let mut written = std::collections::HashSet::new();
        for def in statics {
            if !written.insert(static_name(tcx, def)) {
                continue;
            }
            let object = self.types.borrow().statics[&def];
            self.havoc_extern_static(def, object);
        }
        Ok(())
    }
    fn temp(&self, t: Ty<'tcx>, is_static: u64) -> Option<usize> {
        let ty = self.types.borrow_mut().index(self.tcx, t)?;
        let temp = self.first_temp + self.temps.borrow().len();
        self.temps.borrow_mut().push(Local {
            ty,
            name: format!("const#{temp}"),
            is_static,
            read_only: 0,
        });
        Some(temp)
    }
    // A fresh local of type t, assigned op applied to lhs before the reading
    // statement.
    fn build(&self, t: Ty<'tcx>, is_static: u64, op: Op, lhs: FfiOperand) -> Option<FfiOperand> {
        let temp = self.temp(t, is_static)?;
        self.pending.borrow_mut().push(Statement {
            op,
            dst: self.slot(temp, vec![]),
            lhs,
            ..Default::default()
        });
        Some(self.slot(temp, vec![]))
    }
    // `op` of the usize `lhs` and a constant.
    fn build_binary(&self, op: Op, lhs: FfiOperand, rhs: u64) -> Option<FfiOperand> {
        let temp = self.build(self.tcx.types.usize, 0, op, lhs)?;
        self.pending.borrow_mut().last_mut()?.rhs = FfiOperand::bits(Type::U64, rhs.into());
        Some(temp)
    }
    fn build_aggregate(&self, t: Ty<'tcx>, operands: Box<[FfiOperand]>) -> Option<FfiOperand> {
        let temp = self.build(t, 0, Op::Aggregate, FfiOperand::default())?;
        self.pending.borrow_mut().last_mut()?.operands = Slice::from_slice(&operands);
        self.arena.borrow_mut().operands.push(operands);
        Some(temp)
    }
    // An immutable static reads as a constant of its initializer. A static
    // whose memory may change (`static mut`, interior mutability) is rejected:
    // each borrow copies the pointee, so writes would not persist.
    fn constant_alloc(&self, alloc_id: interpret::AllocId) -> Option<interpret::AllocId> {
        match self.tcx.global_alloc(alloc_id) {
            interpret::GlobalAlloc::Memory(_) => Some(alloc_id),
            interpret::GlobalAlloc::Static(def_id)
                if !self.tcx.is_thread_local_static(def_id)
                    && !self.tcx.is_foreign_item(def_id) =>
            {
                let memory = self.tcx.eval_static_initializer(def_id).ok()?;
                // std's count of panicking threads is written only while a
                // panic unwinds, which `-Cpanic=abort` does not model: it stays 0.
                (memory.inner().mutability.is_not()
                    || self.tcx.def_path_str(def_id) == "std::rt::panic_count::GLOBAL_PANIC_COUNT")
                    .then(|| self.tcx.reserve_and_set_memory_alloc(memory))
            }
            _ => None,
        }
    }
    // rustc does not say whether a local keeps its storage once its value is
    // moved out, so the extent of each one moved at `at` becomes unknown.
    fn withdraw_extents(
        &self,
        at: Location,
        stmts: &mut Vec<Statement>,
        line: usize,
    ) -> Result<(), String> {
        let mut moved = MovedOut(&self.borrowed, Vec::new());
        rustc_middle::mir::visit::Visitor::visit_location(&mut moved, self.body, at);
        for local in moved.1 {
            if self.locals[local.as_usize()].0 != METADATA {
                let object = self.local(Place::from(local))?;
                stmts.push(Statement {
                    line,
                    ..extent_of(object, 0)
                });
            }
        }
        Ok(())
    }
    // Whether a comparison in this body asks if two pointers are the same: in
    // the crate, `PartialEq::eq` of pointers (which std calls on the
    // elements of a collection, say), `ptr::eq`, `ptr::addr_eq`, `Rc::ptr_eq` and
    // its like. std's other bodies compare the ends of one object.
    fn identity(&self) -> bool {
        let name = self.tcx.opt_item_name(self.body.source.def_id());
        self.entry.is_none()
            || name.is_some_and(|n| matches!(n.as_str(), "eq" | "ptr_eq" | "addr_eq"))
    }
    // `Cell::swap` compares references to two live cells: into different objects
    // they differ, unless the cells are zero-sized and the swap does nothing.
    fn cell_swap(&self) -> bool {
        let def = self.body.source.def_id();
        !def.is_local() && self.tcx.def_path_str(def) == "std::cell::Cell::<T>::swap"
    }
    // Whether core's sorts or `io::Error` called this `wrapping_*` method. The former step
    // at most one element out of the slice, the latter takes a tag off an address that has
    // it, and symex folds their pointers only if it sees whole addresses.
    fn offset_near_object(&self) -> bool {
        let ids = self.ids.borrow();
        let mut caller = self.index;
        while ids[caller].2.is_some()
            && self
                .tcx
                .opt_item_name(ids[caller].0.def_id())
                .is_some_and(|name| name.as_str().starts_with("wrapping_"))
        {
            caller = ids[caller].1;
        }
        let caller = ids[caller].0.def_id();
        core_sort_item(self.tcx, caller) || io_item(self.tcx, caller)
    }
    // A static is one object, whose address every borrow shares: a global
    // assigned its immutable initializer before each borrow.
    fn global_object(&self, name: String, t: Ty<'tcx>, contents: FfiOperand) -> Option<FfiOperand> {
        let object = self.build(t, 2, Op::Use, contents)?;
        self.temps.borrow_mut().last_mut()?.name = name;
        Some(object)
    }
    // The type that the vtable pointer at `at` in the constant `value` names: that of
    // the value behind a `&dyn Trait`, or of a `DynMetadata`.
    fn vtable_type(
        &self,
        value: ConstValue,
        at: rustc_abi::Size,
        object: Ty<'tcx>,
    ) -> Option<Ty<'tcx>> {
        let ConstValue::Indirect { alloc_id, offset } = value else {
            return None;
        };
        let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
            return None;
        };
        let size = self.tcx.data_layout.pointer_size();
        let range = interpret::alloc_range(offset + at, size);
        let vtable = memory.inner().read_scalar(&self.tcx, range, true).ok()?;
        let interpret::Scalar::Ptr(vtable, _) = vtable else {
            return None;
        };
        let vtable = vtable.into_raw_parts().0.alloc_id();
        let interpret::GlobalAlloc::VTable(concrete, _) = self.tcx.global_alloc(vtable) else {
            return None;
        };
        // As for a coercion (`exposes_type_id`).
        let exposed = self.crate_unsafe && holds_type_id(self.tcx, concrete);
        (!exposed && !forwards_dyn(concrete, object))
            .then(|| self.tcx.erase_and_anonymize_regions(concrete))
    }
    // `borrow`, a reference to `object`, as the `t` that refers to `pointee`.
    fn unsize_borrow(
        &self,
        borrow: FfiOperand,
        object: Ty<'tcx>,
        pointee: Ty<'tcx>,
        t: Ty<'tcx>,
    ) -> Option<FfiOperand> {
        if object == pointee {
            return Some(borrow);
        }
        let reference = self.build(t, 0, Op::Unsize, borrow)?;
        if pointee.is_trait() {
            let tag = self.dyn_tag(self.tcx.erase_and_anonymize_regions(pointee), object);
            self.pending.borrow_mut().last_mut()?.rhs = tag;
        }
        Some(reference)
    }
    // The pointee lives in rustc's allocation for the constant or static; a
    // slice or `str` borrows it as an array of its length, a `dyn` as the type
    // of its value.
    fn borrow_constant(
        &self,
        value: ConstValue,
        pointee: Ty<'tcx>,
        t: Ty<'tcx>,
    ) -> Option<FfiOperand> {
        // An integer address points to no allocation (a zero-sized pointee).
        let target = |pointer: interpret::Scalar| match pointer {
            interpret::Scalar::Ptr(ptr, _) => {
                let (provenance, offset) = ptr.into_raw_parts();
                Some((provenance.alloc_id(), offset))
            }
            interpret::Scalar::Int(_) => None,
        };
        let array = |element, length| Ty::new_array(self.tcx, element, length);
        let element = match pointee.kind() {
            ty::Slice(element) => Some(*element),
            ty::Str => Some(self.tcx.types.u8),
            _ => None,
        };
        let sized = if pointee.is_trait() {
            self.vtable_type(value, self.tcx.data_layout.pointer_size(), pointee)?
        } else {
            pointee
        };
        // A constant that ends in a slice has no sized object to borrow.
        if unsized_tail(self.tcx, sized).is_some() {
            return None;
        }
        let (place, object) = match (value, element) {
            (ConstValue::Slice { alloc_id, meta }, Some(element)) => (
                Some((alloc_id, rustc_abi::Size::ZERO)),
                array(element, meta),
            ),
            // A reference stored in memory: the pointer, then a slice's length.
            (ConstValue::Indirect { alloc_id, offset }, element) => {
                let interpret::GlobalAlloc::Memory(memory) = self.tcx.global_alloc(alloc_id) else {
                    return None;
                };
                let size = self.tcx.data_layout.pointer_size();
                let read = |at, provenance| {
                    let range = interpret::alloc_range(at, size);
                    memory
                        .inner()
                        .read_scalar(&self.tcx, range, provenance)
                        .ok()
                };
                let data = target(read(offset, true)?);
                match element {
                    Some(element) => {
                        let length = read(offset + size, false)?;
                        let length = length.to_target_usize(&self.tcx).discard_err()?;
                        (data, array(element, length))
                    }
                    None => (data, sized),
                }
            }
            (ConstValue::Scalar(pointer), _) => (target(pointer), sized),
            _ => return None,
        };
        // `ThinBox::new_unsize` of a zero-sized value takes the address after this
        // metadata. The global made here is aligned as the metadata, so a value of a
        // larger alignment, which puts padding before it, is rejected. The code is
        // also lowered, but not reached, for a value with a size.
        if thin_box_item(self.tcx, self.body.source.def_id())
            && place.is_some_and(|(_, offset)| offset != rustc_abi::Size::ZERO)
            && self
                .body
                .args_iter()
                .any(|value| zero_sized(self.tcx, self.body.local_decls[value].ty))
        {
            return None;
        }
        let env = ty::TypingEnv::fully_monomorphized();
        let layout = self.tcx.layout_of(env.as_query_input(object)).ok()?;
        // A mutable static is one global, assigned at entry: a borrow or
        // address of it names the global and assigns nothing.
        if let Some((id, offset)) = place {
            if let interpret::GlobalAlloc::Static(def_id) = self.tcx.global_alloc(id) {
                let types = self.types.borrow();
                if types.mutable_statics.contains(&def_id) {
                    if offset != rustc_abi::Size::ZERO || types.statics[&def_id] != object {
                        return None;
                    }
                    drop(types);
                    let holder = self.static_object(def_id, object)?;
                    let reference = if t.is_raw_ptr() {
                        t
                    } else {
                        Ty::new_imm_ref(self.tcx, self.tcx.lifetimes.re_erased, object)
                    };
                    let borrow = self.build(reference, 0, Op::Ref, holder)?;
                    if !self.tcx.is_foreign_item(def_id) {
                        self.pending
                            .borrow_mut()
                            .push(extent_of(holder, extent(self.tcx, object)));
                    }
                    return if t.is_raw_ptr() {
                        Some(borrow)
                    } else {
                        self.unsize_borrow(borrow, object, pointee, t)
                    };
                }
                drop(types);
                if empty_arc_static(self.tcx, def_id) {
                    self.types.borrow_mut().missed_static = Some(def_id);
                    return None;
                }
            }
        }
        let (contents, read_only) = match place {
            // A zero-sized pointee has no allocation behind its address.
            _ if layout.is_zst() => (ConstValue::ZeroSized, false),
            Some((alloc_id, offset)) => {
                let alloc_id = self.constant_alloc(alloc_id)?;
                let memory = self.tcx.global_alloc(alloc_id).unwrap_memory();
                let read_only = memory.inner().mutability.is_not();
                (ConstValue::Indirect { alloc_id, offset }, read_only)
            }
            None => return None,
        };
        let contents = self.materialize(contents, object)?;
        // A borrow into a static at an offset or as another type is
        // rejected; one into an allocation copies its pointee.
        let at_start = |offset| offset == rustc_abi::Size::ZERO;
        let shared = match place.map(|(id, offset)| (id, self.tcx.global_alloc(id), offset)) {
            Some((_, interpret::GlobalAlloc::Static(def_id), offset)) => {
                if !at_start(offset)
                    || *self
                        .types
                        .borrow_mut()
                        .statics
                        .entry(def_id)
                        .or_insert(object)
                        != object
                {
                    return None;
                }
                Some(static_name(self.tcx, def_id))
            }
            Some((id, interpret::GlobalAlloc::Memory(_), offset)) if at_start(offset) => {
                (*self.types.borrow_mut().allocs.entry(id).or_insert(object) == object)
                    .then(|| format!("#{id:?}"))
            }
            _ => None,
        };
        let holder = match shared {
            Some(name) => self.global_object(name, object, contents)?,
            None => self.build(object, 1, Op::Use, contents)?,
        };
        self.temps.borrow_mut().last_mut()?.read_only = read_only.into();
        let reference = Ty::new_imm_ref(self.tcx, self.tcx.lifetimes.re_erased, object);
        let borrow = self.build(reference, 0, Op::Ref, holder)?;
        if matches!(place, Some((id, _))
            if matches!(self.tcx.global_alloc(id), interpret::GlobalAlloc::Static(_)))
        {
            self.pending
                .borrow_mut()
                .push(extent_of(holder, extent(self.tcx, object)));
        }
        self.unsize_borrow(borrow, object, pointee, t)
    }
    // Moves the statements building constants read at line into stmts.
    fn flush(&self, stmts: &mut Vec<Statement>, line: usize) {
        stmts.extend(
            self.pending
                .take()
                .into_iter()
                .map(|s| Statement { line, ..s }),
        );
    }
    // `&*p`, `&mut *p` or `&(*p).f` of a raw pointer `p`, in a crate with
    // `unsafe` code, of a sized pointee that occupies memory or a `slice_like`.
    fn reborrows_raw_pointer(&self, q: &Place<'tcx>) -> bool {
        let env = ty::TypingEnv::fully_monomorphized();
        let mut place = rustc_middle::mir::PlaceTy::from_ty(self.body.local_decls[q.local].ty);
        let mut raw = false;
        for elem in q.projection {
            raw |= matches!(elem, ProjectionElem::Deref) && place.ty.is_raw_ptr();
            place = place.projection_ty(self.tcx, elem);
        }
        if self.slice_like(place.ty) {
            return self.crate_unsafe && raw;
        }
        let layout = self.tcx.layout_of(env.as_query_input(place.ty));
        self.crate_unsafe
            && raw
            && place.ty.is_sized(self.tcx, env)
            && layout.is_ok_and(|layout| !layout.is_zst())
    }
    // A slice, a `str` or a struct that ends in one.
    fn slice_like(&self, t: Ty<'tcx>) -> bool {
        t.is_slice()
            || t.is_str()
            || slice_newtype(self.tcx, t).is_some()
            || slice_tail(self.tcx, t).is_some()
    }
    // The size of the value of type `t`, a `slice_like`,
    // that the wide pointer points to: at each level the tail's offset plus its
    // size, rounded up to the struct's alignment.
    fn slice_tail_size(&self, t: Ty<'tcx>, pointer: FfiOperand) -> Option<FfiOperand> {
        let env = ty::TypingEnv::fully_monomorphized();
        let usize = self.tcx.types.usize;
        if slice_tail(self.tcx, t).is_none() {
            let slice = slice_newtype(self.tcx, t).unwrap_or(t);
            let element = slice_element(self.tcx, slice);
            let element = self.tcx.layout_of(env.as_query_input(element)).ok()?;
            let length = self.build(usize, 0, Op::Length, pointer)?;
            return self.build_binary(Op::UncheckedMul, length, element.size.bytes());
        }
        let layout = self.tcx.layout_of(env.as_query_input(t)).ok()?;
        let offset = layout.fields.offset(layout.fields.count().checked_sub(1)?);
        let tail = last_field(self.tcx, t)?;
        self.size_with_tail(tail, pointer, offset.bytes(), layout.align.abi.bytes())
    }
    // The size of a struct of alignment `align` that ends, `offset` bytes in, in the
    // value of type `tail`, a `slice_like`, that the wide pointer points to.
    fn size_with_tail(
        &self,
        tail: Ty<'tcx>,
        pointer: FfiOperand,
        offset: u64,
        align: u64,
    ) -> Option<FfiOperand> {
        let size = self.slice_tail_size(tail, pointer)?;
        let end = self.build_binary(Op::UncheckedAdd, size, offset + align - 1)?;
        self.build_binary(Op::BitAnd, end, !(align - 1))
    }
    // The checks that `q`, a `slice_like` reached through a raw pointer, is valid:
    // its size is at most `isize::MAX`, and a read of the ends of a slice, or of
    // each sized field of a struct and the ends of the bytes it spans, its
    // trailing padding included. None if ESBMC's object lacks the padding of a
    // `repr(align)`.
    fn check_slice_like(&self, q: Place<'tcx>) -> Option<Vec<Statement>> {
        let env = ty::TypingEnv::fully_monomorphized();
        let align = |t| alignment(self.tcx, t);
        let t = q.ty(&self.body.local_decls, self.tcx).ty;
        let (id, mut projection) = self.place(q).ok()?;
        let wide = Ty::new_imm_ptr(self.tcx, t);
        let wide = self.build(wide, 0, Op::Ref, self.slot(id, projection.clone()))?;
        let size = self.slice_tail_size(t, wide)?;
        // Overflows if and only if the size exceeds `isize::MAX`.
        self.build(self.tcx.types.usize, 0, Op::UncheckedAdd, size)?;
        self.pending.borrow_mut().last_mut()?.rhs = FfiOperand::bits(Type::U64, 1 << 63);
        let range = |lhs, rhs| Statement {
            op: Op::ValidRange,
            lhs,
            rhs,
            ..Default::default()
        };
        if slice_tail(self.tcx, t).is_none() {
            let slice = slice_newtype(self.tcx, t).unwrap_or(t);
            let element = env.as_query_input(slice_element(self.tcx, slice));
            // Reading a zero-sized element reads no byte.
            if self.tcx.layout_of(element).ok()?.is_zst() {
                return Some(vec![]);
            }
            let slice = self.slot(id, projection);
            return Some(vec![range(slice, slice)]);
        }
        let bytes = Ty::new_imm_ptr(self.tcx, self.tcx.types.u8);
        let mut checks = vec![range(self.build(bytes, 0, Op::Cast, wide)?, size)];
        let mut tail = t;
        while slice_tail(self.tcx, tail).is_some() {
            let fields = components(self.tcx, tail);
            if align(tail) > fields.iter().filter_map(|&f| align(f)).max() {
                return None;
            }
            let last = fields.len() - 1;
            for i in 0..last {
                let mut field = projection.clone();
                field.push(Projection::Field(i as u32));
                checks.push(Statement {
                    op: Op::DerefCheck,
                    lhs: self.slot(id, field),
                    ..Default::default()
                });
            }
            projection.push(Projection::Field(last as u32));
            tail = fields[last];
        }
        Some(checks)
    }
    fn local(&self, p: Place<'tcx>) -> Result<FfiOperand, String> {
        let (id, projection) = self.place(p)?;
        Ok(self.slot(id, projection))
    }
    // The tag of (dyn type, concrete type), registering the coercion.
    fn dyn_tag(&self, object: Ty<'tcx>, concrete: Ty<'tcx>) -> FfiOperand {
        let tag = self.types.borrow_mut().coerce(self.tcx, object, concrete);
        FfiOperand {
            ty: Type::U64,
            value: tag as u64,
            ..Default::default()
        }
    }
    // The place an operand reads; a tuple or closure constant is first built
    // into a fresh local.
    // A pointer that is valid for no access but is non-null and aligned.
    // ESBMC has no integer-to-pointer cast, so it points at a static that
    // nothing else touches: of the pointee's type when that is zero-sized,
    // else an empty array, so an access of the pointee is out of bounds.
    fn dangling(&self, pointee: Ty<'tcx>, dst: FfiOperand) -> Result<Statement, String> {
        let env = ty::TypingEnv::fully_monomorphized();
        let zst = self
            .tcx
            .layout_of(env.as_query_input(pointee))
            .is_ok_and(|layout| layout.is_zst());
        let object_ty = if zst {
            pointee
        } else {
            Ty::new_array(self.tcx, pointee, 0)
        };
        let Some(object) = self.temp(object_ty, 1) else {
            return self.fail(self.body.span, "dangling pointer");
        };
        let object_ptr = Ty::new_mut_ptr(self.tcx, object_ty);
        let Some(address) = self.build(object_ptr, 0, Op::Ref, self.slot(object, vec![])) else {
            return self.fail(self.body.span, "dangling pointer");
        };
        Ok(Statement {
            op: Op::Cast,
            dst,
            lhs: address,
            ..Default::default()
        })
    }
    // The raw pointer of a `NonNull` operand, which MIR passes where an
    // allocator symbol takes a `*mut u8`, or the operand itself.
    fn raw_pointer(&self, op: &Operand<'tcx>) -> Result<FfiOperand, String> {
        let non_null = matches!(op.ty(&self.body.local_decls, self.tcx).kind(),
            ty::Adt(def, _) if self.tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()));
        if !non_null {
            return self.operand(op);
        }
        let (local, mut projection) = self.operand_place(op)?;
        projection.push(Projection::Field(0));
        Ok(self.slot(local, projection))
    }
    fn operand_place(&self, op: &Operand<'tcx>) -> Result<(usize, Vec<Projection>), String> {
        match op {
            Operand::Copy(p) | Operand::Move(p) => self.place(*p),
            Operand::Constant(c) => match self.operand(op)? {
                o if o.is_local == 1 && o.projection.size == 0 => Ok((o.value as usize, vec![])),
                _ => self.fail(c.span, "closure argument"),
            },
            _ => self.fail(self.body.span, "closure argument"),
        }
    }
    // `NonZero::new` transmutes `T` to `Option<NonZero<T>>`: `None` for
    // zero, `Some` of the wrapped value otherwise.
    fn nonzero_new(
        &self,
        dst: Place<'tcx>,
        o: &Operand<'tcx>,
        to: Ty<'tcx>,
        span: rustc_span::Span,
    ) -> Result<Vec<Statement>, String> {
        let error = || self.fail::<()>(span, "NonZero::new").unwrap_err();
        let from = o.ty(&self.body.local_decls, self.tcx);
        let ty::Adt(_, args) = to.kind() else {
            return Err(error());
        };
        let fresh = |t| {
            self.temp(t, 0)
                .map(|t| self.slot(t, vec![]))
                .ok_or_else(error)
        };
        let aggregate = |dst, variant, operands: Box<[FfiOperand]>| {
            let statement = Statement {
                op: Op::Aggregate,
                dst,
                variant,
                operands: Slice::from_slice(&operands),
                ..Default::default()
            };
            self.arena.borrow_mut().operands.push(operands);
            statement
        };
        let mut value = self.operand(o)?;
        let mut statements = vec![];
        let mut from = from;
        // A thin pointer is `None` when null and `Some` of its address
        // otherwise, as the `usize` of that address is.
        if thin_pointer(self.tcx, from) {
            let address = fresh(self.tcx.types.usize)?;
            statements.push(Statement {
                op: Op::Cast,
                dst: address,
                lhs: value,
                ..Default::default()
            });
            value = address;
            from = self.tcx.types.usize;
        }
        // A `NonZero<T>` has a niche: its transmute to the option is `Some`.
        if from == args.type_at(0) {
            return Ok(vec![aggregate(self.local(dst)?, 1, Box::new([value]))]);
        }
        let Some(int) = scalar(from).filter(|_| from.is_integral()) else {
            return Err(error());
        };
        // `NonZero<T>` wraps `T` in single-field structs (`NonZeroU32Inner`).
        let env = ty::TypingEnv::fully_monomorphized();
        let mut layers = vec![];
        let mut layer = args.type_at(0);
        while layer != from {
            if let ty::Pat(base, _) = layer.kind() {
                layer = *base;
                continue;
            }
            let ty::Adt(def, field_args) = layer.kind() else {
                return Err(error());
            };
            let [field] = &def.non_enum_variant().fields.raw[..] else {
                return Err(error());
            };
            layers.push(layer);
            layer = self
                .tcx
                .try_normalize_erasing_regions(
                    env,
                    ty::Unnormalized::new(field.ty(self.tcx, field_args)),
                )
                .map_err(|_| error())?;
        }
        let mut inner = value;
        for layer in layers.into_iter().rev() {
            let wrapper = fresh(layer)?;
            statements.push(aggregate(wrapper, 0, Box::new([inner])));
            inner = wrapper;
        }
        let some = fresh(to)?;
        let none = fresh(to)?;
        let nonzero = fresh(self.tcx.types.bool)?;
        let condition: Box<[FfiOperand]> = Box::new([nonzero]);
        let select = Statement {
            op: Op::Select,
            dst: self.local(dst)?,
            lhs: some,
            rhs: none,
            operands: Slice::from_slice(&condition),
            ..Default::default()
        };
        self.arena.borrow_mut().operands.push(condition);
        statements.extend([
            aggregate(some, 1, Box::new([inner])),
            aggregate(none, 0, Box::default()),
            Statement {
                op: Op::Ne,
                dst: nonzero,
                lhs: value,
                rhs: FfiOperand {
                    ty: int,
                    ..Default::default()
                },
                ..Default::default()
            },
            select,
        ]);
        Ok(statements)
    }
    // The function being lowered was reached from std's `RwLock`.
    fn in_rwlock(&self) -> bool {
        self.retry_loop() == Some(RetryLoop::RwLock)
    }
    fn retry_loop(&self) -> Option<RetryLoop> {
        let ids = self.ids.borrow();
        let (instance, caller, _) = ids[self.index];
        retry_loop(self.tcx, &ids, instance, caller)
    }
    // An atomic intrinsic on `*args[0]` of type `T`: it reads the old value
    // into the destination, then stores the new one. Threads are rejected,
    // so every ordering acts as sequentially consistent.
    fn atomic(
        &self,
        name: &str,
        fn_args: ty::GenericArgsRef<'tcx>,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        destination: Place<'tcx>,
        span: rustc_span::Span,
    ) -> Result<Vec<Statement>, String> {
        let error = || self.fail::<()>(span, "atomic operation").unwrap_err();
        let element = fn_args.type_at(0);
        let ordered = name.ends_with("max") || name.ends_with("min");
        // Only loads, stores and swaps move an `AtomicPtr`'s pointer: the
        // others compare it by address or do arithmetic on it. `atomic_umax`
        // compares unsigned, `atomic_max` signed.
        let moves = matches!(name, "atomic_load" | "atomic_store" | "atomic_xchg");
        if !moves && thin_pointer(self.tcx, element) && self.in_rwlock() {
            return self.lock_state(name, args, destination, span);
        }
        if !(moves || element.is_integral())
            || ordered && name.starts_with("atomic_u") == element.is_signed()
        {
            return Err(error());
        }
        // The old value is written to the destination before the operands
        // are read, so they must not name it.
        if args
            .iter()
            .any(|a| a.node.place().is_some_and(|q| q.local == destination.local))
        {
            return Err(error());
        }
        let Some((pointer, values)) = args.split_first() else {
            return Err(error());
        };
        let value = |i: usize| {
            values
                .get(i)
                .ok_or_else(error)
                .and_then(|v| self.operand(&v.node))
        };
        let (id, mut projection) = self.operand_place(&pointer.node)?;
        projection.push(Projection::Deref);
        let target = self.slot(id, projection);
        let (dst_id, dst_projection) = self.place(destination)?;
        let dst = self.slot(dst_id, dst_projection.clone());
        let field = |i| {
            let mut projection = dst_projection.clone();
            projection.push(Projection::Field(i));
            self.slot(dst_id, projection)
        };
        let fresh = |t| {
            self.temp(t, 0)
                .map(|t| self.slot(t, vec![]))
                .ok_or_else(error)
        };
        let unit = FfiOperand::default();
        let assign = |op, dst, lhs, rhs| Statement {
            op,
            dst,
            lhs,
            rhs,
            ..Default::default()
        };
        let select = |condition: FfiOperand, lhs, rhs| {
            let operands: Box<[FfiOperand]> = Box::new([condition]);
            let statement = Statement {
                operands: Slice::from_slice(&operands),
                ..assign(Op::Select, target, lhs, rhs)
            };
            self.arena.borrow_mut().operands.push(operands);
            statement
        };
        let read = || assign(Op::Use, dst, target, unit);
        let update = |op| Ok(vec![read(), assign(op, target, dst, value(0)?)]);
        match name {
            "atomic_load" => Ok(vec![read()]),
            "atomic_store" => Ok(vec![assign(Op::Use, target, value(0)?, unit)]),
            "atomic_xchg" => Ok(vec![read(), assign(Op::Use, target, value(0)?, unit)]),
            "atomic_xadd" => update(Op::Add),
            "atomic_xsub" => update(Op::Sub),
            "atomic_and" => update(Op::BitAnd),
            "atomic_or" => update(Op::BitOr),
            "atomic_xor" => update(Op::BitXor),
            "atomic_nand" => {
                let and = fresh(element)?;
                Ok(vec![
                    read(),
                    assign(Op::BitAnd, and, dst, value(0)?),
                    assign(Op::Not, target, and, unit),
                ])
            }
            _ if ordered => {
                let keep = fresh(self.tcx.types.bool)?;
                let op = if name.ends_with("max") {
                    Op::Gt
                } else {
                    Op::Lt
                };
                Ok(vec![
                    read(),
                    assign(op, keep, dst, value(0)?),
                    select(keep, dst, value(0)?),
                ])
            }
            // The result is `(old, old == expected)`; a weak exchange may
            // also fail spuriously.
            "atomic_cxchg" | "atomic_cxchgweak" => {
                let (old, ok) = (field(0), field(1));
                let mut statements = vec![assign(Op::Use, old, target, unit)];
                if name == "atomic_cxchg" || self.in_rwlock() {
                    statements.push(assign(Op::Eq, ok, old, value(0)?));
                } else {
                    let (equal, spurious) =
                        (fresh(self.tcx.types.bool)?, fresh(self.tcx.types.bool)?);
                    statements.extend([
                        assign(Op::Eq, equal, old, value(0)?),
                        assign(
                            Op::Nondet,
                            spurious,
                            FfiOperand {
                                ty: Type::Boolean,
                                ..unit
                            },
                            unit,
                        ),
                        assign(Op::BitAnd, ok, equal, spurious),
                    ]);
                }
                statements.push(select(ok, value(1)?, old));
                Ok(statements)
            }
            _ => Err(error()),
        }
    }
    // The exchange of `*count`, just loaded into `expected`, for `new` in
    // `RetryLoop::Arc`, and whether the count was `expected`. Without threads it
    // is, which the caller asserts, so the result is a constant success that
    // ends the loop also when symex cannot fold the count.
    fn exchange_count(
        &self,
        [count, expected, new]: [&rustc_span::Spanned<Operand<'tcx>>; 3],
        destination: Place<'tcx>,
    ) -> Result<([Statement; 4], FfiOperand), String> {
        let span = count.span;
        let (id, mut projection) = self.operand_place(&count.node)?;
        projection.push(Projection::Deref);
        let count = self.slot(id, projection);
        let (id, projection) = self.place(destination)?;
        let field = |i| {
            let mut projection = projection.clone();
            projection.push(Projection::Field(i));
            self.slot(id, projection)
        };
        let unchanged = self
            .temp(self.tcx.types.bool, 0)
            .map(|t| self.slot(t, vec![]))
            .ok_or_else(|| self.fail::<()>(span, "atomic operation").unwrap_err())?;
        let assign = |op, dst, lhs, rhs| Statement {
            op,
            dst,
            lhs,
            rhs,
            ..Default::default()
        };
        let (expected, new) = (self.operand(&expected.node)?, self.operand(&new.node)?);
        let unit = FfiOperand::default();
        let success = FfiOperand::bits(Type::Boolean, 1);
        Ok((
            [
                assign(Op::Eq, unchanged, count, expected),
                assign(Op::Use, field(0), count, unit),
                assign(Op::Use, field(1), success, unit),
                assign(Op::Use, count, new, unit),
            ],
            unchanged,
        ))
    }
    // An atomic intrinsic on the state of macOS's `RwLock`, a pointer that holds
    // flags and a count of readers. With one thread no waiter queues, so it is
    // never the address of an object, and it is compared and changed as one.
    fn lock_state(
        &self,
        name: &str,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        destination: Place<'tcx>,
        span: rustc_span::Span,
    ) -> Result<Vec<Statement>, String> {
        let error = || self.fail::<()>(span, "atomic operation").unwrap_err();
        let usize = self.tcx.types.usize;
        let (id, mut projection) = self.operand_place(&args[0].node)?;
        projection.push(Projection::Deref);
        let state = self.slot(id, projection);
        let (dst_id, dst_projection) = self.place(destination)?;
        let field = |i| {
            let projection = [&dst_projection[..], &[Projection::Field(i)]].concat();
            self.slot(dst_id, projection)
        };
        let address = |pointer| self.build(usize, 0, Op::Cast, pointer).ok_or_else(error);
        let statement = |op, dst, lhs, rhs| Statement {
            op,
            dst,
            lhs,
            rhs,
            ..Default::default()
        };
        let unit = FfiOperand::default();
        let old = address(state)?;
        match (name, args) {
            ("atomic_or", [_, bits]) => {
                let next = self.build(usize, 0, Op::BitOr, old).ok_or_else(error)?;
                self.pending.borrow_mut().last_mut().unwrap().rhs = self.operand(&bits.node)?;
                let dst = self.slot(dst_id, dst_projection.clone());
                Ok(vec![
                    statement(Op::Use, dst, state, unit),
                    statement(Op::IntToPtr, state, next, unit),
                ])
            }
            ("atomic_cxchg" | "atomic_cxchgweak", [_, expected, new]) => {
                let expected = address(self.operand(&expected.node)?)?;
                let operands: Box<[FfiOperand]> = Box::new([field(1)]);
                let store = Statement {
                    operands: Slice::from_slice(&operands),
                    ..statement(Op::Select, state, self.operand(&new.node)?, field(0))
                };
                self.arena.borrow_mut().operands.push(operands);
                Ok(vec![
                    statement(Op::Use, field(0), state, unit),
                    statement(Op::Eq, field(1), old, expected),
                    store,
                ])
            }
            _ => Err(error()),
        }
    }
    // A call of `lock`, `try_lock` or `unlock` on macOS's `pthread_mutex_t`, whose
    // first word is 1 while it is locked and 0 otherwise. Returns whether it was
    // unlocked before.
    fn pthread_mutex(
        &self,
        method: &str,
        mutex: &Operand<'tcx>,
        span: rustc_span::Span,
    ) -> Result<FfiOperand, String> {
        let error = || self.fail::<()>(span, "call").unwrap_err();
        let (id, mut projection) = self.operand_place(mutex)?;
        let mut t = mutex.ty(&self.body.local_decls, self.tcx);
        while !t.is_integral() {
            let (step, next) = match t.kind() {
                ty::Adt(..) => (Projection::Field(0), components(self.tcx, t)[0]),
                _ => (Projection::Deref, t.builtin_deref(true).ok_or_else(error)?),
            };
            projection.push(step);
            t = next;
        }
        let word = self.slot(id, projection);
        let ty = scalar(t).ok_or_else(error)?;
        let unlocked = self
            .build(self.tcx.types.bool, 0, Op::Eq, word)
            .ok_or_else(error)?;
        let mut pending = self.pending.borrow_mut();
        pending.last_mut().unwrap().rhs = FfiOperand::bits(ty, 0);
        pending.push(Statement {
            dst: word,
            lhs: FfiOperand::bits(ty, u128::from(method != "unlock")),
            ..Default::default()
        });
        Ok(unlocked)
    }
    fn untuple(&self, op: &Operand<'tcx>) -> Result<Vec<FfiOperand>, String> {
        let ty::Tuple(fields) = op.ty(&self.body.local_decls, self.tcx).kind() else {
            return self.fail(self.body.span, "closure argument");
        };
        if fields.is_empty() {
            return Ok(vec![]);
        }
        let (id, projection) = self.operand_place(op)?;
        Ok((0..fields.len() as u32)
            .map(|i| {
                let mut p = projection.clone();
                p.push(Projection::Field(i));
                self.slot(id, p)
            })
            .collect())
    }
    // The index of a callee in the instance list, added on first use; a core
    // function is added once per crate call into core.
    fn function_index(
        &self,
        callee: ty::Instance<'tcx>,
        span: rustc_span::Span,
    ) -> Result<usize, String> {
        let callee = match callee.def {
            ty::InstanceKind::DropGlue(_, Some(t)) if has_model(self.tcx, t) => {
                ty::Instance::resolve_drop_in_place(self.tcx, modelled(self.tcx, t))
            }
            _ => callee,
        };
        // The wrapper behind a `fn` pointer belongs to the closure's crate.
        let owner = pointer_shim_closure(callee).unwrap_or(callee.def_id());
        let entry = (!owner.is_local()).then(|| self.entry.unwrap_or(span));
        let mut ids = self.ids.borrow_mut();
        let known = known_instance(self.tcx, &ids, (callee, self.index, entry));
        // A new instance of a function on its own call chain may instantiate
        // without bound, and rustc's collector only rejects that at codegen.
        // Finite chains (`Option<Option<T>>`'s `==`) are lowered up to
        // MAX_SAME_DEF_DEPTH instances of one definition on the chain.
        // Drop glue shims share a def, and rustc's drop check (E0320) rejects
        // a type whose drop glue nests ever deeper types.
        let drop_glue = matches!(callee.def, ty::InstanceKind::DropGlue(..));
        let mut caller = Some(self.index);
        let mut same_def = 0;
        while let (None, Some(i), false) = (known, caller, drop_glue) {
            // A dyn call and a method it dispatches to share a def.
            let virtual_call = |f: ty::Instance<'_>| matches!(f.def, ty::InstanceKind::Virtual(..));
            if ids[i].0.def_id() == callee.def_id()
                && !virtual_call(ids[i].0)
                && !virtual_call(callee)
            {
                same_def += 1;
                if same_def >= MAX_SAME_DEF_DEPTH {
                    return self.fail(span, "polymorphic recursion");
                }
            }
            caller = (i != 0).then(|| ids[i].1);
        }
        Ok(known.unwrap_or_else(|| {
            ids.push((callee, self.index, entry));
            ids.len() - 1
        }))
    }
    // The function a fn item coerced to a fn pointer designates.
    fn function_address(
        &self,
        op: &Operand<'tcx>,
        span: rustc_span::Span,
    ) -> Result<usize, String> {
        let env = ty::TypingEnv::fully_monomorphized();
        let ty::FnDef(id, args) = *op.ty(&self.body.local_decls, self.tcx).kind() else {
            return self.fail(span, "fn pointer");
        };
        match ty::Instance::resolve_for_fn_ptr(self.tcx, env, id, args) {
            Some(f) => self.instance_address(f, span),
            None => self.fail(span, "fn pointer"),
        }
    }
    fn type_index(&self, t: Ty<'tcx>, span: rustc_span::Span) -> Result<usize, String> {
        let index = self.types.borrow_mut().index(self.tcx, t);
        index.map_or_else(|| self.fail(span, "type"), Ok)
    }
    // The wrapper of a closure coerced to a fn pointer: rustc's
    // `ClosureOnceShim` instance, which `closure_pointer_shim` lowers.
    fn closure_address(&self, op: &Operand<'tcx>, span: rustc_span::Span) -> Result<usize, String> {
        let ty::Closure(id, args) = *op.ty(&self.body.local_decls, self.tcx).kind() else {
            return self.fail(span, "closure coerced to a fn pointer");
        };
        let shim = ty::Instance::resolve_closure(self.tcx, id, args, ty::ClosureKind::FnOnce);
        self.instance_address(shim, span)
    }
    fn instance_address(
        &self,
        f: ty::Instance<'tcx>,
        span: rustc_span::Span,
    ) -> Result<usize, String> {
        self.types.borrow_mut().fn_address |= self.body.source.def_id().is_local();
        if self.tcx.is_foreign_item(f.def_id()) {
            if self.tcx.fn_sig(f.def_id()).skip_binder().c_variadic() {
                return self.fail(span, "pointer to a variadic extern function");
            }
            // Its body is a direct call, which `extern_call` lowers.
            let shim = ty::InstanceKind::ReifyShim(f.def_id(), None);
            return self.function_index(ty::Instance { def: shim, ..f }, span);
        }
        if matches!(f.def, ty::InstanceKind::ClosureOnceShim { .. }) {
            let closure = f.args.type_at(0);
            return match *closure.kind() {
                ty::Closure(id, args)
                    if args.as_closure().upvar_tys().is_empty()
                        && lowerable(self.tcx, ty::InstanceKind::Item(id))
                        && self.types.borrow_mut().index(self.tcx, closure).is_some() =>
                {
                    self.function_index(f, span)
                }
                _ => self.fail(span, "closure coerced to a fn pointer"),
            };
        }
        if lowerable(self.tcx, f.def)
            && matches!(
                self.tcx.def_kind(f.def_id()),
                DefKind::Fn | DefKind::AssocFn | DefKind::Ctor(..)
            )
        {
            // The checks of a library's `unsafe fn` are made where it is
            // called by name; a call through a pointer has none.
            if self.entry.is_none()
                && !f.def_id().is_local()
                && self
                    .tcx
                    .fn_sig(f.def_id())
                    .skip_binder()
                    .safety()
                    .is_unsafe()
            {
                return self.fail(span, "fn pointer to an unsafe library function");
            }
            self.function_index(f, span)
        } else {
            self.fail(span, "fn pointer")
        }
    }
    // The pointer and arguments of a call through a fn pointer; rustc's shim
    // receives the pointer, or a reference to it, and the argument tuple.
    fn pointer_call(
        &self,
        func: &Operand<'tcx>,
        args: &[rustc_span::Spanned<Operand<'tcx>>],
        span: rustc_span::Span,
    ) -> Result<(FfiOperand, Vec<FfiOperand>), String> {
        if func.ty(&self.body.local_decls, self.tcx).is_fn_ptr() {
            let args = args.iter().map(|a| self.operand(&a.node));
            return Ok((self.operand(func)?, args.collect::<Result<_, _>>()?));
        }
        let [receiver, tuple] = args else {
            return self.fail(span, "call");
        };
        let (id, mut projection) = self.operand_place(&receiver.node)?;
        if receiver.node.ty(&self.body.local_decls, self.tcx).is_ref() {
            projection.push(Projection::Deref);
        }
        Ok((self.slot(id, projection), self.untuple(&tuple.node)?))
    }
    // An operand of `dyn` type, which only `move *p` of a fat pointer p is.
    // Whether a cast in a crate with `unsafe` code gives memory that holds a
    // `TypeId` another type, through which its hash could be read: rustc
    // derives the hash from the crate's name too, so no verdict on it holds in
    // general. Only `TypeId`'s `==` may compare the hashes.
    fn exposes_type_id(&self, kind: CastKind, from: Ty<'tcx>, to: Ty<'tcx>) -> bool {
        let retypes = matches!(
            kind,
            CastKind::Transmute | CastKind::PtrToPtr | CastKind::PointerExposeProvenance
        ) || (matches!(
            kind,
            CastKind::PointerCoercion(adjustment::PointerCoercion::Unsize, _)
        ) && reaches(self.tcx, to, |t| t.is_trait()) != Some(false));
        // core inlines `TypeId`'s `==` into its callers.
        let core_eq =
            self.entry.is_some() && is_type_id(self.tcx, from) && to == self.tcx.types.u128;
        self.crate_unsafe
            && retypes
            && from != to
            && (from.builtin_deref(true).is_none()
                || from.builtin_deref(true) != to.builtin_deref(true))
            && holds_type_id(self.tcx, from)
            && !core_eq
    }
    fn unsized_operand(&self, op: &Operand<'tcx>) -> bool {
        op.ty(&self.body.local_decls, self.tcx).is_trait()
    }
    // The fat pointer `p` of the by-value `dyn` operand `move *p`.
    fn unsized_pointer(&self, op: &Operand<'tcx>) -> Result<FfiOperand, String> {
        let (Operand::Copy(p) | Operand::Move(p)) = op else {
            return self.fail(self.body.span, "dyn operand");
        };
        match p.projection.split_last() {
            Some((ProjectionElem::Deref, rest)) => self.local(Place {
                local: p.local,
                projection: self.tcx.mk_place_elems(rest),
            }),
            _ => self.fail(self.body.span, "dyn operand"),
        }
    }
    // A fresh `&mut` to the closure an operand holds.
    fn borrow(&self, op: &Operand<'tcx>) -> Result<FfiOperand, String> {
        let t = op.ty(&self.body.local_decls, self.tcx);
        let (id, projection) = self.operand_place(op)?;
        let r = Ty::new_mut_ref(self.tcx, self.tcx.lifetimes.re_erased, t);
        self.build(r, 0, Op::Ref, self.slot(id, projection))
            .map_or_else(|| self.fail(self.body.span, "closure argument"), Ok)
    }
    fn expr(
        &self,
        dst: Place<'tcx>,
        rv: &Rvalue<'tcx>,
        span: rustc_span::Span,
    ) -> Result<Statement, String> {
        let mut s = Statement {
            dst: match self.zero_sized_pointee(dst).and_then(|t| self.temp(t, 0)) {
                Some(temp) => self.slot(temp, vec![]),
                None if dst.is_indirect() => {
                    self.destination(self.local(dst)?, dst.ty(self.body, self.tcx).ty)?
                }
                None => self.local(dst)?,
            },
            ..Default::default()
        };
        if let Rvalue::Cast(kind, o, to) = rv {
            if self.exposes_type_id(*kind, o.ty(&self.body.local_decls, self.tcx), *to) {
                return self.fail(span, "cast of memory that holds a TypeId");
            }
        }
        // A transmute is lowered by representation, which core's callers keep
        // valid; in the crate only a pointer's address, integers and types with
        // fewer values (checked), a float's bits, an array into its `MaybeUninit`
        // elements, a function pointer's address and back (checked) and the
        // identity are.
        if matches!(rv, Rvalue::Cast(CastKind::Transmute, o, to)
            if self.user_unsafe
                && !same_bytes(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to, true)
                && !union_transmute(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                && !float_bits(o.ty(&self.body.local_decls, self.tcx), *to)
                && !str_to_bytes(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                && maybe_uninit_array(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                    != Some(false)
                && *to.kind() != ty::Char
                && !(to.is_raw_ptr()
                    && wrapped(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to, false)
                        .is_some())
                && !(*to == self.tcx.types.usize
                    && thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx)))
                && !fn_to_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                && !(thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                    && to.is_fn_ptr())
                && o.ty(&self.body.local_decls, self.tcx) != *to)
        {
            return self.fail(span, "transmute in the crate");
        }
        if let Rvalue::Cast(CastKind::PtrToPtr | CastKind::Transmute, o, to) = rv {
            let from = o.ty(&self.body.local_decls, self.tcx);
            // alloc's own casts serve accesses of the allocation's type.
            if self.body.source.def_id().is_local()
                && matches!(from.kind(), ty::RawPtr(..))
                && matches!(to.kind(), ty::RawPtr(..))
            {
                self.check_retyping(from, *to, span)?;
            }
        }
        if let Rvalue::RawPtr(_, place) = rv {
            self.check_field_pointer(*place, span);
        }
        if let Rvalue::Cast(CastKind::PointerCoercion(..), o, _) = rv {
            self.check_pointer_methods(o.ty(&self.body.local_decls, self.tcx), span)?;
        }
        match rv {
            // The types differ only in lifetimes.
            Rvalue::Use(o) | Rvalue::Cast(CastKind::Subtype, o, _) => {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            Rvalue::Cast(
                CastKind::IntToInt
                | CastKind::IntToFloat
                | CastKind::FloatToInt
                | CastKind::FloatToFloat,
                o,
                _,
            ) => {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // Plain integer data of equal size (`to_le_bytes`, `from_be_bytes`,
            // `[u8; 4]` as a `u32`): the bytes are regrouped.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if plain_transmute(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to) =>
            {
                s.op = Op::Transmute;
                s.lhs = self.operand(o)?;
            }
            // `array::IntoIter::new` and `into_iter`: each element is wrapped
            // in, or taken out of, its `MaybeUninit`.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if maybe_uninit_array(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                    .is_some() =>
            {
                s.op = Op::MaybeUninitArray;
                s.lhs = self.operand(o)?;
                s.variant =
                    maybe_uninit_array(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                        .unwrap_or_default() as usize;
            }
            // A niche-tagged one-byte enum as a `u8`: core's slice ordering
            // transmutes a `ControlFlow<bool>`.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if niche_byte(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to).is_some() =>
            {
                let (untagged, base) =
                    niche_byte(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to).unwrap();
                s.op = Op::EnumBits;
                s.lhs = self.operand(o)?;
                s.rhs = FfiOperand::bits(Type::U8, base.into());
                s.variant = untagged;
            }
            // `ascii::Char::from_u8_unchecked`, which core calls after checking the
            // range (a crate cannot: `ascii_char` is not an allowed feature): the
            // discriminant is the value.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if !self.body.source.def_id().is_local()
                    && o.ty(&self.body.local_decls, self.tcx) == self.tcx.types.u8
                    && matches!(to.kind(), ty::Adt(def, _)
                        if self.tcx.def_path_str(def.did()) == "std::ascii::Char") =>
            {
                let (id, mut projection) = self.place(dst)?;
                projection.push(Projection::Field(0));
                s.dst = self.slot(id, projection);
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // core's char::from_u32 after its range check; the C++ side
            // asserts the result is a valid char.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if *to.kind() == ty::Char
                    && *o.ty(&self.body.local_decls, self.tcx).kind()
                        == ty::Uint(ty::UintTy::U32) =>
            {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // In the crate also to and from `bool`, `char` and enums without
            // fields: bits that are no value of the type are undefined behaviour.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if self.body.source.def_id().is_local()
                    && same_bytes(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to, true) =>
            {
                let Some(value) = self.build(*to, 0, Op::Transmute, self.operand(o)?) else {
                    return self.fail(span, "transmute in the crate");
                };
                self.push_validity(value.clone(), *to, false)?;
                s.op = Op::Use;
                s.lhs = value;
            }
            Rvalue::Cast(CastKind::Transmute, o, to)
                if self.body.source.def_id().is_local()
                    && union_transmute(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to) =>
            {
                let from = o.ty(&self.body.local_decls, self.tcx);
                let Some(value) = self.transmute_union(self.operand(o)?, from, *to) else {
                    return self.fail(span, "transmute in the crate");
                };
                self.push_validity(value, *to, false)?;
                s.op = Op::Use;
                s.lhs = value;
            }
            // `to_bits` and `from_bits`: a float and the unsigned integer of
            // its width.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if float_bits(o.ty(&self.body.local_decls, self.tcx), *to) =>
            {
                s.op = Op::FloatBits;
                s.lhs = self.operand(o)?;
            }
            // `<[T; N]>::each_ref` and `each_mut`: an array of thin raw
            // pointers as the references they were taken from. A transmute in the
            // crate may make an invalid reference.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if !self.body.source.def_id().is_local()
                    && pointer_array(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to) =>
            {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // `[T; N] == [U; N]` transmutes `&[U; N]` to `&[T; N]`, a copy
            // when T and U are the same type.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if o.ty(&self.body.local_decls, self.tcx) == *to =>
            {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // core's `str::as_bytes` and `from_utf8_unchecked`: both sides
            // share the representation of `&[u8]`.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if matches!(
                    (o.ty(&self.body.local_decls, self.tcx).kind(), to.kind()),
                    (ty::Ref(_, from, a), ty::Ref(_, to, b))
                        if a == b
                            && from.is_str() != to.is_str()
                            && [*from, *to].contains(&Ty::new_slice(self.tcx, self.tcx.types.u8))
                ) =>
            {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // The pointer inside is cast, the length kept.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if slice_to_uninit(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to) =>
            {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // `Context::from_waker` keeps a `&Waker` as a `&LocalWaker` as well: a
            // struct of the same fields, which only unstable methods read.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if !self.body.source.def_id().is_local()
                    && to.builtin_deref(true).is_some_and(|t| {
                        matches!(t.kind(), ty::Adt(def, _)
                            if self.tcx.def_path_str(def.did()) == "std::task::LocalWaker")
                    }) =>
            {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // `Box::new_uninit`: the allocator's `*mut u8` becomes the box's
            // pointer.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                    && boxed(self.tcx, *to).is_some() =>
            {
                let (id, mut projection) = self.place(dst)?;
                projection.extend(BOX_POINTER);
                s.dst = self.slot(id, projection);
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // `Box::assume_init`: the box keeps its pointer, retyped from
            // `MaybeUninit<T>` to `T`. So does the box that `downcast` of a
            // `dyn Error + Send` gives back, retyped from `dyn Error`.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if matches!(
                    (boxed(self.tcx, o.ty(&self.body.local_decls, self.tcx)), boxed(self.tcx, *to)),
                    (Some(from), Some(to))
                        if maybe_uninit(self.tcx, from)
                            && matches!(from.kind(), ty::Adt(_, args) if args.type_at(0) == to)
                            || from.is_trait() && to.is_trait() && same_vtable(self.tcx, from, to)
                ) =>
            {
                let (id, mut projection) = self.place(dst)?;
                projection.extend(BOX_POINTER);
                s.dst = self.slot(id, projection);
                let (id, mut projection) = self.operand_place(o)?;
                projection.extend(BOX_POINTER);
                s.lhs = self.slot(id, projection);
                s.op = Op::Cast;
            }
            // `Vec::into_iter` retypes the buffer's `NonNull<u8>` to `NonNull<T>`:
            // the pointer inside is cast.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if {
                    let from = o.ty(&self.body.local_decls, self.tcx);
                    let nonnull = |t: Ty<'tcx>| {
                        matches!(t.kind(), ty::Adt(def, _)
                            if self.tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))
                            && thin_pointee(self.tcx, t).is_some()
                    };
                    nonnull(from) && nonnull(*to)
                } =>
            {
                s.op = Op::Cast;
                let (id, mut projection) = self.place(dst)?;
                projection.push(Projection::Field(0));
                s.dst = self.slot(id, projection);
                let (id, mut projection) = self.operand_place(o)?;
                projection.push(Projection::Field(0));
                s.lhs = self.slot(id, projection);
            }
            // `Atomic::new` and `into_inner` transmute between a value and the
            // single-field structs wrapping it (`AtomicBool` stores a `u8`), a
            // `Box` dereference reads the raw pointer inside its `NonNull`.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if wrapped(self.tcx, *to, o.ty(&self.body.local_decls, self.tcx), true)
                    .or_else(|| {
                        wrapped(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to, false)
                    })
                    .is_some() =>
            {
                let from = o.ty(&self.body.local_decls, self.tcx);
                s.op = if from.is_bool()
                    || thin_pointer(self.tcx, from)
                    || thin_pointer(self.tcx, *to)
                {
                    Op::Cast
                } else {
                    Op::Use
                };
                if let Some(depth) = wrapped(self.tcx, *to, from, true) {
                    let (id, mut projection) = self.place(dst)?;
                    projection.extend(std::iter::repeat_n(Projection::Field(0), depth));
                    s.dst = self.slot(id, projection);
                    s.lhs = self.operand(o)?;
                } else {
                    let depth = wrapped(self.tcx, from, *to, false).unwrap_or_default();
                    let (id, mut projection) = self.operand_place(o)?;
                    projection.extend(std::iter::repeat_n(Projection::Field(0), depth));
                    s.lhs = self.slot(id, projection);
                }
            }
            // `Layout::align`: an `Alignment` is a fieldless enum whose
            // discriminants are the alignments themselves.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if *to == self.tcx.types.usize
                    && matches!(o.ty(&self.body.local_decls, self.tcx).kind(),
                        ty::Adt(def, _) if self.tcx.item_name(def.did()).as_str() == "Alignment") =>
            {
                let (id, mut projection) = self.operand_place(o)?;
                projection.extend([Projection::Field(0), Projection::Field(0)]);
                s.op = Op::Use;
                s.lhs = self.slot(id, projection);
            }
            // `Alignment::new_unchecked`, after its precondition check that
            // the value is a power of two: the discriminant is the value.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if o.ty(&self.body.local_decls, self.tcx) == self.tcx.types.usize
                    && matches!(to.kind(),
                        ty::Adt(def, _) if self.tcx.item_name(def.did()).as_str() == "Alignment") =>
            {
                let (id, mut projection) = self.place(dst)?;
                projection.extend([Projection::Field(0), Projection::Field(0)]);
                s.dst = self.slot(id, projection);
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // `NonNull::dangling` and `Layout::dangling_ptr` inlined: an
            // `Alignment` transmuted to a `NonNull` or a thin raw pointer.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if matches!(o.ty(&self.body.local_decls, self.tcx).kind(),
                    ty::Adt(def, _) if self.tcx.item_name(def.did()).as_str() == "Alignment")
                    && (thin_pointer(self.tcx, *to)
                        || matches!(to.kind(), ty::Adt(def, _)
                            if self.tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))) =>
            {
                let (id, mut projection) = self.place(dst)?;
                if !to.is_raw_ptr() {
                    projection.push(Projection::Field(0));
                }
                s.dst = self.slot(id, projection);
                s.op = Op::Dangling;
                s.lhs = self.operand(o)?;
            }
            // `NonNull::without_provenance` inlined in `io::Error`, which encodes an
            // `ErrorKind` or an `errno` in the address and never reads through it.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if io_item(self.tcx, self.body.source.def_id())
                    && matches!(to.kind(), ty::Adt(def, _)
                        if self.tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))
                    && let Some(depth) = wrapped(
                        self.tcx,
                        o.ty(&self.body.local_decls, self.tcx),
                        self.tcx.types.usize,
                        false,
                    ) =>
            {
                let (id, mut address) = self.operand_place(o)?;
                address.extend(std::iter::repeat_n(Projection::Field(0), depth));
                s.lhs = self.slot(id, address);
                let (id, mut pointer) = self.place(dst)?;
                pointer.push(Projection::Field(0));
                s.dst = self.slot(id, pointer);
                s.op = Op::IntToPtr;
            }
            // `NonNull::from_ref` after erasing the pointee: a thin raw
            // pointer becomes the `NonNull`'s own pointer field, cast to
            // the field's type.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if (thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                    || matches!(o.ty(&self.body.local_decls, self.tcx).kind(),
                        ty::Ref(_, pointee, _) if pointee.is_array()))
                    && matches!(to.kind(), ty::Adt(def, args)
                        if self.tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did())
                            && thin_pointer(self.tcx,
                                Ty::new_ptr(self.tcx, args.type_at(0), ty::Mutability::Not))) =>
            {
                let (id, mut projection) = self.place(dst)?;
                projection.push(Projection::Field(0));
                s.dst = self.slot(id, projection);
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // `str::as_ptr` and `is_null`: a raw slice or `dyn` pointer's address.
            Rvalue::Cast(CastKind::PtrToPtr, o, to)
                if matches!(
                    o.ty(&self.body.local_decls, self.tcx).kind(),
                    ty::RawPtr(inner, _) if inner.is_slice()
                        || inner.is_str()
                        || inner.is_trait()
                        || dyn_tail(self.tcx, *inner).is_some()
                        // The crate may read the fields at rustc's offsets.
                        || slice_tail(self.tcx, *inner).is_some()
                            && (!self.body.source.def_id().is_local()
                                || slice_as_struct(self.tcx,
                                    Ty::new_slice(self.tcx, self.tcx.types.u8), *inner))
                ) && thin_pointer(self.tcx, *to) =>
            {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // `*const [u8]` as `*const CStr`, `*const [i8]` or `*const str`
            // (core's `from_utf8_unchecked_mut`): a slice newtype and `str`
            // have the slice's layout, so the pointer keeps its address and
            // length. So does `*const [u8]` as a struct that ends in a slice.
            Rvalue::Cast(CastKind::PtrToPtr, o, to)
                if matches!(
                    (o.ty(&self.body.local_decls, self.tcx).kind(), to.kind()),
                    (ty::RawPtr(from, _), ty::RawPtr(to, _))
                        if (from.is_slice() || from.is_str() || slice_newtype(self.tcx, *from).is_some())
                            && (to.is_slice() || to.is_str() || slice_newtype(self.tcx, *to).is_some())
                            || slice_as_struct(self.tcx, *from, *to)
                ) =>
            {
                s.op = Op::Cast;
                s.lhs = self.operand(o)?;
            }
            // The casts of alloc and core between these pointers and `NonNull`s, which
            // rustc's inlining turns into a `transmute`: the length is kept.
            Rvalue::Cast(CastKind::PtrToPtr | CastKind::Transmute, o, to)
                if !self.body.source.def_id().is_local()
                    && alloc_slice_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                    && alloc_slice_pointer(self.tcx, *to) =>
            {
                let (id, mut projection) = self.place(dst)?;
                if !to.is_raw_ptr() {
                    projection.push(Projection::Field(0));
                }
                s.dst = self.slot(id, projection);
                s.op = Op::Cast;
                s.lhs = self.raw_pointer(o)?;
            }
            // `UnsafeCell::get` of a cell with a `dyn` value: the pointer to a
            // single-field struct as the pointer, or the `NonNull`, to that
            // field.
            Rvalue::Cast(CastKind::PtrToPtr | CastKind::Transmute, o, to)
                if dyn_field_depth(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to)
                    .is_some() =>
            {
                let from = o.ty(&self.body.local_decls, self.tcx);
                let depth = dyn_field_depth(self.tcx, from, *to).unwrap_or_default();
                let (id, mut projection) = self.operand_place(o)?;
                projection.push(Projection::Deref);
                projection.extend(std::iter::repeat_n(Projection::Field(0), depth));
                s.op = Op::Ref;
                s.lhs = self.slot(id, projection);
                if to.is_adt() {
                    let (id, mut projection) = self.place(dst)?;
                    projection.push(Projection::Field(0));
                    s.dst = self.slot(id, projection);
                }
            }
            // `*const dyn T` as `*mut dyn T`, or `*mut S<[T]>` as `*const S<[T]>`
            // (and the identity cast after an unsize coercion), keeps the pointer
            // and its metadata.
            Rvalue::Cast(CastKind::PtrToPtr, o, to)
                if matches!(
                    (o.ty(&self.body.local_decls, self.tcx).kind(), to.kind()),
                    (ty::RawPtr(from, _), ty::RawPtr(to, _)) if from == to
                        && (from.is_trait() || unsized_tail(self.tcx, *from).is_some())
                ) =>
            {
                s.op = Op::Use;
                s.lhs = self.operand(o)?;
            }
            // Thin raw pointers to and from each other, and to their address
            // (a `Box` dereference's null and alignment checks). The address may
            // also be a `NonNull`'s: `vec::IntoIter` counts elements of size zero
            // by the distance of two.
            Rvalue::Cast(
                kind @ (CastKind::PtrToPtr
                | CastKind::Transmute
                | CastKind::PointerExposeProvenance),
                o,
                to,
            ) if (thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                && thin_pointer(self.tcx, *to))
                || (*kind != CastKind::PtrToPtr
                    && *to == self.tcx.types.usize
                    && thin_pointee(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                        .is_some()) =>
            {
                if *kind == CastKind::PointerExposeProvenance {
                    self.expose(span);
                }
                s.op = if slice_iter_length(self.tcx, self.body, o) {
                    Op::IntToPtr
                } else {
                    Op::Cast
                };
                s.lhs = self.raw_pointer(o)?;
            }
            Rvalue::Cast(
                CastKind::FnPtrToPtr | CastKind::PointerExposeProvenance | CastKind::Transmute,
                o,
                to,
            ) if fn_to_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx), *to) => {
                self.expose(span);
                s.op = Op::FnToPointer;
                s.lhs = self.operand(o)?;
            }
            Rvalue::Cast(CastKind::Transmute, o, to)
                if thin_pointer(self.tcx, o.ty(&self.body.local_decls, self.tcx))
                    && to.is_fn_ptr() =>
            {
                s.op = Op::PointerToFn;
                s.lhs = self.operand(o)?;
            }
            // `ptr::without_provenance` inlined in core's slice iterators, which
            // hold the number of elements of size zero left in a pointer. Called
            // from the crate it is rejected: a read through a pointer without
            // provenance is undefined behaviour, which is not checked.
            Rvalue::Cast(CastKind::Transmute, o, to)
                if !self.body.source.def_id().is_local()
                    && !self
                        .tcx
                        .item_name(self.tcx.typeck_root_def_id(self.body.source.def_id()))
                        .as_str()
                        .starts_with("without_provenance")
                    && o.ty(&self.body.local_decls, self.tcx) == self.tcx.types.usize
                    && thin_pointer(self.tcx, *to)
                    && zst_pointee(self.tcx, *to) =>
            {
                s.op = Op::IntToPtr;
                s.lhs = self.operand(o)?;
            }
            // `usize as *const T`: the address is the integer, and an address
            // that is no live object's fails the dereference's validity check.
            // `ptr::without_provenance` makes one by a transmute; macOS's `RwLock`
            // keeps its state in it.
            Rvalue::Cast(
                kind @ (CastKind::PointerWithExposedProvenance | CastKind::Transmute),
                o,
                to,
            ) if (*kind != CastKind::Transmute || self.in_rwlock())
                && thin_pointer(self.tcx, *to)
                && o.ty(&self.body.local_decls, self.tcx) == self.tcx.types.usize =>
            {
                if !matches!(to.kind(), ty::RawPtr(t, _) if t.is_unit()) {
                    self.fn_address_read(span);
                    let exposed = *kind == CastKind::PointerWithExposedProvenance;
                    if let (true, Some(t)) = (exposed, pointee(*to)) {
                        self.types.borrow_mut().pointers_change = true;
                        self.vtable_cast(None, t, span);
                    }
                }
                s.op = Op::IntToPtr;
                s.lhs = self.operand(o)?;
            }
            // A coercion to a slice, to `dyn Trait`, or to a struct that ends in one
            // of them, of a reference, a raw pointer, or the pointer a `Box`, `Rc`,
            // `Arc` or `Weak` holds. The tag of the concrete type selects the
            // methods a dyn call runs; an upcast replaces it. A slice tail's
            // metadata is the length of the array it was.
            Rvalue::Cast(
                CastKind::PointerCoercion(adjustment::PointerCoercion::Unsize, _),
                o,
                to,
            ) => {
                let from = o.ty(&self.body.local_decls, self.tcx);
                let Some((path, source, target)) = coerced_pointer(self.tcx, from, *to) else {
                    return self.fail(span, "unsize coercion");
                };
                // Joining `if` and `match` arms coerces between equal types.
                if source == target {
                    s.op = Op::Use;
                    s.lhs = self.operand(o)?;
                    return Ok(s);
                }
                let env = ty::TypingEnv::fully_monomorphized();
                let (concrete, object) = self
                    .tcx
                    .struct_lockstep_tails_for_codegen(source, target, env);
                let upcast = concrete.is_trait() && object.is_trait();
                let length = match (concrete.kind(), object.kind()) {
                    (ty::Array(a, n), ty::Slice(b)) if a == b => n.try_to_target_usize(self.tcx),
                    _ => None,
                };
                let mut types = self.types.borrow_mut();
                if (!object.is_trait() && length.is_none())
                    || !(upcast || concrete.is_sized(self.tcx, env))
                    || (!upcast && forwards_dyn(concrete, object))
                    || types.index(self.tcx, source).is_none()
                    || types.index(self.tcx, target).is_none()
                {
                    drop(types);
                    return self.fail(span, "unsize coercion");
                }
                if upcast && !types.dyn_upcasts.contains(&(concrete, object)) {
                    types.dyn_upcasts.push((concrete, object));
                }
                drop(types);
                if path.is_empty() {
                    s.lhs = self.operand(o)?;
                } else {
                    let pointer = |(id, mut projection): (usize, Vec<Projection>)| {
                        projection.extend(path.iter().copied());
                        self.slot(id, projection)
                    };
                    s.dst = pointer(self.place(dst)?);
                    s.lhs = pointer(self.operand_place(o)?);
                }
                // A struct around only a slice is represented as that slice.
                if slice_newtype(self.tcx, target).is_some() {
                    let (id, mut projection) = self.operand_place(o)?;
                    projection.extend(path);
                    projection.extend([Projection::Deref, Projection::Field(0)]);
                    let array = Ty::new_imm_ref(self.tcx, self.tcx.lifetimes.re_erased, concrete);
                    let array = self.build(array, 0, Op::Ref, self.slot(id, projection));
                    s.lhs = array.map_or_else(|| self.fail(span, "unsize coercion"), Ok)?;
                }
                s.op = if upcast {
                    Op::DynUpcast
                } else if target.is_trait()
                    || target.is_slice()
                    || slice_newtype(self.tcx, target).is_some()
                {
                    Op::Unsize
                } else {
                    Op::UnsizeTailStruct
                };
                if !upcast && !target.is_slice() {
                    s.rhs = match length {
                        Some(length) => FfiOperand::bits(Type::U64, length.into()),
                        None => self.dyn_tag(object, concrete),
                    };
                }
            }
            Rvalue::Cast(
                CastKind::PointerCoercion(adjustment::PointerCoercion::ReifyFnPointer(_), _),
                o,
                to,
            ) => {
                s.op = Op::FunctionAddress;
                s.variant = self.function_address(o, span)?;
                s.overflow = self.type_index(*to, span)?;
            }
            Rvalue::Cast(
                CastKind::PointerCoercion(adjustment::PointerCoercion::ClosureFnPointer(_), _),
                o,
                to,
            ) => {
                s.op = Op::FunctionAddress;
                s.variant = self.closure_address(o, span)?;
                s.overflow = self.type_index(*to, span)?;
            }
            // Rust does not specify whether two fn pointers to the same
            // function compare equal, nor whether distinct ones differ.
            Rvalue::BinaryOp(_, pair)
                if pair.0.ty(&self.body.local_decls, self.tcx).is_fn_ptr() =>
            {
                return self.fail(span, "fn pointer comparison");
            }
            // `intrinsics::offset` by a `usize` or `isize`, in core's range
            // indexing after its bounds checks and in slice iterators.
            Rvalue::BinaryOp(BinOp::Offset, pair)
                if thin_pointer(self.tcx, pair.0.ty(&self.body.local_decls, self.tcx))
                    && [self.tcx.types.usize, self.tcx.types.isize]
                        .contains(&pair.1.ty(&self.body.local_decls, self.tcx)) =>
            {
                s.lhs = self.operand(&pair.0)?;
                if zst_pointee(self.tcx, pair.0.ty(&self.body.local_decls, self.tcx)) {
                    s.op = Op::Use;
                } else {
                    s.op = Op::Offset;
                    // In-bounds arithmetic: the C++ side asserts its safety
                    // condition. `arith_offset` has variant 0 or 2.
                    s.variant = 1;
                    s.rhs = self.operand(&pair.1)?;
                }
            }
            // Rust compares raw pointers by address, for a thin one the address
            // ESBMC's memory model gives it. A wide one also compares its
            // metadata.
            Rvalue::BinaryOp(op, pair)
                if pair.0.ty(&self.body.local_decls, self.tcx).is_raw_ptr()
                    && !(thin_pointer(self.tcx, pair.0.ty(&self.body.local_decls, self.tcx))
                        && matches!(
                            op,
                            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
                        )) =>
            {
                return self.fail(span, "raw pointer operation");
            }
            // The metadata of a thin pointer or reference is `()`.
            Rvalue::UnaryOp(UnOp::PtrMetadata, o)
                if o.ty(&self.body.local_decls, self.tcx)
                    .builtin_deref(true)
                    .is_some_and(|pointee| {
                        pointee.is_sized(self.tcx, ty::TypingEnv::fully_monomorphized())
                    }) =>
            {
                s.op = Op::Use;
            }
            Rvalue::UnaryOp(UnOp::PtrMetadata, o) => {
                s.op = Op::Length;
                s.lhs = self.operand(o)?;
            }
            // `&raw const *self` in `UnsafeCell::get`, and `str::as_ptr`.
            Rvalue::RawPtr(_, p) => {
                s.op = Op::Ref;
                s.lhs = self.local(*p)?;
            }
            Rvalue::BinaryOp(op, pair) => {
                s.op = match op {
                    BinOp::Add => Op::Add,
                    BinOp::Sub => Op::Sub,
                    BinOp::Mul => Op::Mul,
                    BinOp::AddUnchecked => Op::UncheckedAdd,
                    BinOp::SubUnchecked => Op::UncheckedSub,
                    BinOp::MulUnchecked => Op::UncheckedMul,
                    BinOp::ShlUnchecked => Op::UncheckedShl,
                    BinOp::ShrUnchecked => Op::UncheckedShr,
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
                    BinOp::Cmp => Op::Cmp,
                    _ => return self.fail(span, "binary operation"),
                };
                s.lhs = self.operand(&pair.0)?;
                s.rhs = self.operand(&pair.1)?;
                // ESBMC's layout never puts one object right after another,
                // and merges no constants, so pointers compare only after an
                // assertion that they are into one object or, for `==` and
                // `!=` in the crate, that their addresses differ in any
                // layout.
                let pointer = pair.0.ty(&self.body.local_decls, self.tcx);
                if pointer.is_raw_ptr() && *op == BinOp::Eq && self.cell_swap() {
                    s.op = Op::SameAddress;
                } else if pointer.is_raw_ptr() {
                    let usize = self.tcx.types.usize;
                    let variant = match op {
                        BinOp::Eq | BinOp::Ne if btree_node_pointer(self.tcx, pointer) => 3,
                        BinOp::Eq | BinOp::Ne if self.identity() => 2,
                        _ => 1,
                    };
                    let failed = || self.fail::<()>(span, "raw pointer operation").unwrap_err();
                    self.build(usize, 0, Op::OffsetFrom, s.lhs)
                        .ok_or_else(failed)?;
                    {
                        let mut pending = self.pending.borrow_mut();
                        let distance = pending.last_mut().unwrap();
                        distance.rhs = s.rhs;
                        distance.variant = variant;
                    }
                    if variant == 1 {
                        s.lhs = self.build(usize, 0, Op::Cast, s.lhs).ok_or_else(failed)?;
                        s.rhs = self.build(usize, 0, Op::Cast, s.rhs).ok_or_else(failed)?;
                    } else {
                        // Symex folds this for two objects, not two addresses.
                        s.op = Op::SameAddress;
                        s.variant = usize::from(matches!(op, BinOp::Ne));
                    }
                }
            }
            // A borrow of a `()` field points at a fresh `()`.
            Rvalue::Ref(_, _, p) => {
                let t = p.ty(&self.body.local_decls, self.tcx).ty;
                if p.is_indirect() && no_value(self.tcx, t).is_some() {
                    self.push_validity(self.local(*p)?, t, false)?;
                }
                s.op = Op::Ref;
                s.lhs = if self.unit_union_field(*p) {
                    let unit = FfiOperand {
                        ty: Type::Unit,
                        ..Default::default()
                    };
                    match self.build(self.tcx.types.unit, 0, Op::Use, unit) {
                        Some(temp) => temp,
                        None => return self.fail(span, "unit field of a union"),
                    }
                } else {
                    self.local(*p)?
                };
            }
            Rvalue::ThreadLocalRef(id) => {
                let declared = self.tcx.type_of(*id).instantiate_identity();
                if drops_at_thread_exit(self.tcx, declared.skip_normalization()) {
                    return self.fail(
                        span.source_callsite(),
                        "thread-local of a type with drop glue",
                    );
                }
                let object = self.types.borrow().statics.get(id).copied();
                s.op = Op::Ref;
                s.lhs = match object.and_then(|object| self.static_object(*id, object)) {
                    Some(global) => global,
                    None => return self.fail(span, "thread-local static"),
                };
            }
            // `()` is a unit scalar, not a tuple.
            Rvalue::Aggregate(kind, fields)
                if matches!(**kind, AggregateKind::Tuple) && fields.is_empty() =>
            {
                s.op = Op::Use;
            }
            // A new coroutine: its saved locals are not initialised.
            Rvalue::Aggregate(kind, fields) if matches!(**kind, AggregateKind::Coroutine(..)) => {
                for (i, field) in fields.iter().enumerate() {
                    let (id, mut projection) = self.place(dst)?;
                    projection.push(Projection::Field(1 + i as u32));
                    let capture = Statement {
                        dst: self.slot(id, projection),
                        lhs: self.operand(field)?,
                        ..Default::default()
                    };
                    self.pending.borrow_mut().push(capture);
                }
                s.dst = self.coroutine_state(dst)?;
                s.lhs = FfiOperand::bits(Type::U32, 0);
            }
            Rvalue::Aggregate(kind, fields)
                if matches!(**kind, AggregateKind::Adt(..))
                    && lazy_data(self.tcx, dst.ty(self.body, self.tcx).ty) =>
            {
                let AggregateKind::Adt(_, _, _, _, Some(written)) = **kind else {
                    return self.fail(span, "aggregate");
                };
                let (id, projection) = self.place(dst)?;
                let field = |i| [projection.clone(), vec![Projection::Field(i)]].concat();
                self.push_unwritten(id, field(1 - written.as_u32()));
                s.dst = self.slot(id, field(written.as_u32()));
                s.lhs = self.operand(&fields[rustc_abi::FieldIdx::ZERO])?;
            }
            Rvalue::Aggregate(..)
                if !self.crate_unsafe
                    && maybe_uninit(self.tcx, dst.ty(self.body, self.tcx).ty)
                    && is_std_item(
                        self.tcx,
                        self.body.source.def_id(),
                        "std::sync::OnceLock::<T>::new",
                    ) =>
            {
                s.op = Op::Zero;
            }
            Rvalue::Aggregate(kind, fields) => {
                s.op = Op::Aggregate;
                match **kind {
                    AggregateKind::Tuple | AggregateKind::Array(_) | AggregateKind::Closure(..) => {
                    }
                    // `intrinsics::aggregate_raw_ptr`: a raw pointer to a slice, or
                    // to an `RcInner<[T]>`, from its data pointer and length, or to a
                    // `dyn` from its data pointer and tag.
                    AggregateKind::RawPtr(pointee, _)
                        if pointee.is_trait() || alloc_slice(self.tcx, pointee) => {}
                    // A thin raw pointer from a data pointer and `()`
                    // (`with_metadata_of`, `byte_add`).
                    AggregateKind::RawPtr(pointee, _)
                        if pointee.is_sized(self.tcx, ty::TypingEnv::fully_monomorphized()) => {}
                    // A user type annotation only constrains borrowck.
                    AggregateKind::Adt(def, variant, _, _, None)
                        if !self.tcx.adt_def(def).is_union() =>
                    {
                        s.variant = variant.as_usize()
                    }
                    // A union value: the one field written.
                    AggregateKind::Adt(def, _, _, _, Some(field))
                        if self.tcx.adt_def(def).is_union() =>
                    {
                        s.op = Op::UnionAggregate;
                        s.variant = field.as_usize()
                    }
                    _ => return self.fail(span, "aggregate"),
                }
                let operands: Box<[FfiOperand]> = fields
                    .iter()
                    .map(|f| self.operand(f))
                    .collect::<Result<Vec<_>, _>>()?
                    .into();
                s.operands = Slice::from_slice(&operands);
                self.arena.borrow_mut().operands.push(operands);
            }
            Rvalue::Repeat(o, _) => {
                s.op = Op::Repeat;
                s.lhs = self.operand(o)?;
            }
            // A type laid out as a single variant (`Option<Infallible>`) has
            // that variant's discriminant without reading the value, which
            // core's `?` on an `Option` reads uninitialised.
            Rvalue::Discriminant(p) if p.ty(&self.body.local_decls, self.tcx).ty.is_coroutine() => {
                s.lhs = self.coroutine_state(*p)?;
            }
            Rvalue::Discriminant(p) => {
                let t = p.ty(&self.body.local_decls, self.tcx).ty;
                let env = ty::TypingEnv::fully_monomorphized();
                let single = match self.tcx.layout_of(env.as_query_input(t)) {
                    Ok(layout) => match layout.variants {
                        rustc_abi::Variants::Single { index } => {
                            t.discriminant_for_variant(self.tcx, index)
                        }
                        _ => None,
                    },
                    Err(_) => None,
                };
                match single.and_then(|d| Some((scalar(d.ty)?, d.val))) {
                    Some((ty, value)) => {
                        s.op = Op::Use;
                        s.lhs = FfiOperand::bits(ty, value);
                    }
                    None => {
                        self.check_validity(*p, true)?;
                        s.op = Op::Discriminant;
                        s.lhs = self.local(*p)?;
                    }
                }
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
// `<[T] as PartialEq>::eq` on scalar elements, called through the trait or,
// inside core, through the impl, and `<str as PartialEq>::eq`, whose body
// inlines the one on `[u8]`; the C++ side compares element by element, as
// core's body does through raw pointers. `==` on arrays of integers, `bool`
// or `char` calls the `raw_eq` intrinsic on references to them, whose bytes
// are equal exactly when the elements are.
fn scalar_slice_eq<'tcx>(tcx: TyCtxt<'tcx>, id: DefId, args: ty::GenericArgsRef<'tcx>) -> bool {
    if tcx
        .intrinsic(id)
        .is_some_and(|i| i.name.as_str() == "raw_eq")
    {
        return matches!(args.type_at(0).kind(), ty::Array(e, _)
            if scalar(*e).is_some() && (e.is_integral() || e.is_bool() || e.is_char()));
    }
    let method = tcx.trait_item_of(id).unwrap_or(id);
    let is_eq = tcx
        .trait_of_assoc(method)
        .is_some_and(|t| tcx.is_lang_item(t, LangItem::PartialEq))
        && tcx.item_name(method).as_str() == "eq";
    let element = |t: Ty<'tcx>| match t.kind() {
        ty::Ref(_, pointee, _) => match pointee.kind() {
            ty::Slice(e) if scalar(*e).is_some() => Some(*e),
            ty::Str => Some(tcx.types.u8),
            _ => None,
        },
        _ => None,
    };
    let sig = tcx.fn_sig(id).instantiate(tcx, args).skip_binder();
    is_eq && matches!(sig.inputs(), &[a, b] if element(a).is_some() && element(a) == element(b))
}
type Program = (Vec<Function>, Vec<TypeInfo>);
fn lower_program(tcx: TyCtxt<'_>, entry: DefId) -> Result<Program, String> {
    let mut types = Types::default();
    let program = lower_functions(tcx, entry, &mut types);
    let Some(missed) = types.missed_static else {
        return program;
    };
    // The entry function is lowered first and initialises the statics, so start again.
    let mut types = Types {
        library_static: Some(missed),
        // Their warnings are out.
        extern_calls: types.extern_calls,
        ..Default::default()
    };
    lower_functions(tcx, entry, &mut types)
}
// Lowers the entry point and every function instance reachable from it that
// is crate-local or a core function with exported MIR; the entry point comes
// first. A generic function is lowered once per instantiation, from its MIR
// with the instance's arguments substituted. Each instance records the index
// of the function that first called it and, for a core function, the crate's
// call that entered core: a core function is lowered once per such call, whose
// line every location in its body reports.
// A dyn call's dispatcher can only be built once every coercion to its trait
// is known, so dispatchers are rebuilt until no function or coercion is new.
fn lower_functions<'tcx>(
    tcx: TyCtxt<'tcx>,
    entry: DefId,
    types: &mut Types<'tcx>,
) -> Result<Program, String> {
    let mut ids = vec![(ty::Instance::mono(tcx, entry), 0, None)];
    let mut functions: Vec<Option<Function>> = Vec::new();
    let mut dispatched = None;
    let mut rounds = 0;
    loop {
        while functions.len() < ids.len() {
            let index = functions.len();
            if dispatched_by_tag(tcx, ids[index].0) {
                functions.push(None);
                continue;
            }
            let lowered = if pointer_shim_closure(ids[index].0).is_some() {
                closure_pointer_shim(tcx, index, &mut ids, types)
            } else {
                lower(tcx, index, &mut ids, types)
            };
            let function = lowered.map_err(|e| match ids[index].2 {
                Some(call) => format!(
                    "{e} in {} code called at {}",
                    tcx.crate_name(ids[index].0.def_id().krate),
                    tcx.sess
                        .source_map()
                        .span_to_diagnostic_string(call.source_callsite())
                ),
                None => e,
            })?;
            functions.push(Some(function));
        }
        types.close_upcasts(tcx);
        let state = (ids.len(), types.coercions());
        if dispatched == Some(state) {
            break;
        }
        dispatched = Some(state);
        // A coercion inside a generic impl can produce ever deeper types,
        // which rustc's collector rejects only at codegen.
        rounds += 1;
        if !tcx.recursion_limit().value_within_limit(rounds) {
            return Err("unsupported Rust dyn coercion recursion".into());
        }
        for index in 0..state.0 {
            if dispatched_by_tag(tcx, ids[index].0) {
                let (instance, _, call) = ids[index];
                functions[index] = Some(match (instance.def, call) {
                    (ty::InstanceKind::Intrinsic(_), Some(call)) => {
                        dispatch_layout(tcx, instance, call, types).ok_or_else(|| {
                            format!(
                                "unsupported Rust size of a dyn value at {}",
                                tcx.sess
                                    .source_map()
                                    .span_to_diagnostic_string(call.source_callsite())
                            )
                        })?
                    }
                    _ => dispatch(tcx, index, &mut ids, types)?,
                });
            }
        }
    }
    types.record_dyn_sources(tcx)?;
    if let Some(rejection) = vtable_read(tcx, types) {
        return Err(rejection);
    }
    if let Some(rejection) = types.fn_address_read.take().filter(|_| types.fn_address) {
        return Err(rejection);
    }
    if let Some(rejection) = types
        .exposed
        .take()
        .filter(|_| !types.extern_calls.is_empty())
    {
        return Err(rejection);
    }
    let texts: Vec<_> = types
        .ids
        .keys()
        .filter_map(|&t| shared_text(tcx, t))
        .collect();
    let mut writes = std::mem::take(&mut types.shared_writes).into_iter();
    if let Some((_, rejection)) = writes.find(|(t, _)| texts.iter().any(|text| text != t)) {
        return Err(rejection);
    }
    let mut functions: Vec<Function> = functions.into_iter().map(Option::unwrap).collect();
    // def_path_str omits the disambiguator of same-named nested fns.
    for i in 1..functions.len() {
        if functions[..i].iter().any(|f| f.name == functions[i].name) {
            functions[i].name = format!("{}#{}", functions[i].name, i);
        }
    }
    Ok((functions, std::mem::take(&mut types.list)))
}
// A dyn call, or the drop glue of a `dyn` value: `dispatch` builds its body.
fn dispatched_by_tag(tcx: TyCtxt<'_>, instance: ty::Instance<'_>) -> bool {
    match instance.def {
        ty::InstanceKind::Virtual(..) => true,
        def @ ty::InstanceKind::Intrinsic(_) => dyn_layout_intrinsic(tcx, def),
        ty::InstanceKind::DropGlue(_, dropped) => dropped.is_some_and(|t| t.is_trait()),
        _ => false,
    }
}
// Whether two `dyn` types differ at most in lifetimes and in auto traits, which
// have no methods: a value of one may be read as the other. This is the rule of
// rustc's interpreter (`check_vtable_for_type`).
fn same_vtable<'tcx>(tcx: TyCtxt<'tcx>, a: Ty<'tcx>, b: Ty<'tcx>) -> bool {
    let env = ty::TypingEnv::fully_monomorphized();
    let methods = |t: Ty<'tcx>| match t.kind() {
        ty::Dynamic(bounds, ..) => bounds
            .iter()
            .filter(|b| !matches!(b.skip_binder(), ty::ExistentialPredicate::AutoTrait(_)))
            .map(|b| tcx.normalize_erasing_late_bound_regions(env, b))
            .collect(),
        _ => vec![],
    };
    a == b || methods(a) == methods(b)
}
// The concrete types coerced to `object`, each with its tag.
fn dyn_cases<'tcx>(
    tcx: TyCtxt<'tcx>,
    types: &Types<'tcx>,
    object: Ty<'tcx>,
) -> Vec<(usize, Ty<'tcx>)> {
    let mut cases: Vec<(usize, Ty<'tcx>)> = Vec::new();
    for (tag, &(t, concrete)) in types.dyn_sources.iter().enumerate() {
        if !types.uncoerced.contains(&tag)
            && same_vtable(tcx, t, object)
            && !cases.iter().any(|&(_, c)| c == concrete)
        {
            cases.push((tag, concrete));
        }
    }
    cases
}
// The body of `size_of_val` or `align_of_val` of a value that is or ends in a
// `dyn`: a switch on the tag, returning each concrete type's constant.
fn dispatch_layout<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: ty::Instance<'tcx>,
    call: rustc_span::Span,
    types: &mut Types<'tcx>,
) -> Option<Function> {
    let pointee = instance.args.type_at(0);
    let source_map = tcx.sess.source_map();
    let line = source_map.lookup_char_pos(call.source_callsite().lo()).line;
    let mut path = vec![Projection::Deref];
    let mut object = pointee;
    while !object.is_trait() {
        path.push(Projection::Field(components(tcx, object).len() as u32 - 1));
        object = last_field(tcx, object)?;
    }
    path.push(Projection::Field(1));
    let mut locals = Vec::new();
    for (i, t) in [tcx.types.usize, Ty::new_imm_ptr(tcx, pointee)]
        .into_iter()
        .enumerate()
    {
        locals.push(Local {
            ty: types.index(tcx, t)?,
            name: format!("_{i}"),
            ..Default::default()
        });
    }
    let path: Box<[Projection]> = path.into();
    let tag = FfiOperand {
        is_local: 1,
        value: 1,
        projection: Slice::from_slice(&path),
        ..Default::default()
    };
    let mut arena = Arena::default();
    arena.projections.push(path);
    let result = FfiOperand {
        is_local: 1,
        ..Default::default()
    };
    let block = |statements, terminator, targets| Block {
        statements,
        terminator,
        message: String::new(),
        targets,
        args: vec![],
    };
    let jump = |op| Terminator {
        op,
        line,
        ..Default::default()
    };
    let cases = dyn_cases(tcx, types, object);
    let size = tcx.item_name(instance.def_id()).as_str() == "size_of_val";
    let mut returns = Vec::new();
    for &(_, concrete) in &cases {
        let (bytes, align) = dyn_layout(tcx, pointee, concrete)?;
        let value = if size { bytes.bytes() } else { align.bytes() };
        returns.push(block(
            vec![Statement {
                op: Op::Use,
                line,
                dst: result,
                lhs: FfiOperand::bits(scalar(tcx.types.usize)?, value.into()),
                ..Default::default()
            }],
            jump(Op::Return),
            vec![],
        ));
    }
    let switch = Terminator {
        arg: tag,
        otherwise: cases.len() + 1,
        ..jump(Op::Switch)
    };
    let targets = cases.iter().enumerate().map(|(i, &(tag, _))| SwitchTarget {
        value: tag as u64,
        target: i + 1,
        high: 0,
    });
    let mut blocks = vec![block(vec![], switch, targets.collect())];
    blocks.extend(returns);
    blocks.push(block(vec![], jump(Op::Unreachable), vec![]));
    Some(Function {
        name: tcx.def_path_str_with_args(instance.def_id(), instance.args),
        arg_count: 1,
        locals,
        blocks,
        frozen: Vec::new(),
        _arena: arena,
    })
}
// The body of a dyn call: a switch on the receiver's tag, calling the method
// of each concrete type coerced to the receiver's trait. No other tag exists.
// The drop glue of a `dyn` value calls each concrete type's drop glue.
fn dispatch<'tcx>(
    tcx: TyCtxt<'tcx>,
    index: usize,
    ids: &mut Vec<(ty::Instance<'tcx>, usize, Option<rustc_span::Span>)>,
    types: &mut Types<'tcx>,
) -> Result<Function, String> {
    let instance = ids[index].0;
    let def = instance.def_id();
    let entry = ids[index].2;
    // Drop glue and the methods of core's traits are core code, so their
    // lines are those of the crate's drop or call.
    let span = entry.map_or_else(|| tcx.def_span(def), |call| call.source_callsite());
    let fail = || {
        format!(
            "unsupported Rust dyn call at {}",
            tcx.sess.source_map().span_to_diagnostic_string(span)
        )
    };
    let env = ty::TypingEnv::fully_monomorphized();
    let sig = tcx.instantiate_bound_regions_with_erased(
        tcx.normalize_erasing_regions(env, tcx.fn_sig(def).instantiate(tcx, instance.args)),
    );
    let inputs = sig.inputs();
    let receiver = inputs.first().ok_or_else(fail)?;
    // `Future::poll` takes a `Pin<&mut dyn Future>`: its only field is the pointer.
    let pin = match receiver.kind() {
        ty::Adt(pin, _) if tcx.is_lang_item(pin.did(), LangItem::Pin) => Some(*pin),
        _ => None,
    };
    let receiver = match receiver.kind() {
        ty::Adt(_, args) if pin.is_some() => args.type_at(0),
        _ => *receiver,
    };
    let pointer = |rest: &[Projection]| {
        let field = pin.map(|_| Projection::Field(0));
        field
            .into_iter()
            .chain(rest.iter().copied())
            .collect::<Vec<_>>()
    };
    // `FnOnce::call_once` takes the receiver by value: an unsized `dyn`,
    // passed as the pointer to it.
    let (object, mutability, by_value) = match receiver.kind() {
        &ty::Ref(_, object, mutability) | &ty::RawPtr(object, mutability) if object.is_trait() => {
            (object, mutability, false)
        }
        _ if receiver.is_trait() => (receiver, ty::Mutability::Mut, true),
        _ => return Err(fail()),
    };
    let line = tcx.sess.source_map().lookup_char_pos(span.lo()).line;
    let mut arena = Arena::default();
    let mut slot = |id: usize, projection: Vec<Projection>| {
        let projection: Box<[Projection]> = projection.into();
        let slice = Slice::from_slice(&projection);
        arena.projections.push(projection);
        FfiOperand {
            is_local: 1,
            value: id as u64,
            projection: slice,
            ..Default::default()
        }
    };
    let mut locals = Vec::new();
    for (i, t) in std::iter::once(sig.output())
        .chain(inputs.iter().copied())
        .enumerate()
    {
        let t = if by_value && i == 1 {
            Ty::new_imm_ptr(tcx, object)
        } else {
            t
        };
        locals.push(Local {
            ty: types.index(tcx, t).ok_or_else(fail)?,
            name: format!("_{i}"),
            ..Default::default()
        });
    }
    let cases = dyn_cases(tcx, types, object);
    let jump = |op: Op, target: usize| Terminator {
        op,
        line,
        target,
        ..Default::default()
    };
    let (finish, unreachable) = (cases.len() + 1, cases.len() + 2);
    let mut blocks = vec![Block {
        statements: vec![],
        terminator: Terminator {
            op: Op::Switch,
            line,
            arg: slot(1, pointer(&[Projection::Deref, Projection::Field(1)])),
            otherwise: unreachable,
            ..Default::default()
        },
        message: String::new(),
        targets: cases
            .iter()
            .enumerate()
            .map(|(i, &(tag, _))| SwitchTarget {
                value: tag as u64,
                target: i + 1,
                high: 0,
            })
            .collect(),
        args: vec![],
    }];
    for &(_, concrete) in &cases {
        let mut args = instance.args.to_vec();
        // A `HashMap` or `HashSet` is dropped as its model.
        args[0] = if tcx.is_lang_item(def, LangItem::DropInPlace) {
            modelled(tcx, concrete).into()
        } else {
            concrete.into()
        };
        // The `Fn` impl of a fn item or `fn` pointer is rustc's shim, which
        // calls the item, or through the pointer (no callee); neither takes a
        // receiver.
        let resolve = |id, args| {
            let callee = ty::Instance::try_resolve(tcx, env, id, args).ok()??;
            model_instance(tcx, id, args, callee)
        };
        let (callee, fn_item, by_ref) = match (resolve(def, tcx.mk_args(&args)), concrete.kind()) {
            (Some(callee), _) if lowerable(tcx, callee.def) => (Some(callee), false, false),
            (
                Some(
                    glue @ ty::Instance {
                        def: ty::InstanceKind::DropGlue(_, dropped),
                        ..
                    },
                ),
                _,
            ) => {
                if dropped.is_none() {
                    blocks.push(Block {
                        statements: vec![],
                        terminator: jump(Op::Goto, finish),
                        message: String::new(),
                        targets: vec![],
                        args: vec![],
                    });
                    continue;
                }
                (Some(glue), false, false)
            }
            // As in a direct call: the body runs on a reference to the value, in
            // rustc's shim if the closure must be dropped afterwards.
            (
                Some(
                    shim @ ty::Instance {
                        def: ty::InstanceKind::ClosureOnceShim { .. },
                        ..
                    },
                ),
                &ty::Closure(id, a),
            ) if by_value && id.is_local() => {
                if concrete.needs_drop(tcx, env) {
                    (Some(shim), false, false)
                } else {
                    (Some(ty::Instance::new_raw(id, a)), false, true)
                }
            }
            (
                Some(ty::Instance {
                    def: ty::InstanceKind::FnPtrShim(..),
                    ..
                }),
                &ty::FnDef(id, a),
            ) => match resolve(id, a) {
                Some(item) if lowerable(tcx, item.def) => (Some(item), true, false),
                _ => return Err(fail()),
            },
            (
                Some(ty::Instance {
                    def: ty::InstanceKind::FnPtrShim(..),
                    ..
                }),
                ty::FnPtr(..),
            ) => (None, false, false),
            _ => return Err(fail()),
        };
        let data = locals.len();
        let reference = Ty::new_ref(tcx, tcx.lifetimes.re_erased, concrete, mutability);
        let argument = pin.map_or(reference, |pin| {
            Ty::new_adt(tcx, pin, tcx.mk_args(&[reference.into()]))
        });
        locals.push(Local {
            ty: types.index(tcx, argument).ok_or_else(fail)?,
            name: format!("_{data}"),
            ..Default::default()
        });
        let no_receiver = fn_item || callee.is_none();
        let mut call_args = if no_receiver {
            vec![]
        } else if by_value && !by_ref {
            vec![slot(data, vec![Projection::Deref])]
        } else {
            vec![slot(data, vec![])]
        };
        // A closure body, fn item or `fn` pointer takes the argument tuple of
        // `Fn::call` untupled.
        match inputs.get(1).map(|t| t.kind()) {
            Some(ty::Tuple(fields))
                if no_receiver
                    || callee.is_some_and(|f| tcx.def_kind(f.def_id()) == DefKind::Closure) =>
            {
                call_args
                    .extend((0..fields.len() as u32).map(|f| slot(2, vec![Projection::Field(f)])))
            }
            _ => call_args.extend((2..=inputs.len()).map(|i| slot(i, vec![]))),
        }
        let mut call = Terminator {
            dst: slot(0, vec![]),
            ..jump(Op::CallIndirect, finish)
        };
        if let Some(callee) = callee {
            let entry = entry.filter(|_| !callee.def_id().is_local());
            call.op = Op::Call;
            call.callee = known_instance(tcx, ids, (callee, index, entry)).unwrap_or_else(|| {
                ids.push((callee, index, entry));
                ids.len() - 1
            });
        } else {
            call.arg = slot(data, vec![Projection::Deref]);
        }
        blocks.push(Block {
            statements: (!fn_item)
                .then(|| Statement {
                    op: Op::Unsize,
                    line,
                    dst: slot(data, pointer(&[])),
                    lhs: slot(1, pointer(&[Projection::Deref, Projection::Field(0)])),
                    ..Default::default()
                })
                .into_iter()
                .collect(),
            terminator: call,
            message: String::new(),
            targets: vec![],
            args: call_args,
        });
    }
    for op in [Op::Return, Op::Unreachable] {
        blocks.push(Block {
            statements: vec![],
            terminator: jump(op, 0),
            message: String::new(),
            targets: vec![],
            args: vec![],
        });
    }
    Ok(Function {
        name: tcx.def_path_str_with_args(def, instance.args),
        arg_count: inputs.len(),
        locals,
        blocks,
        frozen: Vec::new(),
        _arena: arena,
    })
}
// The closure behind the shim of a `fn` pointer. Only a closure without captures is
// coerced to one, and only a closure with captures needs its shim in a direct call.
fn pointer_shim_closure(instance: ty::Instance<'_>) -> Option<DefId> {
    let ty::InstanceKind::ClosureOnceShim { .. } = instance.def else {
        return None;
    };
    match *instance.args.type_at(0).kind() {
        ty::Closure(id, args) if args.as_closure().upvar_tys().is_empty() => Some(id),
        _ => None,
    }
}
// The function a non-capturing closure coerced to a fn pointer designates:
// the pointer's signature, a zero-sized local of the closure type and a call
// of the closure's body on a reference to it.
fn closure_pointer_shim<'tcx>(
    tcx: TyCtxt<'tcx>,
    index: usize,
    ids: &mut Instances<'tcx>,
    types: &mut Types<'tcx>,
) -> Result<Function, String> {
    let instance = ids[index].0;
    let ty::Closure(def, closure_args) = *instance.args.type_at(0).kind() else {
        return Err("unsupported Rust closure coerced to a fn pointer".into());
    };
    let span = tcx.def_span(def);
    let fail = || {
        format!(
            "unsupported Rust closure coerced to a fn pointer at {}",
            tcx.sess.source_map().span_to_diagnostic_string(span)
        )
    };
    let closure = Ty::new_closure(tcx, def, closure_args);
    let sig = tcx.instantiate_bound_regions_with_erased(closure_args.as_closure().sig());
    let [tuple] = sig.inputs() else {
        return Err(fail());
    };
    let inputs = tuple.tuple_fields();
    let reference = Ty::new_ref(tcx, tcx.lifetimes.re_erased, closure, ty::Mutability::Not);
    let mut locals = Vec::new();
    for (i, t) in std::iter::once(sig.output())
        .chain(inputs.iter())
        .chain([closure, reference])
        .enumerate()
    {
        locals.push(Local {
            ty: types.index(tcx, t).ok_or_else(fail)?,
            name: format!("_{i}"),
            ..Default::default()
        });
    }
    let (data, borrow) = (inputs.len() + 1, inputs.len() + 2);
    let line = tcx.sess.source_map().lookup_char_pos(span.lo()).line;
    let mut arena = Arena::default();
    let mut slot = |id: usize| {
        let projection: Box<[Projection]> = Vec::new().into();
        let slice = Slice::from_slice(&projection);
        arena.projections.push(projection);
        FfiOperand {
            is_local: 1,
            value: id as u64,
            projection: slice,
            ..Default::default()
        }
    };
    let body = ty::Instance::new_raw(def, closure_args);
    let callee = ids
        .iter()
        .position(|&(f, _, l)| f == body && l.is_none())
        .unwrap_or_else(|| {
            ids.push((body, index, None));
            ids.len() - 1
        });
    let args = std::iter::once(borrow)
        .chain(1..=inputs.len())
        .map(&mut slot)
        .collect();
    let jump = |op: Op, target: usize| Terminator {
        op,
        line,
        target,
        ..Default::default()
    };
    let blocks = vec![
        Block {
            statements: vec![Statement {
                op: Op::Ref,
                line,
                dst: slot(borrow),
                lhs: slot(data),
                ..Default::default()
            }],
            terminator: Terminator {
                dst: slot(0),
                callee,
                ..jump(Op::Call, 1)
            },
            message: String::new(),
            targets: vec![],
            args,
        },
        Block {
            statements: vec![],
            terminator: jump(Op::Return, 0),
            message: String::new(),
            targets: vec![],
            args: vec![],
        },
    ];
    Ok(Function {
        name: format!("{}::{{fn pointer shim}}", tcx.def_path_str(def)),
        arg_count: inputs.len(),
        locals,
        blocks,
        frozen: Vec::new(),
        _arena: arena,
    })
}
fn lower<'tcx>(
    tcx: TyCtxt<'tcx>,
    index: usize,
    ids: &mut Instances<'tcx>,
    types: &mut Types<'tcx>,
) -> Result<Function, String> {
    let (instance, _, entry) = ids[index];
    let clause = contract_clause(tcx, instance.def_id());
    let (instance, mut body) = if clause {
        let function = ids[ids[index].1].0;
        (function, clause_body(tcx, function, instance)?)
    } else {
        let instance = collect_fallback(tcx, instance).unwrap_or(instance);
        (instance, monomorphic_body(tcx, instance))
    };
    let env = ty::TypingEnv::fully_monomorphized();
    expand_literals(tcx, &mut body);
    expand_debug_arguments(tcx, &mut body);
    expand_format(tcx, &mut body);
    expand_debug(tcx, &mut body);
    let body = &body;
    if instance.def_id().is_local() && float_union(tcx) {
        let mut casts = HiddenFloats {
            tcx,
            body,
            found: None,
        };
        rustc_middle::mir::visit::Visitor::visit_body(&mut casts, body);
        if let Some(span) = casts.found {
            return Err(format!(
                "unsupported Rust pointer to floats in a crate with a float union at {}",
                tcx.sess.source_map().span_to_diagnostic_string(span)
            ));
        }
    }
    if instance.def_id().is_local() {
        let other = |local: &&LocalDecl<'tcx>| {
            let mut types = local.ty.walk().filter_map(|arg| arg.as_type());
            types.any(|t| other_allocator(tcx, t, false))
        };
        if let Some(local) = body.local_decls.iter().find(other) {
            return Err(format!(
                "unsupported Rust allocator at {}",
                tcx.sess
                    .source_map()
                    .span_to_diagnostic_string(local.source_info.span)
            ));
        }
    }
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
                    && pair.0.local.as_usize() > body.arg_count
                {
                    checked[pair.0.local.as_usize()] = true;
                }
            }
        }
    }
    let crate_unsafe = crate_unsafe(tcx);
    let unwraps = entry.is_some() && fails_unwrap(tcx, body);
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
        // Checked before the type table: `AssertKind` is a representable enum.
        if panic_metadata(tcx, decl.ty) || (unwraps && debug_object(tcx, decl.ty)) {
            locals.push((METADATA, None));
            continue;
        }
        let (t, split) = if checked[i] {
            match decl.ty.kind() {
                ty::Tuple(ts) if ts.len() == 2 && scalar(ts[1]) == Some(Type::Boolean) => {
                    (types.index(tcx, ts[0]), true)
                }
                _ => (None, false),
            }
        } else {
            (types.index(tcx, decl.ty), false)
        };
        let t = t.ok_or_else(|| {
            format!(
                "unsupported Rust local type at {}",
                tcx.sess
                    .source_map()
                    .span_to_diagnostic_string(decl.source_info.span)
            )
        })?;
        // The bytes of a value without interior mutability are immutable once
        // assigned. Drop glue takes `&mut` to a local, which ends that, so one
        // with a destructor gets a marker below.
        // The model of a `HashMap` chooses its order through a shared reference.
        let read_only = if !decl.ty.is_freeze(tcx, env)
            || crate_unsafe && holds_map(tcx, decl.ty)
            || !(entry.is_none() && names[i].is_some() && decl.mutability.is_not()
                || immutable_captures(tcx, body, i.into()))
        {
            0
        } else if !decl.ty.needs_drop(tcx, env) {
            1
        } else if crate_unsafe {
            MARKED
        } else {
            0
        };
        let id = declarations.len();
        declarations.push(Local {
            ty: t,
            name: names[i].clone().unwrap_or_else(|| format!("_{i}")),
            read_only,
            ..Default::default()
        });
        let overflow = if split {
            let n = declarations.len();
            declarations.push(Local {
                ty: types.index(tcx, tcx.types.bool).unwrap(),
                name: format!("_{i}_overflow"),
                ..Default::default()
            });
            Some(n)
        } else {
            None
        };
        locals.push((id, overflow));
    }
    // Parameters come first, so the markers follow all other locals.
    for i in 0..declarations.len() {
        if declarations[i].read_only == MARKED {
            declarations[i].read_only = declarations.len() as u64;
            declarations.push(Local {
                ty: types.index(tcx, tcx.types.bool).unwrap(),
                name: format!("{}_immutable", declarations[i].name),
                ..Default::default()
            });
        }
    }
    // The local that is live while the one with index `id` is immutable.
    let markers: Vec<_> = declarations
        .iter()
        .map(|l| (l.read_only > 1).then_some(l.read_only as usize))
        .collect();
    let ctx = Lower {
        tcx,
        body,
        locals,
        arena: Default::default(),
        types: std::cell::RefCell::new(types),
        temps: Default::default(),
        first_temp: declarations.len(),
        pending: Default::default(),
        entry,
        user_unsafe: entry.is_none() && user_unsafe(tcx, body.source.def_id()),
        track_storage: entry.is_none(),
        borrowed: borrowed_locals(body),
        crate_unsafe,
        ids: std::cell::RefCell::new(ids),
        index,
    };
    // The `AssertKind` variant or the panic message each metadata local
    // holds.
    let mut metadata: Vec<Option<String>> = vec![None; body.local_decls.len()];
    let mut blocks = Vec::new();
    let mut init = Vec::new();
    if index == 0 {
        ctx.initialise_statics();
        ctx.flush(&mut init, ctx.line(body.span));
    }
    // Codegen skips the blocks a switch on a monomorphic constant (core's
    // `T::IS_ZST`, `ub_checks()`) never reaches; so does the lowering.
    let reachable = traversal::mono_reachable_as_bitset(body, tcx, instance);
    for (id, bb) in body.basic_blocks.iter_enumerated() {
        // Core is built to unwind, but only unwinding reaches a cleanup block
        // and -Cpanic=abort never unwinds.
        if bb.is_cleanup || !reachable.contains(id) {
            blocks.push(Block {
                statements: Vec::new(),
                terminator: Terminator {
                    op: Op::Unreachable,
                    line: ctx.line(bb.terminator().source_info.span),
                    ..Default::default()
                },
                message: String::new(),
                targets: Vec::new(),
                args: Vec::new(),
            });
            continue;
        }
        let mut stmts = Vec::new();
        for (statement_index, s) in bb.statements.iter().enumerate() {
            let line = ctx.line(s.source_info.span);
            let at = Location {
                block: id,
                statement_index,
            };
            ctx.withdraw_extents(at, &mut stmts, line)?;
            match &s.kind {
                // A raw pointer to a local is dangling once its scope ends.
                StatementKind::StorageLive(l) | StatementKind::StorageDead(l)
                    if ctx.track_storage
                        && matches!(ctx.locals[l.as_usize()], (id, None) if id != METADATA) =>
                {
                    let op = if matches!(s.kind, StatementKind::StorageLive(_)) {
                        Op::Live
                    } else {
                        Op::Dead
                    };
                    let dst = ctx.local(Place::from(*l))?;
                    ctx.flush(&mut stmts, line);
                    stmts.push(Statement {
                        op,
                        line,
                        dst,
                        variant: ctx.crate_unsafe.into(),
                        ..Default::default()
                    });
                    if let (Op::Live, Some(marker)) = (op, markers[ctx.locals[l.as_usize()].0]) {
                        stmts.push(Statement {
                            op,
                            line,
                            dst: ctx.slot(marker, vec![]),
                            variant: 1,
                            ..Default::default()
                        });
                    }
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::FakeRead(..)
                | StatementKind::PlaceMention(..)
                | StatementKind::ConstEvalCounter
                | StatementKind::Nop => {}
                // A derived `PartialEq` on an enum assumes its discriminant
                // is in range; the C++ side checks it first.
                StatementKind::Intrinsic(intrinsic) => {
                    if let NonDivergingIntrinsic::CopyNonOverlapping(copy) = &**intrinsic {
                        // `to_vec` copies into a fresh allocation,
                        // `append_elements` and `extend_from_within` into
                        // reserved spare capacity, and `retain_mut` and
                        // `dedup_by` copy one element at a time, so those
                        // copies are modelled; core's growth copies are not.
                        let modelled = string_helper(tcx, body.source.def_id())
                            || matches!(
                                tcx.def_path_str(body.source.def_id()).as_str(),
                                "std::vec::Vec::<T, A>::append_elements"
                                    | "std::vec::Vec::<T, A>::retain_mut"
                                    | "std::vec::Vec::<T, A>::dedup_by"
                                    | "<std::vec::Vec<T, A> as std::vec::ExtendFromWithinSpec>::spec_extend_from_within"
                            )
                            || collection_item(tcx, body.source.def_id())
                            || core_copy(
                                tcx,
                                body,
                                &copy.src.ty(&body.local_decls, tcx),
                                &copy.dst.ty(&body.local_decls, tcx),
                            )
                            || byteless_pointee(tcx, copy.dst.ty(&body.local_decls, tcx));
                        let mut operands = vec![ctx.copy_count(&copy.dst, &copy.count)?];
                        if modelled {
                            let index = ctx
                                .temp(tcx.types.usize, 0)
                                .map_or_else(|| ctx.fail(s.source_info.span, "statement"), Ok)?;
                            operands.push(ctx.slot(index, vec![]));
                        }
                        let operands: Box<[FfiOperand]> = operands.into();
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: if modelled {
                                Op::CopyChecked
                            } else {
                                Op::CopyNonOverlapping
                            },
                            line,
                            lhs: ctx.operand(&copy.src)?,
                            rhs: ctx.operand(&copy.dst)?,
                            operands: Slice::from_slice(&operands),
                            ..Default::default()
                        });
                        ctx.arena.borrow_mut().operands.push(operands);
                        continue;
                    }
                    let NonDivergingIntrinsic::Assume(condition) = &**intrinsic else {
                        return ctx.fail(s.source_info.span, "statement");
                    };
                    let lhs = ctx.operand(condition)?;
                    ctx.flush(&mut stmts, line);
                    stmts.push(Statement {
                        op: Op::Assume,
                        line,
                        lhs,
                        ..Default::default()
                    });
                }
                StatementKind::Assign(pair)
                    if ctx.locals[pair.0.local.as_usize()].0 == METADATA =>
                {
                    let (p, rv) = &**pair;
                    let read = |q: &Place<'_>| {
                        (ctx.locals[q.local.as_usize()].0 == METADATA)
                            .then(|| metadata[q.local.as_usize()].clone())
                    };
                    let value = match rv {
                        Rvalue::Aggregate(kind, fields) => match (&**kind, &fields.raw[..]) {
                            (AggregateKind::Adt(id, variant, _, None, None), []) => {
                                let name = tcx.adt_def(*id).variant(*variant).name.to_string();
                                Some(Some(name).filter(|n| n != "None"))
                            }
                            // `Some(arguments)`
                            (AggregateKind::Adt(..), [Operand::Move(q) | Operand::Copy(q)])
                                if q.projection.is_empty() =>
                            {
                                read(q)
                            }
                            // `Arguments::from_str` inlined: a literal, with
                            // no argument.
                            (
                                AggregateKind::Adt(..),
                                [template, Operand::Move(q) | Operand::Copy(q)],
                            ) if read(q).is_some() => format_message(tcx, body, template)
                                .or_else(|| traced_str(tcx, body, template))
                                .map(Some),
                            // `ArgumentType::Placeholder`: the erased value and
                            // its `fmt` function, neither of which shapes the
                            // message.
                            (AggregateKind::Adt(id, ..), _)
                                if tcx.item_name(*id).as_str() == "ArgumentType" =>
                            {
                                Some(None)
                            }
                            // The `fmt::Argument`s of a template.
                            (AggregateKind::Array(_), fields) => fields
                                .iter()
                                .all(|f| f.place().is_some_and(|q| read(&q).is_some()))
                                .then_some(None),
                            _ => None,
                        },
                        Rvalue::Use(Operand::Move(q) | Operand::Copy(q))
                            if q.projection.is_empty() =>
                        {
                            read(q)
                        }
                        Rvalue::Ref(_, _, q)
                            if matches!(q.projection.as_slice(), [] | [ProjectionElem::Deref]) =>
                        {
                            read(q)
                        }
                        Rvalue::Cast(
                            CastKind::PointerCoercion(adjustment::PointerCoercion::Unsize, _),
                            _,
                            to,
                        ) if debug_object(tcx, *to) => Some(None),
                        // The `fmt` function `fmt::Argument::new` records.
                        Rvalue::Cast(
                            CastKind::PointerCoercion(
                                adjustment::PointerCoercion::ReifyFnPointer(_),
                                _,
                            ),
                            _,
                            _,
                        ) => Some(None),
                        // The same `fmt` function, as an unsafe pointer.
                        Rvalue::Cast(
                            CastKind::Transmute,
                            Operand::Move(q) | Operand::Copy(q),
                            _,
                        ) if q.projection.is_empty() && read(q).is_some() => read(q),
                        // The length `from_str` stores in place of arguments.
                        Rvalue::Cast(CastKind::Transmute, o, _)
                            if o.ty(&body.local_decls, tcx) == tcx.types.usize =>
                        {
                            Some(None)
                        }
                        _ => None,
                    };
                    let Some(value) = value.filter(|_| p.projection.is_empty()) else {
                        return ctx.fail(s.source_info.span, "panic message");
                    };
                    metadata[p.local.as_usize()] = value;
                }
                StatementKind::Assign(pair) if ctx.unit_union_field(pair.0) => {}
                StatementKind::Assign(pair) => {
                    let (p, rv) = &**pair;
                    if let Rvalue::BinaryOp(
                        op @ (BinOp::AddWithOverflow
                        | BinOp::SubWithOverflow
                        | BinOp::MulWithOverflow),
                        args,
                    ) = rv
                    {
                        let op = match op {
                            BinOp::AddWithOverflow => Op::CheckedAdd,
                            BinOp::SubWithOverflow => Op::CheckedSub,
                            BinOp::MulWithOverflow => Op::CheckedMul,
                            _ => unreachable!(),
                        };
                        let lhs = ctx.operand(&args.0)?;
                        let rhs = ctx.operand(&args.1)?;
                        ctx.flush(&mut stmts, line);
                        let (split, pair) = match ctx.locals[p.local.as_usize()] {
                            (dst, Some(overflow)) if p.projection.is_empty() => {
                                ((dst, overflow), None)
                            }
                            // A pair that is not split, such as core's
                            // `overflowing_add` result, is assembled from
                            // a value and a flag local.
                            _ => {
                                let ty::Tuple(ts) = *p.ty(&body.local_decls, tcx).ty.kind() else {
                                    return ctx.fail(s.source_info.span, "checked arithmetic");
                                };
                                let parts = (ctx.temp(ts[0], 0), ctx.temp(ts[1], 0));
                                let (Some(value), Some(flag)) = parts else {
                                    return ctx.fail(s.source_info.span, "checked arithmetic");
                                };
                                let parts: Box<[FfiOperand]> =
                                    [ctx.slot(value, vec![]), ctx.slot(flag, vec![])].into();
                                ((value, flag), Some(parts))
                            }
                        };
                        stmts.push(Statement {
                            op,
                            dst: ctx.slot(split.0, vec![]),
                            overflow: split.1,
                            lhs,
                            rhs,
                            line,
                            ..Default::default()
                        });
                        if let Some(parts) = pair {
                            stmts.push(Statement {
                                op: Op::Aggregate,
                                dst: ctx.local(*p)?,
                                operands: Slice::from_slice(&parts),
                                line,
                                ..Default::default()
                            });
                            ctx.arena.borrow_mut().operands.push(parts);
                        }
                    } else if let Rvalue::Cast(CastKind::Transmute, o, to) = rv {
                        let statements = if nonzero_option(tcx, *to) {
                            ctx.nonzero_new(*p, o, *to, s.source_info.span)?
                        } else {
                            vec![ctx.expr(*p, rv, s.source_info.span)?]
                        };
                        ctx.flush(&mut stmts, line);
                        stmts.extend(statements.into_iter().map(|s| Statement { line, ..s }));
                    } else {
                        let mut statement = ctx.expr(*p, rv, s.source_info.span)?;
                        statement.line = line;
                        ctx.flush(&mut stmts, line);
                        // Creating a reference through a raw pointer is
                        // undefined behaviour unless the pointee is valid
                        // and aligned: read the place first so that symex
                        // checks it.
                        if let Rvalue::Ref(_, _, q) = rv {
                            let referent = q.ty(&body.local_decls, tcx).ty;
                            if ctx.reborrows_raw_pointer(q) && ctx.slice_like(referent) {
                                let checks = ctx
                                    .check_slice_like(*q)
                                    .map_or_else(|| ctx.fail(s.source_info.span, "borrow"), Ok)?;
                                ctx.flush(&mut stmts, line);
                                stmts.extend(checks.into_iter().map(|s| Statement { line, ..s }));
                            } else if ctx.reborrows_raw_pointer(q) {
                                stmts.push(Statement {
                                    op: Op::DerefCheck,
                                    line,
                                    lhs: ctx.local(*q)?,
                                    ..Default::default()
                                });
                            }
                        }
                        stmts.push(statement);
                        if let Rvalue::Ref(_, _, q) | Rvalue::RawPtr(_, q) = rv {
                            if entry.is_none() && !q.is_indirect() {
                                let object = ctx.local(Place::from(q.local))?;
                                let size = extent(tcx, body.local_decls[q.local].ty);
                                stmts.push(Statement {
                                    line,
                                    ..extent_of(object, size)
                                });
                            }
                        }
                    }
                }
                StatementKind::SetDiscriminant {
                    place,
                    variant_index,
                } if place.ty(&body.local_decls, tcx).ty.is_coroutine() => {
                    stmts.push(Statement {
                        line,
                        dst: ctx.coroutine_state(**place)?,
                        lhs: FfiOperand::bits(Type::U32, variant_index.as_u32().into()),
                        ..Default::default()
                    });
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
            // Dropping a box whose contents have no drop glue frees it.
            TerminatorKind::Drop { place, target, .. }
                if freed_globally(tcx, place.ty(&body.local_decls, tcx).ty).is_some_and(
                    |inner| !inner.needs_drop(tcx, env) && inner.is_sized(tcx, env),
                ) =>
            {
                call_args.extend(
                    box_layout(tcx, place.ty(&body.local_decls, tcx).ty)
                        .into_iter()
                        .flatten(),
                );
                let (id, mut projection) = ctx.place(*place)?;
                projection.extend(BOX_POINTER);
                t.op = free_op(tcx, place.ty(&body.local_decls, tcx).ty);
                t.arg = ctx.slot(id, projection);
                t.target = target.as_usize();
            }
            // Generic bodies drop their by-value parameters; the drop of a
            // type without drop glue does nothing.
            TerminatorKind::Drop { place, target, .. }
                if !place.ty(&body.local_decls, tcx).ty.needs_drop(tcx, env)
                    || is_pthread_mutex(tcx, place.ty(&body.local_decls, tcx).ty) =>
            {
                t.op = Op::Goto;
                t.target = target.as_usize();
            }
            // Drop glue is rustc's `drop_in_place::<T>` shim, called on a raw
            // pointer to the place; that of a `dyn` value is a dispatcher.
            TerminatorKind::Drop { place, target, .. } => {
                let dropped = place.ty(&body.local_decls, tcx).ty;
                let span = term.source_info.span;
                let glue = ty::Instance::resolve_drop_in_place(tcx, dropped);
                if !matches!(glue.def, ty::InstanceKind::DropGlue(_, Some(_))) {
                    return ctx.fail(span, "drop");
                }
                let pointer = ctx.build(
                    Ty::new_mut_ptr(tcx, dropped),
                    0,
                    Op::Ref,
                    ctx.local(*place)?,
                );
                let unit = ctx.temp(tcx.types.unit, 0);
                let (Some(pointer), Some(unit)) = (pointer, unit) else {
                    return ctx.fail(span, "drop");
                };
                let marker = markers.get(ctx.locals[place.local.as_usize()].0);
                if let (false, Some(&Some(marker))) = (place.is_indirect(), marker) {
                    stmts.push(Statement {
                        op: Op::Dead,
                        line,
                        dst: ctx.slot(marker, vec![]),
                        variant: 1,
                        ..Default::default()
                    });
                }
                call_args.push(pointer);
                t.op = Op::Call;
                t.dst = ctx.slot(unit, vec![]);
                t.callee = ctx.function_index(glue, span)?;
                t.target = target.as_usize();
            }
            TerminatorKind::Unreachable => t.op = Op::Unreachable,
            TerminatorKind::SwitchInt { discr, targets } => {
                t.op = Op::Switch;
                t.arg = ctx.operand(discr)?;
                t.otherwise = targets.otherwise().as_usize();
                switch_targets = targets
                    .iter()
                    .map(|(value, target)| SwitchTarget {
                        value: value as u64,
                        target: target.as_usize(),
                        high: (value >> 64) as u64,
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
                    AssertKind::BoundsCheck { .. } => "index out of bounds",
                    AssertKind::RemainderByZero(..) => {
                        "attempt to calculate the remainder with a divisor of zero"
                    }
                    AssertKind::ResumedAfterReturn(..) => "`async fn` resumed after completion",
                    AssertKind::ResumedAfterPanic(..) => "`async fn` resumed after panicking",
                    AssertKind::ResumedAfterDrop(..) => "`async fn` resumed after async drop",
                    // rustc's checks before a raw pointer dereference (a `Box`'s).
                    AssertKind::NullPointerDereference => "null pointer dereference occurred",
                    AssertKind::MisalignedPointerDereference { .. } => {
                        "misaligned pointer dereference"
                    }
                    // rustc's check before a transmute to an enum.
                    AssertKind::InvalidEnumConstruction(..) => {
                        "trying to construct an enum from an invalid value"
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
            } if calls_pointer(tcx, func.ty(&body.local_decls, tcx)) => {
                (t.arg, call_args) = ctx.pointer_call(func, args, term.source_info.span)?;
                t.op = Op::CallIndirect;
                t.dst = ctx.local(*destination)?;
                t.target = target.map_or(NO_TARGET, |block| block.as_usize());
            }
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                let ty::FnDef(mut id, fn_args) = *func.ty(&body.local_decls, tcx).kind() else {
                    return ctx.fail(term.source_info.span, "indirect call");
                };
                ctx.check_pointer_methods(func.ty(&body.local_decls, tcx), term.source_info.span)?;
                // `unsafe` in the crate may call only what is lowered with its
                // safety condition checked: `NonZero::new_unchecked`, `from_mut_unchecked`,
                // `hint::assert_unchecked` and the `unchecked_add`, `unchecked_sub`,
                // `unchecked_mul`, `unchecked_neg`, `unchecked_shl` and `unchecked_shr` methods assert theirs, `ptr::copy_nonoverlapping`,
                // `ptr::copy` and `ptr::write_bytes`
                // are lowered in place with its checks, `Vec::set_len` runs alloc's
                // body with its capacity check, `Vec::from_raw_parts` asserts its
                // allocation contract (`VecRaw` below), the atomic types'
                // `from_ptr` is a checked reference to its pointee, and a callee in
                // the crate is lowered like the caller.
                let in_external_macro = term
                    .source_info
                    .span
                    .in_external_macro(tcx.sess.source_map());
                if ctx.user_unsafe
                    && !in_external_macro
                    && !id.is_local()
                    && tcx.fn_sig(id).skip_binder().safety().is_unsafe()
                    && !global_allocator_function(tcx, id)
                    && !vec_set_len(tcx, id)
                    && !manually_drop_method(tcx, id)
                    && utf8_model(tcx, id).is_none()
                    && !vec_from_raw_parts(tcx, id)
                    && !rc_raw_method(tcx, id, fn_args)
                    && !rc_get_mut_unchecked(tcx, id, fn_args)
                    && !box_from_raw(tcx, id, fn_args)
                    && !assume_init_method(tcx, id)
                    && !assume_init_slice(tcx, id, fn_args)
                    && assume_init_owner(tcx, id).is_none()
                    && !downcast_unchecked(tcx, id)
                    && pointer_copy_method(tcx, id).is_none()
                    && !(mem_zeroed(tcx, id) && zero_valid(tcx, fn_args.type_at(0)))
                    && !(matches!(
                        tcx.item_name(id).as_str(),
                        "new_unchecked"
                            | "from_mut_unchecked"
                            | "assert_unchecked"
                            | "unchecked_add"
                            | "unchecked_sub"
                            | "unchecked_mul"
                            | "unchecked_neg"
                            | "unchecked_shl"
                            | "unchecked_shr"
                            | "to_int_unchecked"
                            | "add"
                            | "sub"
                            | "offset"
                            | "offset_from"
                            | "read"
                            | "write"
                            | "read_unaligned"
                            | "write_unaligned"
                            | "copy_nonoverlapping"
                            | "copy"
                            | "get_unchecked"
                            | "get_unchecked_mut"
                            | "split_at_unchecked"
                            | "split_at_mut_unchecked"
                            | "as_chunks_unchecked"
                            | "as_chunks_unchecked_mut"
                            | "write_bytes"
                            | "swap"
                            | "replace"
                            | "read_volatile"
                            | "write_volatile"
                            | "offset_from_unsigned"
                            | "from_ptr"
                            | "from_u32_unchecked"
                            | "from_size_align_unchecked"
                            | "from_bytes_with_nul_unchecked"
                    ) && tcx.crate_name(id.krate).as_str() == "core")
                    && !(tcx.item_name(id).as_str() == "drop_in_place"
                        && tcx.crate_name(id.krate).as_str() == "core"
                        && args.first().is_some_and(|p| {
                            thin_pointee(tcx, p.node.ty(&body.local_decls, tcx)).is_some()
                        }))
                    && !(byte_offset_method(tcx, id)
                        && !fn_args
                            .types()
                            .any(|t| !rust_layout(tcx, t, 0)))
                    // `align_to` and `align_to_mut` transmute the aligned middle
                    // of the slice, which is sound for any bit pattern only
                    // between integers (no padding, no invalid values).
                    && !(matches!(tcx.item_name(id).as_str(), "align_to" | "align_to_mut")
                        && tcx.crate_name(id.krate).as_str() == "core"
                        && fn_args.types().all(|t| t.is_integral()))
                    // `get_disjoint_unchecked_mut` of `usize` indices: core's body
                    // checks each index is in bounds; the call asserts they are
                    // pairwise distinct or disjoint (`DistinctIndices` below).
                    && get_disjoint_unchecked_mut_index(tcx, id, fn_args).is_none()
                    && !slice_from_raw_parts(tcx, id)
                    // `as_ref` and `as_mut` of a sized pointee: the borrow in
                    // core's body is checked (`DerefCheck`). A `dyn` pointee is
                    // checked when its methods read it, and a raw slice
                    // pointer's range by `ValidRange` below.
                    && !(matches!(tcx.item_name(id).as_str(), "as_ref" | "as_mut")
                        && tcx.crate_name(id.krate).as_str() == "core"
                        && fn_args.types().next().is_some_and(|pointee| {
                            pointee.is_sized(tcx, ty::TypingEnv::fully_monomorphized())
                                || pointee.is_trait()
                                || (matches!(pointee.kind(), ty::Slice(_) | ty::Str)
                                    && args.first().is_some_and(|receiver| {
                                        receiver
                                            .node
                                            .ty(&body.local_decls, tcx)
                                            .is_raw_ptr()
                                    }))
                        }))
                {
                    return ctx.fail(term.source_info.span, "unsafe call");
                }
                if ctx.user_unsafe && !in_external_macro {
                    id = utf8_model(tcx, id).unwrap_or(id);
                }
                // A trait method call resolves to the method of its impl, or
                // to the trait's default method.
                // `FnOnce::call_once` on a closure that only borrows its
                // captures runs the closure's body on a reference to it. A
                // Fn-trait call on a fn item calls the item.
                let mut by_ref = false;
                let mut fn_item = false;
                let receiver = fn_args.types().next().unwrap_or(tcx.types.unit);
                let resolved = match ty::Instance::try_resolve(tcx, env, id, fn_args)
                    .ok()
                    .flatten()
                    .and_then(|callee| model_instance(tcx, id, fn_args, callee))
                {
                    Some(callee) => match (callee.def, receiver.kind()) {
                        (def, _) if lowerable(tcx, def) => Some(callee),
                        (ty::InstanceKind::Intrinsic(def), _) if fallback_intrinsic(tcx, def) => {
                            Some(ty::Instance::new_raw(def, fn_args))
                        }
                        (ty::InstanceKind::Virtual(def, _), _)
                            if dyn_trait(tcx, tcx.parent(def)) =>
                        {
                            Some(callee)
                        }
                        (ty::InstanceKind::ClosureOnceShim { .. }, &ty::Closure(def, args))
                            if def.is_local() =>
                        {
                            by_ref = !receiver.needs_drop(tcx, env);
                            Some(if by_ref {
                                ty::Instance::new_raw(def, args)
                            } else {
                                callee
                            })
                        }
                        (ty::InstanceKind::FnPtrShim(..), &ty::FnDef(def, args)) => {
                            fn_item = true;
                            ty::Instance::try_resolve(tcx, env, def, args)
                                .ok()
                                .flatten()
                                .and_then(|item| model_instance(tcx, def, args, item))
                                .filter(|item| lowerable(tcx, item.def))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                let name = tcx.def_path_str(id);
                let crate_name = tcx.crate_name(id.krate);
                let krate = crate_name.as_str();
                // `slice::from_raw_parts` in the crate's `unsafe` code: core's
                // body checks alignment, null and size; the range must also be
                // valid for reads, which the dereferences of its first and last
                // element check.
                if let [data, len] = &args[..] {
                    if ctx.user_unsafe
                        && !term
                            .source_info
                            .span
                            .in_external_macro(tcx.sess.source_map())
                        && slice_from_raw_parts(tcx, id)
                    {
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::ValidRange,
                            line,
                            lhs: ctx.operand(&data.node)?,
                            rhs: ctx.operand(&len.node)?,
                            ..Default::default()
                        });
                    }
                }
                // `get_disjoint_unchecked_mut` in the crate's `unsafe` code: two
                // `&mut` to one element are undefined behaviour, so the indices
                // must be pairwise distinct (ranges: disjoint, by core's
                // `is_overlapping`). Core's body does not check it.
                if let [_, indices] = &args[..] {
                    if let Some(kind) = get_disjoint_unchecked_mut_index(tcx, id, fn_args) {
                        if ctx.user_unsafe
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map())
                        {
                            let indices = ctx.operand(&indices.node)?;
                            ctx.flush(&mut stmts, line);
                            stmts.push(Statement {
                                op: Op::DistinctIndices,
                                line,
                                lhs: indices,
                                variant: kind,
                                ..Default::default()
                            });
                        }
                    }
                }
                // `CStr::from_bytes_with_nul_unchecked` in the crate's `unsafe`
                // code: the safety contract is a single trailing nul and no
                // other, which core compiles out of the runtime body.
                if let [bytes] = &args[..] {
                    if ctx.user_unsafe
                        && !term
                            .source_info
                            .span
                            .in_external_macro(tcx.sess.source_map())
                        && krate == "core"
                        && name
                            .as_str()
                            .ends_with("CStr::from_bytes_with_nul_unchecked")
                    {
                        let bytes = ctx.operand(&bytes.node)?;
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::NulTerminated,
                            line,
                            lhs: bytes,
                            rhs: ctx.slot(index, vec![]),
                            ..Default::default()
                        });
                    }
                }
                // The layout of `T` for the raw-pointer methods below.
                let element_layout = |fn_args: ty::GenericArgsRef<'tcx>| {
                    let env = ty::TypingEnv::fully_monomorphized();
                    tcx.layout_of(env.as_query_input(fn_args.type_at(0)))
                        .or_else(|_| ctx.fail(term.source_info.span, "layout"))
                };
                // `assume_init_ref` and its siblings on a slice in the crate's
                // `unsafe` code: core's bodies only cast the pointer, so a caller
                // that reads no element would break their contract unnoticed. A `T` of
                // size zero has no byte to initialise.
                if let [slice] = &args[..] {
                    if ctx.user_unsafe
                        && !term
                            .source_info
                            .span
                            .in_external_macro(tcx.sess.source_map())
                        && assume_init_slice(tcx, id, fn_args)
                        && !element_layout(fn_args)?.is_zst()
                    {
                        let lhs = ctx.operand(&slice.node)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::InitialisedSlice,
                            line,
                            lhs,
                            ..Default::default()
                        });
                    }
                }
                // `assume_init` of a `Box`, `Rc` or `Arc` in the crate's `unsafe` code:
                // alloc's bodies only retype the pointer. The contents must be
                // initialised: those of a slice are asserted to be, others are read.
                if let ([owner], true, Some(contents)) =
                    (&args[..], ctx.user_unsafe, assume_init_owner(tcx, id))
                {
                    let span = term.source_info.span;
                    let element = fn_args.type_at(0);
                    let layout = element_layout(fn_args)?;
                    let owned = match owner.node.ty(&body.local_decls, tcx).kind() {
                        ty::Adt(_, args) => args.type_at(0),
                        _ => return ctx.fail(span, "assume_init"),
                    };
                    let slice = owned.is_slice();
                    let (local, mut projection) = ctx.operand_place(&owner.node)?;
                    projection.extend(contents);
                    if !slice {
                        // `MaybeUninit.value: ManuallyDrop`, `ManuallyDrop.value:
                        // MaybeDangling`, `MaybeDangling.0`.
                        projection.extend([Projection::Field(0); 3]);
                        let value = ctx.slot(local, projection);
                        ctx.push_validity(value, element, false)?;
                        ctx.build(element, 0, Op::Use, value)
                            .map_or_else(|| ctx.fail(span, "assume_init"), Ok)?;
                    } else if layout.is_uninhabited() {
                        return ctx.fail(span, "unsafe call");
                    } else if !layout.is_zst() {
                        let pointer = Ty::new_imm_ptr(tcx, owned);
                        let lhs = ctx
                            .build(pointer, 0, Op::Ref, ctx.slot(local, projection))
                            .map_or_else(|| ctx.fail(span, "assume_init"), Ok)?;
                        ctx.pending.borrow_mut().push(Statement {
                            op: Op::InitialisedSlice,
                            lhs,
                            ..Default::default()
                        });
                    }
                    ctx.flush(&mut stmts, line);
                }
                // `ManuallyDrop::drop` in the crate's `unsafe` code: the value must be live and
                // aligned, though its drop glue may not read it. The reference to it is
                // checked, as `ValidValue` skips one to a struct with an unsized tail.
                if let ([slot], true, "std::mem::ManuallyDrop::<T>::drop") =
                    (&args[..], ctx.user_unsafe, name.as_str())
                {
                    let span = term.source_info.span;
                    let value = fn_args.type_at(0);
                    let (local, mut projection) = ctx.operand_place(&slot.node)?;
                    // `ManuallyDrop.value: MaybeDangling`, then `MaybeDangling.0` unless that
                    // is a slice, which a struct of only it is lowered as.
                    projection.extend([Projection::Deref, Projection::Field(0)]);
                    if value.is_sized(tcx, env) || value.is_trait() {
                        projection.push(Projection::Field(0));
                    } else if !value.is_slice() && !value.is_str() {
                        return ctx.fail(span, "unsafe call");
                    }
                    let reference = Ty::new_mut_ref(tcx, tcx.lifetimes.re_erased, value);
                    let checked = ctx
                        .build(reference, 0, Op::Ref, ctx.slot(local, projection))
                        .map_or_else(|| ctx.fail(span, "unsafe call"), Ok)?;
                    ctx.push_validity(checked, reference, false)?;
                    ctx.flush(&mut stmts, line);
                }
                // `downcast_unchecked` and its siblings in the crate's `unsafe` code: std
                // compiles out the `debug_assert!` of their contract, that the
                // value is of type `T`. The vtable tag names that type.
                if let ([receiver], true, true) =
                    (&args[..], ctx.user_unsafe, downcast_unchecked(tcx, id))
                {
                    let span = term.source_info.span;
                    let t = receiver.node.ty(&body.local_decls, tcx);
                    let (object, value) = match t.kind() {
                        ty::Adt(owner, owner_args) => {
                            let object = owner_args.type_at(0);
                            let (local, mut projection) = ctx.operand_place(&receiver.node)?;
                            projection.extend(
                                owner_contents(tcx, owner.did())
                                    .map_or_else(|| ctx.fail(span, "unsafe call"), Ok)?,
                            );
                            let place = ctx.slot(local, projection);
                            let pointer = Ty::new_imm_ptr(tcx, object);
                            let value = ctx
                                .build(pointer, 0, Op::Ref, place)
                                .map_or_else(|| ctx.fail(span, "unsafe call"), Ok)?;
                            (object, value)
                        }
                        ty::Ref(_, object, _) => (*object, ctx.operand(&receiver.node)?),
                        _ => return ctx.fail(span, "unsafe call"),
                    };
                    let object = tcx.erase_and_anonymize_regions(object);
                    // The allocator, an argument of the impl, comes before `T`.
                    let concrete = fn_args
                        .types()
                        .last()
                        .map_or_else(|| ctx.fail(span, "unsafe call"), Ok)?;
                    let concrete = tcx.erase_and_anonymize_regions(concrete);
                    let tag = ctx.types.borrow_mut().reserve_tag(tcx, object, concrete);
                    ctx.flush(&mut stmts, line);
                    stmts.push(Statement {
                        op: Op::HasTag,
                        line,
                        lhs: value,
                        rhs: FfiOperand::bits(Type::U64, tag as u128),
                        ..Default::default()
                    });
                }
                // Every other pointer to the value must have its exact type.
                if ctx.user_unsafe && rc_get_mut_unchecked(tcx, id, fn_args) {
                    ctx.share_write(fn_args.type_at(0), term.source_info.span);
                }
                // `Rc::from_raw` and the other raw-pointer methods of `Rc` and `Arc` take
                // the data pointer of an `RcInner<T>` (`repr(C)`: two counts,
                // then the value), which alloc's body does not check. An `Rc`
                // is valid only while the strong count is not zero; a `Weak` is then too.
                if let [pointer, ..] = &args[..] {
                    if ctx.user_unsafe && rc_raw_method(tcx, id, fn_args) {
                        let layout = element_layout(fn_args)?;
                        let align = layout.align.abi.bytes().max(8);
                        let offset = 16u64.next_multiple_of(layout.align.abi.bytes());
                        let mut pointer = ctx.operand(&pointer.node)?;
                        let size = if layout.is_sized() {
                            let size = (offset + layout.size.bytes()).next_multiple_of(align);
                            FfiOperand::bits(Type::U64, size.into())
                        } else {
                            let slice = fn_args.type_at(0);
                            let size = ctx.size_with_tail(slice, pointer, offset, align);
                            let bytes = Ty::new_imm_ptr(tcx, tcx.types.u8);
                            let thin = ctx.build(bytes, 0, Op::Cast, pointer);
                            let (Some(size), Some(thin)) = (size, thin) else {
                                return ctx.fail(term.source_info.span, "call");
                            };
                            pointer = thin;
                            size
                        };
                        let shared = ctx.empty_arc(id, layout.size.bytes(), offset);
                        let operands = [&[size], &shared[..]].concat().into_boxed_slice();
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::RcRaw,
                            line,
                            lhs: pointer,
                            rhs: FfiOperand::bits(Type::U64, align.into()),
                            variant: offset as usize,
                            operands: Slice::from_slice(&operands),
                            ..Default::default()
                        });
                        ctx.arena.borrow_mut().operands.push(operands);
                        if !tcx.def_path_str(id).contains("::Weak::") {
                            stmts.push(Statement {
                                op: Op::RcStrong,
                                line,
                                lhs: pointer,
                                variant: offset as usize,
                                ..Default::default()
                            });
                        }
                    }
                }
                // `Box::from_raw` takes the pointer `into_raw` returned: the
                // start of a heap object of the value's size and alignment, or, for
                // a value of no bytes, any aligned address that is not null, which
                // `NonNull` checks. No box of a `T` without values is valid.
                if let [pointer, ..] = &args[..] {
                    if ctx.user_unsafe && box_from_raw(tcx, id, fn_args) {
                        let layout = element_layout(fn_args)?;
                        let boxed = fn_args.type_at(0);
                        let non_null = !pointer.node.ty(&body.local_decls, tcx).is_raw_ptr();
                        if layout.is_uninhabited() {
                            let (local, mut projection) = ctx.operand_place(&pointer.node)?;
                            projection.extend(non_null.then_some(Projection::Field(0)));
                            projection.push(Projection::Deref);
                            ctx.push_validity(ctx.slot(local, projection), boxed, false)?;
                        }
                        let pointer = if non_null {
                            let (local, mut projection) = ctx.operand_place(&pointer.node)?;
                            projection.push(Projection::Field(0));
                            let field = ctx.slot(local, projection);
                            ctx.build(Ty::new_imm_ptr(tcx, boxed), 0, Op::Use, field)
                                .map_or_else(|| ctx.fail(term.source_info.span, "type"), Ok)?
                        } else {
                            ctx.operand(&pointer.node)?
                        };
                        let (pointer, size) = if layout.is_sized() {
                            let size = FfiOperand::bits(Type::U64, layout.size.bytes().into());
                            (pointer, size)
                        } else {
                            let bytes = Ty::new_imm_ptr(tcx, tcx.types.u8);
                            let size = ctx.slice_tail_size(boxed, pointer);
                            let thin = ctx.build(bytes, 0, Op::Cast, pointer);
                            let (Some(thin), Some(size)) = (thin, size) else {
                                return ctx.fail(term.source_info.span, "call");
                            };
                            (thin, size)
                        };
                        ctx.flush(&mut stmts, line);
                        if layout.is_zst() || !layout.is_sized() {
                            let check = aligned(pointer, layout.align.abi);
                            stmts.push(Statement { line, ..check });
                        }
                        if !layout.is_zst() {
                            let operands = vec![size].into_boxed_slice();
                            stmts.push(Statement {
                                op: Op::BoxRaw,
                                line,
                                lhs: pointer,
                                rhs: FfiOperand::bits(Type::U64, layout.align.abi.bytes().into()),
                                operands: Slice::from_slice(&operands),
                                ..Default::default()
                            });
                            ctx.arena.borrow_mut().operands.push(operands);
                        }
                    }
                }
                // `Vec::from_raw_parts` takes the parts of another `Vec`, or an
                // allocation made for one: alloc's body checks only that the
                // pointer is not null and that the length fits the capacity.
                if let [pointer, _, capacity] = &args[..] {
                    if ctx.user_unsafe && vec_from_raw_parts(tcx, id) {
                        let layout = element_layout(fn_args)?;
                        let pointer = ctx.operand(&pointer.node)?;
                        let capacity = ctx.operand(&capacity.node)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::VecRaw,
                            line,
                            lhs: pointer,
                            rhs: capacity,
                            overflow: layout.size.bytes() as usize,
                            variant: layout.align.abi.bytes() as usize,
                            ..Default::default()
                        });
                    }
                }
                // `as_ref` and `as_mut` of a raw slice pointer: the reference
                // is valid only if the whole range is, as for `from_raw_parts`.
                if let [receiver] = &args[..] {
                    if ctx.user_unsafe
                        && matches!(name.as_str().rsplit("::").next(), Some("as_ref" | "as_mut"))
                        && krate == "core"
                        && matches!(receiver.node.ty(&body.local_decls, tcx).kind(),
                            ty::RawPtr(pointee, _) if pointee.is_slice() || pointee.is_str())
                    {
                        let slice = ctx.operand(&receiver.node)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::ValidRange,
                            line,
                            lhs: slice.clone(),
                            rhs: slice,
                            ..Default::default()
                        });
                    }
                }
                match (krate, name.as_str(), &args[..], target) {
                    // The first use of a macOS `Mutex` allocates its `pthread_mutex_t`.
                    // Its destructor frees it, unless a forgotten guard left it locked.
                    ("std", "std::sys::sync::once_box::OnceBox::<T>::get_or_init", [once, _], Some(target))
                    | ("core", "std::ops::Drop::drop", [once], Some(target))
                        if pthread_mutex_of(tcx, once.node.ty(&body.local_decls, tcx)).is_some() =>
                    {
                        let mutex = pthread_mutex_of(tcx, once.node.ty(&body.local_decls, tcx)).unwrap();
                        let model = if args.len() == 1 { "drop" } else { "get_or_init" };
                        let slot = Ty::new_mut_ref(tcx, tcx.lifetimes.re_erased, Ty::new_mut_ptr(tcx, mutex));
                        let span = term.source_info.span;
                        let once = ctx.build(slot, 0, Op::Cast, ctx.operand(&once.node)?);
                        let (Some(once), Some(model)) =
                            (once, runtime_item(tcx, &["locks", model]))
                        else {
                            return ctx.fail(span, "call");
                        };
                        let args = tcx.mk_args(&[mutex.into()]);
                        call_args.push(once);
                        t.op = Op::Call;
                        t.dst = ctx.local(*destination)?;
                        t.callee = ctx.function_index(ty::Instance::new_raw(model, args), span)?;
                        t.target = target.as_usize();
                    }
                    // `*mut T::mask`, which macOS's `RwLock` applies to a node of its
                    // queue of waiting threads.
                    ("core", "std::intrinsics::ptr_mask", [_, _], _) if ctx.in_rwlock() => {
                        t.op = Op::Unreachable;
                    }
                    ("esbmc", nondet, [], Some(target)) if nondet.starts_with("esbmc::any_") => {
                        t.op = Op::Nondet;
                        t.dst = ctx.local(*destination)?;
                        t.target = target.as_usize();
                    }
                    (_, _, [], Some(target)) if mem_zeroed(tcx, id) && zero_valid(tcx, fn_args.type_at(0)) => {
                        t.op = Op::Zero;
                        t.dst = ctx.local(*destination)?;
                        t.target = target.as_usize();
                    }
                    ("core", "core::slice::<impl [T]>::len", [arg], Some(target)) => {
                        t.op = Op::Length;
                        t.dst = ctx.local(*destination)?;
                        t.arg = ctx.operand(&arg.node)?;
                        t.target = target.as_usize();
                    }
                    (_, _, [lhs, rhs], Some(target)) if scalar_slice_eq(tcx, id, fn_args) => {
                        // `raw_eq` takes references to arrays, compared as
                        // slices of them.
                        let slice = |o: &Operand<'tcx>| {
                            let operand = ctx.operand(o)?;
                            let ty::Ref(_, pointee, _) = o.ty(&body.local_decls, tcx).kind() else {
                                return Ok(operand);
                            };
                            let &ty::Array(element, _) = pointee.kind() else {
                                return Ok(operand);
                            };
                            let reference = Ty::new_imm_ref(
                                tcx,
                                tcx.lifetimes.re_erased,
                                Ty::new_slice(tcx, element),
                            );
                            ctx.build(reference, 0, Op::Unsize, operand)
                                .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)
                        };
                        t.op = Op::SliceEq;
                        t.dst = ctx.local(*destination)?;
                        t.arg = slice(&lhs.node)?;
                        call_args.push(slice(&rhs.node)?);
                        // The loop index.
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        call_args.push(ctx.slot(index, vec![]));
                        t.target = target.as_usize();
                    }
                    (
                        "esbmc",
                        "esbmc::collections::drops_visibly"
                        | "esbmc::moving_collections::drops_visibly"
                        | "esbmc::hashed_collections::drops_visibly"
                        | "esbmc::moving_hashed_collections::drops_visibly",
                        [],
                        Some(target),
                    ) => {
                        let visible = implements(tcx, receiver, &[tcx.lang_items().drop_trait()]);
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::Use,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: FfiOperand::bits(Type::Boolean, visible.into()),
                            ..Default::default()
                        });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // The closure's captures borrow what the loop writes; its
                    // environment is copied as MIR ends the original's lifetime
                    // before the loop.
                    ("esbmc", "esbmc::loop_invariant", [invariant], Some(target)) => {
                        let span = term.source_info.span;
                        let &ty::Closure(def, args) = receiver.kind() else {
                            return ctx.fail(span, "loop invariant that is not a closure");
                        };
                        let reference = Ty::new_imm_ref(tcx, tcx.lifetimes.re_erased, receiver);
                        let environment = ctx.operand(&invariant.node)?;
                        let environment = ctx
                            .build(receiver, 0, Op::Use, environment)
                            .and_then(|copy| ctx.build(reference, 0, Op::Ref, copy));
                        let (Some(environment), Some(holds)) =
                            (environment, ctx.temp(tcx.types.bool, 0))
                        else {
                            return ctx.fail(span, "loop invariant");
                        };
                        // The shared pass evaluates again what assigns such names.
                        ctx.temps.borrow_mut()[holds - ctx.first_temp].name =
                            format!("invariant${holds}");
                        call_args.push(environment);
                        t.op = Op::LoopInvariant;
                        t.dst = ctx.slot(holds, vec![]);
                        t.callee = ctx.function_index(ty::Instance::new_raw(def, args), span)?;
                        t.target = target.as_usize();
                    }
                    ("esbmc", "esbmc::same_object", [a, b], Some(target)) => {
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::SameObject,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: ctx.operand(&a.node)?,
                            rhs: ctx.operand(&b.node)?,
                            ..Default::default()
                        });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    ("esbmc", clause @ ("esbmc::requires" | "esbmc::ensures"), [condition], Some(target)) => {
                        let span = term.source_info.span;
                        if !condition.node.ty(&body.local_decls, tcx).is_closure() {
                            return ctx.fail(span, "contract clause that is not a closure");
                        }
                        let Some(holds) = ctx.temp(tcx.types.bool, 0) else {
                            return ctx.fail(span, "contract clause");
                        };
                        for parameter in 1..=body.arg_count {
                            let parameter = rustc_middle::mir::Local::from_usize(parameter);
                            call_args.push(ctx.local(parameter.into())?);
                        }
                        t.op = Op::Requires;
                        if clause == "esbmc::ensures" {
                            t.op = Op::Ensures;
                            call_args.push(ctx.local(RETURN_PLACE.into())?);
                        }
                        t.dst = ctx.slot(holds, vec![]);
                        // `lower` takes the function of the clause from its caller's index.
                        let clause = (ty::Instance::new_raw(id, fn_args), index, None);
                        let mut ids = ctx.ids.borrow_mut();
                        // The type of its closure is what tells a clause from the others.
                        if ids.contains(&clause) {
                            return ctx.fail(span, "second contract clause of one closure type");
                        }
                        t.callee = ids.len();
                        ids.push(clause);
                        t.target = target.as_usize();
                    }
                    ("esbmc", "esbmc::assume", [arg], Some(target)) => {
                        t.op = Op::Assume;
                        t.arg = ctx.operand(&arg.node)?;
                        t.target = target.as_usize();
                    }
                    ("core", "core::panicking::assert_failed", [kind, _, _, arguments], None) => {
                        // core's optimised MIR keeps `AssertKind::Eq` and `None`
                        // as constants.
                        let operator = match &kind.node {
                            Operand::Move(p) if p.projection.is_empty() => {
                                match metadata[p.local.as_usize()].as_deref() {
                                    Some("Eq") => Some("=="),
                                    Some("Ne") => Some("!="),
                                    _ => None,
                                }
                            }
                            Operand::Constant(k) => ctx.assert_kind(k),
                            _ => None,
                        };
                        let text = match &arguments.node {
                            Operand::Move(p) if p.projection.is_empty() => {
                                Some(metadata[p.local.as_usize()].clone())
                            }
                            Operand::Constant(a) if ctx.none_constant(a) => Some(None),
                            _ => None,
                        };
                        let (Some(operator), Some(text)) = (operator, text) else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        t.op = Op::Panic;
                        message = format!("assertion `left {operator} right` failed");
                        if let Some(text) = &text {
                            message = format!("{message}: {text}");
                        }
                    }
                    // `format_args!`: only the template shapes the message.
                    (_, _, _, Some(target))
                        if ctx.locals[destination.local.as_usize()].0 == METADATA
                            && destination.projection.is_empty()
                            && tcx.impl_of_assoc(id).is_some_and(|i| {
                                panic_metadata(
                                    tcx,
                                    tcx.type_of(i).instantiate_identity().skip_normalization(),
                                )
                            }) =>
                    {
                        let arguments = matches!(
                            destination.ty(&body.local_decls, tcx).ty.kind(),
                            ty::Adt(def, _) if tcx.is_lang_item(def.did(), LangItem::FormatArguments)
                        );
                        // A `fmt::Argument` carries no message.
                        if arguments {
                            let text = match (tcx.item_name(id).as_str(), &args[..]) {
                                ("new", [template, _]) => format_message(tcx, body, &template.node),
                                ("from_str" | "from_str_nonconst", [text]) => {
                                    constant_str(tcx, &text.node)
                                }
                                _ => None,
                            };
                            let Some(text) = text else {
                                return ctx.fail(term.source_info.span, "panic message");
                            };
                            metadata[destination.local.as_usize()] = Some(text);
                        }
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `panic!("{}", x)`; x only shapes the message.
                    (_, _, [_], None) if tcx.is_lang_item(id, LangItem::PanicDisplay) => {
                        t.op = Op::Panic;
                        message = "{}".into();
                    }
                    // A failed `assert_unsafe_precondition!` in core panics
                    // through `panic_nounwind_fmt`.
                    (_, callee, [arguments, ..], None)
                        if tcx.is_lang_item(id, LangItem::PanicFmt)
                            || callee == "core::panicking::panic_nounwind_fmt" =>
                    {
                        let Operand::Move(p) = &arguments.node else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        let Some(Some(text)) = (p.projection.is_empty()
                            && ctx.locals[p.local.as_usize()].0 == METADATA)
                            .then(|| metadata[p.local.as_usize()].clone())
                        else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        t.op = Op::Panic;
                        message = text;
                    }
                    // `ptr::copy_nonoverlapping` and `ptr::copy` called from the
                    // crate's `unsafe` code are lowered in place, with the
                    // non-overlap check (`copy` allows overlap) and a
                    // per-element copy that symex checks. The copies
                    // `core_copy` admits and every copy of
                    // zero-sized elements (no bytes) are lowered the same way;
                    // other pointees (a `Vec` growing with another alignment)
                    // keep the unmodelled statement: a modelled loop there
                    // leaves a path only the solver can rule out.
                    ("core", _, [src, dst, count], Some(target))
                        if (ctx.user_unsafe
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map())
                            || core_copy(
                                tcx,
                                body,
                                &src.node.ty(&body.local_decls, tcx),
                                &dst.node.ty(&body.local_decls, tcx),
                            )
                            || byteless_pointee(tcx, dst.node.ty(&body.local_decls, tcx)))
                            && matches!(
                                tcx.item_name(id).as_str(),
                                "copy_nonoverlapping" | "copy"
                            )
                            && thin_pointer(tcx, src.node.ty(&body.local_decls, tcx))
                            && thin_pointer(tcx, dst.node.ty(&body.local_decls, tcx)) =>
                    {
                        // The count, then the loop index that copies them.
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        let count = ctx.copy_count(&dst.node, &count.node)?;
                        let operands: Box<[FfiOperand]> =
                            Box::new([count, ctx.slot(index, vec![])]);
                        let (lhs, rhs) = (ctx.operand(&src.node)?, ctx.operand(&dst.node)?);
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: if tcx.item_name(id).as_str() == "copy" {
                                Op::CopyOverlapping
                            } else {
                                Op::CopyChecked
                            },
                            line,
                            lhs,
                            rhs,
                            operands: Slice::from_slice(&operands),
                            variant: ctx.pointee_align(&dst.node)?,
                            ..Default::default()
                        });
                        ctx.arena.borrow_mut().operands.push(operands);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `copy_to`, `copy_from` and their `_nonoverlapping` forms called
                    // from the crate's `unsafe` code: the same checked copy as
                    // `ptr::copy` and `ptr::copy_nonoverlapping`, from the receiver's
                    // raw pointer.
                    ("core", _, [this, other, count], Some(target))
                        if ctx.user_unsafe
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map())
                            && pointer_copy_method(tcx, id).is_some() =>
                    {
                        let (overlapping, from_this) = pointer_copy_method(tcx, id).unwrap();
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        let count = ctx.copy_count(&this.node, &count.node)?;
                        let align = ctx.pointee_align(&this.node)?;
                        let operands: Box<[FfiOperand]> =
                            Box::new([count, ctx.slot(index, vec![])]);
                        let (this, other) =
                            (ctx.raw_pointer(&this.node)?, ctx.raw_pointer(&other.node)?);
                        let (lhs, rhs) = if from_this {
                            (this, other)
                        } else {
                            (other, this)
                        };
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: if overlapping {
                                Op::CopyOverlapping
                            } else {
                                Op::CopyChecked
                            },
                            line,
                            lhs,
                            rhs,
                            operands: Slice::from_slice(&operands),
                            variant: align,
                            ..Default::default()
                        });
                        ctx.arena.borrow_mut().operands.push(operands);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `ptr::read_unaligned` and `ptr::write_unaligned` of an integer
                    // (on a raw pointer or a `NonNull`) called from the crate's
                    // `unsafe` code: byte-wise accesses
                    // that symex checks for null, dangling and out-of-bounds
                    // pointers; no alignment is required.
                    ("core", _, [pointer, ..], Some(target))
                        if ctx.user_unsafe
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map())
                            && matches!(
                                tcx.item_name(id).as_str(),
                                "read_unaligned" | "write_unaligned"
                            )
                            && thin_pointee(tcx, pointer.node.ty(&body.local_decls, tcx))
                                .is_some_and(|p| p.is_integral() && scalar(p).is_some()) =>
                    {
                        let read = tcx.item_name(id).as_str() == "read_unaligned";
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: if read {
                                Op::ReadUnaligned
                            } else {
                                Op::WriteUnaligned
                            },
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: ctx.raw_pointer(&pointer.node)?,
                            rhs: match &args[..] {
                                [_, value] => ctx.operand(&value.node)?,
                                _ => FfiOperand::default(),
                            },
                            ..Default::default()
                        });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `ptr::read_volatile` and `ptr::write_volatile` end in these
                    // intrinsics after core's aligned-and-non-null precondition.
                    // Without threads or devices a volatile access is an ordinary
                    // one: the dereference is checked by symex.
                    ("core", _, [pointer, rest @ ..], Some(target))
                        if tcx.intrinsic(id).is_some()
                            && matches!(
                                tcx.item_name(id).as_str(),
                                "volatile_load" | "volatile_store"
                            )
                            && thin_pointer(tcx, pointer.node.ty(&body.local_decls, tcx))
                            && rest.len()
                                == usize::from(tcx.item_name(id).as_str() == "volatile_store") =>
                    {
                        let (local, mut projection) = ctx.operand_place(&pointer.node)?;
                        projection.push(Projection::Deref);
                        let place = ctx.slot(local, projection);
                        let read = destination.ty(&body.local_decls, tcx).ty;
                        if rest.is_empty() {
                            ctx.push_validity(place, read, false)?;
                        }
                        let access = match rest {
                            [value] => Statement {
                                op: Op::Use,
                                line,
                                dst: ctx.destination(place, value.node.ty(&body.local_decls, tcx))?,
                                lhs: ctx.operand(&value.node)?,
                                ..Default::default()
                            },
                            _ => Statement {
                                op: Op::Use,
                                line,
                                dst: ctx.local(*destination)?,
                                lhs: place,
                                ..Default::default()
                            },
                        };
                        ctx.flush(&mut stmts, line);
                        stmts.push(access);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `ptr::drop_in_place` and `NonNull::drop_in_place` in the crate's
                    // `unsafe` code: the pointee must be valid for reads and writes and
                    // aligned, so it is read and written back through checked
                    // dereferences; drop glue, if any, then runs on it.
                    ("core", _, [pointer], Some(target))
                        if ctx.user_unsafe
                            && tcx.item_name(id).as_str() == "drop_in_place"
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map()) =>
                    {
                        let span = term.source_info.span;
                        let pointer_ty = pointer.node.ty(&body.local_decls, tcx);
                        let pointee = thin_pointee(tcx, pointer_ty)
                            .ok_or_else(|| "drop_in_place of a non-pointer".to_string())?;
                        let scratch = ctx
                            .temp(pointee, 0)
                            .map_or_else(|| ctx.fail(span, "call"), Ok)?;
                        let (local, mut projection) = ctx.operand_place(&pointer.node)?;
                        if !pointer_ty.is_raw_ptr() {
                            projection.push(Projection::Field(0));
                        }
                        projection.push(Projection::Deref);
                        let place = ctx.slot(local, projection);
                        let raw = ctx.raw_pointer(&pointer.node)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::Use,
                            line,
                            dst: ctx.slot(scratch, vec![]),
                            lhs: place.clone(),
                            variant: 1,
                            ..Default::default()
                        });
                        stmts.push(Statement {
                            op: Op::Use,
                            line,
                            dst: place,
                            lhs: ctx.slot(scratch, vec![]),
                            variant: 1,
                            ..Default::default()
                        });
                        let glue = ty::Instance::resolve_drop_in_place(tcx, pointee);
                        if matches!(glue.def, ty::InstanceKind::DropGlue(_, Some(_))) {
                            let unit = ctx
                                .temp(tcx.types.unit, 0)
                                .map_or_else(|| ctx.fail(span, "call"), Ok)?;
                            call_args.push(raw);
                            t.op = Op::Call;
                            t.dst = ctx.slot(unit, vec![]);
                            t.callee = ctx.function_index(glue, span)?;
                        } else {
                            t.op = Op::Goto;
                        }
                        t.target = target.as_usize();
                    }
                    // core's own `drop_in_place` of a pointee with no drop glue (a
                    // `vec::IntoIter` dropping its remaining elements) does nothing.
                    ("core", _, [_], Some(target))
                        if tcx.item_name(id).as_str() == "drop_in_place"
                            && fn_args.types().next().is_some_and(|pointee| {
                                !pointee.needs_drop(tcx, ty::TypingEnv::fully_monomorphized())
                            }) =>
                    {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // core's `drop_in_place` of a sized pointee or a slice with
                    // drop glue (`Rc::drop_slow` dropping its value, `Vec`
                    // dropping its elements) runs the glue on the pointer.
                    // A slice, whose elements are not checked, needs a library
                    // body.
                    ("core", _, [pointer], Some(target))
                        if tcx.item_name(id).as_str() == "drop_in_place"
                            && (ctx.entry.is_some()
                                || thin_pointee(tcx, pointer.node.ty(&body.local_decls, tcx))
                                    .is_some())
                            && dropped_pointee(tcx, pointer.node.ty(&body.local_decls, tcx))
                                .is_some_and(|pointee| {
                                    matches!(
                                        ty::Instance::resolve_drop_in_place(tcx, pointee).def,
                                        ty::InstanceKind::DropGlue(_, Some(_))
                                    )
                                }) =>
                    {
                        let span = term.source_info.span;
                        let pointee = dropped_pointee(tcx, pointer.node.ty(&body.local_decls, tcx))
                            .ok_or_else(|| "drop_in_place of a non-pointer".to_string())?;
                        let unit = ctx
                            .temp(tcx.types.unit, 0)
                            .map_or_else(|| ctx.fail(span, "call"), Ok)?;
                        call_args.push(ctx.raw_pointer(&pointer.node)?);
                        t.op = Op::Call;
                        t.dst = ctx.slot(unit, vec![]);
                        t.callee = ctx.function_index(
                            ty::Instance::resolve_drop_in_place(tcx, pointee),
                            span,
                        )?;
                        t.target = target.as_usize();
                    }
                    // `ptr::swap`, `<*mut T>::swap` and `NonNull::swap` in the crate's
                    // `unsafe` code (core inlines `ptr::swap` into the last): the
                    // pointees are exchanged through a scratch local, as core's body
                    // copies them, but through checked dereferences.
                    ("core", _, [x, y], Some(target))
                        if ctx.user_unsafe
                            && !term
                                .source_info
                                .span
                                .in_external_macro(tcx.sess.source_map())
                            && tcx.item_name(id).as_str() == "swap"
                            && tcx.fn_sig(id).skip_binder().safety().is_unsafe()
                            && thin_pointee(tcx, x.node.ty(&body.local_decls, tcx)).is_some()
                            && x.node.ty(&body.local_decls, tcx)
                                == y.node.ty(&body.local_decls, tcx) =>
                    {
                        let pointee = thin_pointee(tcx, x.node.ty(&body.local_decls, tcx))
                            .ok_or_else(|| "swap of a non-pointer".to_string())?;
                        let scratch = ctx
                            .temp(pointee, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        let operands: Box<[FfiOperand]> = Box::new([ctx.slot(scratch, vec![])]);
                        let (lhs, rhs) = (ctx.raw_pointer(&x.node)?, ctx.raw_pointer(&y.node)?);
                        let layout = tcx
                            .layout_of(
                                ty::TypingEnv::fully_monomorphized().as_query_input(pointee),
                            )
                            .or_else(|_| ctx.fail(term.source_info.span, "layout"))?;
                        ctx.flush(&mut stmts, line);
                        if layout.is_zst() {
                            // Unlike `read` and `write`, not valid for null.
                            for pointer in [lhs, rhs] {
                                stmts.push(Statement {
                                    op: Op::NonNull,
                                    line,
                                    lhs: pointer,
                                    variant: 1,
                                    ..Default::default()
                                });
                                stmts.push(Statement {
                                    line,
                                    ..aligned(pointer, layout.align.abi)
                                });
                            }
                        } else {
                            stmts.push(Statement {
                                op: Op::SwapOverlapping,
                                line,
                                lhs,
                                rhs,
                                operands: Slice::from_slice(&operands),
                                ..Default::default()
                            });
                        }
                        ctx.arena.borrow_mut().operands.push(operands);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    ("core", _, [count, expected, new], Some(target))
                        if tcx
                            .intrinsic(id)
                            .is_some_and(|i| i.name.as_str() == "atomic_cxchgweak")
                            && ctx.retry_loop() == Some(RetryLoop::Arc) =>
                    {
                        let (exchange, unchanged) =
                            ctx.exchange_count([count, expected, new], *destination)?;
                        ctx.flush(&mut stmts, line);
                        stmts.extend(exchange.map(|s| Statement { line, ..s }));
                        t.op = Op::Assert;
                        t.arg = unchanged;
                        t.expected = 1;
                        t.target = target.as_usize();
                        message = "count of an Arc changed by another thread".into();
                    }
                    ("core", _, [_, ..], Some(target))
                        if tcx
                            .intrinsic(id)
                            .is_some_and(|i| i.name.as_str().starts_with("atomic_")) =>
                    {
                        let atomic = ctx.atomic(
                            tcx.item_name(id).as_str(),
                            fn_args,
                            args,
                            *destination,
                            term.source_info.span,
                        )?;
                        ctx.flush(&mut stmts, line);
                        stmts.extend(atomic.into_iter().map(|s| Statement { line, ..s }));
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // The size and alignment of a value that is or ends in a `dyn`
                    // depend on its tag: `dispatch_layout` selects them.
                    ("core", _, [pointer], Some(target))
                        if dyn_layout_intrinsic(tcx, ty::InstanceKind::Intrinsic(id))
                            && (fn_args.type_at(0).is_trait()
                                || dyn_tail(tcx, fn_args.type_at(0)).is_some()) =>
                    {
                        let instance = ty::Instance {
                            def: ty::InstanceKind::Intrinsic(id),
                            args: fn_args,
                        };
                        t.op = Op::Call;
                        t.dst = ctx.local(*destination)?;
                        t.callee = ctx.function_index(instance, term.source_info.span)?;
                        t.target = target.as_usize();
                        call_args.push(ctx.operand(&pointer.node)?);
                    }
                    // Intrinsics with a defined result: cold_path does
                    // nothing, likely, unlikely and black_box return their argument,
                    // is_val_statically_known may always return false,
                    // saturating_add/sub clamp, and the float intrinsics are
                    // IEEE 754 operations with one correctly rounded result.
                    ("core", _, _, Some(target))
                        if (tcx.intrinsic(id).is_some() && resolved.is_none())
                            || hint_select_unpredictable(tcx, id) =>
                    {
                        let constant = |ty| FfiOperand {
                            ty,
                            ..Default::default()
                        };
                        let unit = constant(Type::Unit);
                        let mut operands: Box<[FfiOperand]> = Box::default();
                        let name = tcx.item_name(id);
                        let (op, lhs, rhs) = match (name.as_str(), &args[..]) {
                            // Without threads a fence orders nothing.
                            ("cold_path" | "atomic_fence" | "atomic_singlethreadfence", []) => {
                                (Op::Use, unit, unit)
                            }
                            // For an inhabited type the check passes; an uninhabited
                            // one panics, which stays rejected.
                            ("assert_inhabited", [])
                                if tcx
                                    .layout_of(
                                        ty::TypingEnv::fully_monomorphized()
                                            .as_query_input(fn_args.type_at(0)),
                                    )
                                    .is_ok_and(|layout| !layout.is_uninhabited()) =>
                            {
                                (Op::Use, unit, unit)
                            }
                            // The leading or trailing zeros of the bit pattern; a signed
                            // operand counts as its unsigned counterpart.
                            ("ctlz" | "ctlz_nonzero" | "cttz" | "cttz_nonzero", [arg])
                                if arg.node.ty(&body.local_decls, tcx).is_integral()
                                    && scalar(arg.node.ty(&body.local_decls, tcx)).is_some() =>
                            {
                                let op = match name.as_str() {
                                    "ctlz" => Op::Ctlz,
                                    "ctlz_nonzero" => Op::CtlzNonzero,
                                    "cttz" => Op::Cttz,
                                    _ => Op::CttzNonzero,
                                };
                                (op, ctx.operand(&arg.node)?, unit)
                            }
                            ("ctpop" | "bswap" | "bitreverse", [arg])
                                if arg.node.ty(&body.local_decls, tcx).is_integral()
                                    && scalar(arg.node.ty(&body.local_decls, tcx)).is_some() =>
                            {
                                let op = match name.as_str() {
                                    "ctpop" => Op::Ctpop,
                                    "bswap" => Op::Bswap,
                                    _ => Op::Bitreverse,
                                };
                                (op, ctx.operand(&arg.node)?, unit)
                            }
                            ("rotate_left" | "rotate_right", [x, n])
                                if x.node.ty(&body.local_decls, tcx).is_integral()
                                    && scalar(x.node.ty(&body.local_decls, tcx)).is_some() =>
                            {
                                let op = if name.as_str() == "rotate_left" {
                                    Op::RotateLeft
                                } else {
                                    Op::RotateRight
                                };
                                (op, ctx.operand(&x.node)?, ctx.operand(&n.node)?)
                            }
                            // Division, remainder and exact division of integers whose
                            // divisor is nonzero (and whose remainder is zero for
                            // `exact_div`); the lowering asserts it.
                            ("exact_div" | "unchecked_div" | "unchecked_rem", [x, y])
                                if x.node.ty(&body.local_decls, tcx).is_integral()
                                    && scalar(x.node.ty(&body.local_decls, tcx)).is_some() =>
                            {
                                let op = match name.as_str() {
                                    "exact_div" => Op::ExactDiv,
                                    "unchecked_div" => Op::UncheckedDiv,
                                    _ => Op::UncheckedRem,
                                };
                                (op, ctx.operand(&x.node)?, ctx.operand(&y.node)?)
                            }
                            // `f32::to_int_unchecked` and `f64::to_int_unchecked`: the
                            // lowering asserts that the value is finite and its
                            // truncation fits.
                            ("float_to_int_unchecked", [x])
                                if x.node.ty(&body.local_decls, tcx).is_floating_point()
                                    && destination.ty(&body.local_decls, tcx).ty.is_integral() =>
                            {
                                (Op::FloatToIntUnchecked, ctx.operand(&x.node)?, unit)
                            }
                            ("likely" | "unlikely" | "black_box", [arg]) => {
                                (Op::Use, ctx.operand(&arg.node)?, unit)
                            }
                            // `hint::select_unpredictable` and its intrinsic: the
                            // selected value. A scalar or thin pointer has no drop
                            // glue, so the other value needs no drop.
                            ("select_unpredictable", [cond, t, f])
                                if cond.node.ty(&body.local_decls, tcx).is_bool()
                                    && (scalar(t.node.ty(&body.local_decls, tcx)).is_some()
                                        || thin_pointer(tcx, t.node.ty(&body.local_decls, tcx))) =>
                            {
                                operands = Box::new([ctx.operand(&cond.node)?]);
                                (Op::Select, ctx.operand(&t.node)?, ctx.operand(&f.node)?)
                            }
                            ("is_val_statically_known", [_]) => {
                                (Op::Use, constant(Type::Boolean), unit)
                            }
                            // `offset_from` and `offset_from_unsigned` (after
                            // core checked `self >= origin`); the result's
                            // type picks the signedness.
                            ("ptr_offset_from" | "ptr_offset_from_unsigned", [a, b])
                                if thin_pointer(tcx, a.node.ty(&body.local_decls, tcx)) =>
                            {
                                (Op::OffsetFrom, ctx.operand(&a.node)?, ctx.operand(&b.node)?)
                            }
                            // `wrapping_add` and friends: pointer arithmetic with
                            // no precondition. A dereference of the result is
                            // checked against its object by symex.
                            ("arith_offset", [p, count])
                                if thin_pointer(tcx, p.node.ty(&body.local_decls, tcx))
                                    && count.node.ty(&body.local_decls, tcx) == tcx.types.isize =>
                            {
                                if zst_pointee(tcx, p.node.ty(&body.local_decls, tcx)) {
                                    (Op::Use, ctx.operand(&p.node)?, unit)
                                } else {
                                    (Op::Offset, ctx.operand(&p.node)?, ctx.operand(&count.node)?)
                                }
                            }
                            ("size_of_val" | "min_align_of_val" | "align_of_val", [ptr])
                                if slice_tail(tcx, fn_args.type_at(0)).is_some() =>
                            {
                                let pointee = fn_args.type_at(0);
                                let value = if name.as_str() == "size_of_val" {
                                    ctx.slice_tail_size(pointee, ctx.operand(&ptr.node)?)
                                } else {
                                    tcx.layout_of(env.as_query_input(pointee)).ok().map(|layout| {
                                        FfiOperand::bits(Type::U64, layout.align.abi.bytes().into())
                                    })
                                };
                                let value =
                                    value.map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                                (Op::Use, value, unit)
                            }
                            // The size and the alignment of the pointee: constant for a
                            // sized type, the element's for a slice, and 1 for `str`.
                            ("size_of_val" | "min_align_of_val" | "align_of_val", [ptr]) => {
                                let usize_type = scalar(tcx.types.usize).unwrap_or_default();
                                let pointee = ptr
                                    .node
                                    .ty(&body.local_decls, tcx)
                                    .builtin_deref(true)
                                    .ok_or_else(|| "size_of_val of a non-pointer".to_string())?;
                                let sized = pointee.is_sized(tcx, env);
                                let element = match *pointee.kind() {
                                    ty::Slice(element) => element,
                                    ty::Str => tcx.types.u8,
                                    _ if sized => pointee,
                                    _ => return ctx.fail(term.source_info.span, "call"),
                                };
                                let layout = tcx
                                    .layout_of(env.as_query_input(element))
                                    .map_err(|_| "layout".to_string())?;
                                if name.as_str() != "size_of_val" {
                                    let align = layout.align.abi.bytes() as u128;
                                    (Op::Use, FfiOperand::bits(usize_type, align), unit)
                                } else if sized {
                                    let size = layout.size.bytes() as u128;
                                    (Op::Use, FfiOperand::bits(usize_type, size), unit)
                                } else {
                                    let len = ctx
                                        .build(tcx.types.usize, 0, Op::Length, ctx.operand(&ptr.node)?)
                                        .map_or_else(
                                            || ctx.fail(term.source_info.span, "call"),
                                            Ok,
                                        )?;
                                    let size = layout.size.bytes() as u128;
                                    (Op::UncheckedMul, len, FfiOperand::bits(usize_type, size))
                                }
                            }
                            // `mem::swap`: two disjoint places of one type exchange values.
                            // As in `copy_count`: a swap of no bytes writes none.
                            ("typed_swap_nonoverlapping", [x, _])
                                if byteless_pointee(tcx, x.node.ty(&body.local_decls, tcx)) =>
                            {
                                (Op::Use, unit, unit)
                            }
                            ("typed_swap_nonoverlapping", [x, y])
                                if thin_pointer(tcx, x.node.ty(&body.local_decls, tcx))
                                    && x.node.ty(&body.local_decls, tcx)
                                        == y.node.ty(&body.local_decls, tcx) =>
                            {
                                let pointee = x
                                    .node
                                    .ty(&body.local_decls, tcx)
                                    .builtin_deref(true)
                                    .ok_or_else(|| "swap of a non-pointer".to_string())?;
                                // A typed copy, unlike that of `ptr::swap`: both values
                                // must be valid.
                                for pointer in [x, y] {
                                    let (local, mut projection) =
                                        ctx.operand_place(&pointer.node)?;
                                    projection.push(Projection::Deref);
                                    let value = ctx.slot(local, projection);
                                    ctx.push_validity(value, pointee, false)?;
                                }
                                let scratch = ctx
                                    .temp(pointee, 0)
                                    .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                                operands = Box::new([ctx.slot(scratch, vec![])]);
                                (
                                    Op::SwapNonoverlapping,
                                    ctx.operand(&x.node)?,
                                    ctx.operand(&y.node)?,
                                )
                            }
                            ("write_bytes", [pointer, value, count])
                                if thin_pointer(tcx, pointer.node.ty(&body.local_decls, tcx)) =>
                            {
                                // The count, then the loop index that fills them.
                                let index = ctx
                                    .temp(tcx.types.usize, 0)
                                    .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                                operands = Box::new([
                                    ctx.copy_count(&pointer.node, &count.node)?,
                                    ctx.slot(index, vec![]),
                                ]);
                                (
                                    Op::WriteBytes,
                                    ctx.operand(&pointer.node)?,
                                    ctx.operand(&value.node)?,
                                )
                            }
                            ("compare_bytes", [left, right, count])
                                if thin_pointer(tcx, left.node.ty(&body.local_decls, tcx))
                                    && thin_pointer(tcx, right.node.ty(&body.local_decls, tcx)) =>
                            {
                                // The byte count, then the loop index.
                                let index = ctx
                                    .temp(tcx.types.usize, 0)
                                    .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                                operands =
                                    Box::new([ctx.operand(&count.node)?, ctx.slot(index, vec![])]);
                                (
                                    Op::CompareBytes,
                                    ctx.operand(&left.node)?,
                                    ctx.operand(&right.node)?,
                                )
                            }
                            ("saturating_add", [a, b]) => (
                                Op::SaturatingAdd,
                                ctx.operand(&a.node)?,
                                ctx.operand(&b.node)?,
                            ),
                            ("saturating_sub", [a, b]) => (
                                Op::SaturatingSub,
                                ctx.operand(&a.node)?,
                                ctx.operand(&b.node)?,
                            ),
                            ("fabs", [x]) => (Op::FloatAbs, ctx.operand(&x.node)?, unit),
                            ("sqrtf32" | "sqrtf64", [x]) => (Op::Sqrt, ctx.operand(&x.node)?, unit),
                            (
                                "sinf32" | "sinf64" | "cosf32" | "cosf64" | "expf32" | "expf64"
                                | "exp2f32" | "exp2f64" | "logf32" | "logf64" | "log2f32"
                                | "log2f64" | "log10f32" | "log10f64",
                                [x],
                            ) => {
                                (Op::FloatEnclosure, ctx.operand(&x.node)?, unit)
                            }
                            ("powif32" | "powif64" | "powf32" | "powf64", [x, n]) => {
                                (Op::FloatEnclosure, ctx.operand(&x.node)?, ctx.operand(&n.node)?)
                            }
                            ("copysignf32" | "copysignf64", [x, y]) => {
                                (Op::CopySign, ctx.operand(&x.node)?, ctx.operand(&y.node)?)
                            }
                            ("minimum_number_nsz_f32" | "minimum_number_nsz_f64", [x, y]) => {
                                (Op::FloatMin, ctx.operand(&x.node)?, ctx.operand(&y.node)?)
                            }
                            ("maximum_number_nsz_f32" | "maximum_number_nsz_f64", [x, y]) => {
                                (Op::FloatMax, ctx.operand(&x.node)?, ctx.operand(&y.node)?)
                            }
                            (
                                "floorf32"
                                | "floorf64"
                                | "ceilf32"
                                | "ceilf64"
                                | "truncf32"
                                | "truncf64"
                                | "roundf32"
                                | "roundf64"
                                | "round_ties_even_f32"
                                | "round_ties_even_f64",
                                [x],
                            ) => (Op::RoundToIntegral, ctx.operand(&x.node)?, unit),
                            ("fmaf32" | "fmaf64", [..]) => {
                                operands = args
                                    .iter()
                                    .map(|a| ctx.operand(&a.node))
                                    .collect::<Result<_, _>>()?;
                                (Op::MulAdd, unit, unit)
                            }
                            _ => return ctx.fail(term.source_info.span, "call"),
                        };
                        // The ieee_floatt::rounding_modet of a rounding intrinsic.
                        let variant = match name.as_str() {
                            "arith_offset" if ctx.offset_near_object() => 2,
                            "roundf32" | "roundf64" => 1,
                            "ceilf32" | "ceilf64" => 2,
                            // FloatEnclosure: numbered as in rust_ffi.h.
                            "cosf32" | "cosf64" => 1,
                            "powif32" | "powif64" => 2,
                            "expf32" | "expf64" => 3,
                            "exp2f32" | "exp2f64" => 4,
                            "logf32" | "logf64" => 5,
                            "log2f32" | "log2f64" => 6,
                            "log10f32" | "log10f64" => 7,
                            "powf32" | "powf64" => 8,
                            "floorf32" | "floorf64" => 3,
                            "truncf32" | "truncf64" => 4,
                            _ => 0,
                        };
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs,
                            rhs,
                            operands: Slice::from_slice(&operands),
                            variant,
                            ..Default::default()
                        });
                        ctx.arena.borrow_mut().operands.push(operands);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // A box of a zero-sized value allocates nothing: it holds
                    // the pointer `NonNull::dangling` returns.
                    ("alloc", _, [_], Some(target))
                        if tcx.is_diagnostic_item(rustc_span::sym::box_new, id)
                            && boxed(tcx, destination.ty(&body.local_decls, tcx).ty)
                                .is_some_and(|inner| zero_sized(tcx, inner)) =>
                    {
                        let layout = tcx
                            .layout_of(env.as_query_input(fn_args.type_at(0)))
                            .map_err(|_| ())
                            .or_else(|_| ctx.fail(term.source_info.span, "layout"))?;
                        let (dst, mut projection) = ctx.place(*destination)?;
                        projection.extend(BOX_POINTER);
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::Dangling,
                            line,
                            dst: ctx.slot(dst, projection),
                            lhs: FfiOperand::bits(Type::U64, layout.align.abi.bytes().into()),
                            ..Default::default()
                        });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // alloc's body allocates through raw pointers; the C++ side
                    // allocates the box's object and moves the value into it.
                    ("alloc", _, [value], Some(target))
                        if tcx.is_diagnostic_item(rustc_span::sym::box_new, id)
                            && boxed(tcx, destination.ty(&body.local_decls, tcx).ty).is_some() =>
                    {
                        let (dst, mut projection) = ctx.place(*destination)?;
                        projection.extend(BOX_POINTER);
                        t.op = Op::BoxNew;
                        t.otherwise = extent(tcx, fn_args.type_at(0));
                        call_args.extend(heap_layout(tcx, fn_args.type_at(0)).into_iter().flatten());
                        t.dst = ctx.slot(dst, projection);
                        t.arg = ctx.operand(&value.node)?;
                        t.target = target.as_usize();
                    }
                    // A node of a `BTreeMap`. alloc's body allocates bytes, through
                    // which symex would not fold a node's length and height.
                    ("alloc", "std::boxed::Box::<T, A>::new_uninit_in", [_], Some(target))
                        if btree_item(tcx, body.source.def_id())
                            && boxed(tcx, destination.ty(&body.local_decls, tcx).ty).is_some() =>
                    {
                        let (dst, mut projection) = ctx.place(*destination)?;
                        projection.extend(BOX_POINTER);
                        t.op = Op::BoxNew;
                        t.expected = 1;
                        t.otherwise = extent(tcx, fn_args.type_at(0));
                        call_args.extend(heap_layout(tcx, fn_args.type_at(0)).into_iter().flatten());
                        t.dst = ctx.slot(dst, projection);
                        t.target = target.as_usize();
                    }
                    // The node of a `LinkedList`: a `Box<T, &Global>`, made as
                    // `Box::new` makes a `Box<T>`, and its allocator. A call in
                    // the crate runs alloc's body.
                    ("alloc", "std::boxed::Box::<T, A>::new_in", [value, allocator], Some(target))
                        if !body.source.def_id().is_local()
                            && freed_globally(tcx, destination.ty(&body.local_decls, tcx).ty)
                                .is_some() =>
                    {
                        let (dst, projection) = ctx.place(*destination)?;
                        let field = |path: &[Projection]| {
                            ctx.slot(dst, [&projection[..], path].concat())
                        };
                        let lhs = ctx.operand(&allocator.node)?;
                        t.arg = ctx.operand(&value.node)?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            line,
                            dst: field(&[Projection::Field(1)]),
                            lhs,
                            ..Default::default()
                        });
                        t.op = Op::BoxNew;
                        t.otherwise = extent(tcx, fn_args.type_at(0));
                        call_args.extend(heap_layout(tcx, fn_args.type_at(0)).into_iter().flatten());
                        t.dst = field(&BOX_POINTER);
                        t.target = target.as_usize();
                    }
                    // A drop shim drops a box's contents before calling its
                    // destructor, which only frees the allocation. That of an
                    // unsized pointee is alloc's own.
                    ("core", _, [boxed_ref], Some(target))
                        if tcx.is_lang_item(tcx.parent(id), LangItem::Drop)
                            && freed_globally(tcx, receiver)
                                .is_some_and(|inner| inner.is_sized(tcx, env)) =>
                    {
                        call_args.extend(box_layout(tcx, receiver).into_iter().flatten());
                        let (local, mut projection) = ctx.operand_place(&boxed_ref.node)?;
                        projection.push(Projection::Deref);
                        projection.extend(BOX_POINTER);
                        t.op = free_op(tcx, receiver);
                        t.arg = ctx.slot(local, projection);
                        t.target = target.as_usize();
                    }
                    // `hint::spin_loop` ends in the x86 `pause` instruction or the arm64
                    // `isb` barrier, neither with an effect on the program state.
                    ("core", _, [] | [_], Some(target))
                        if tcx.is_foreign_item(id)
                            && matches!(tcx.item_name(id).as_str(), "pause" | "isb") =>
                    {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                        // `Arc::downgrade` waits for another thread to unlock the count.
                        if ctx.retry_loop() == Some(RetryLoop::Arc) {
                            t.op = Op::Panic;
                            message = "deadlock: Arc locked by the current thread".into();
                        }
                    }
                    // A process abort ends the run abnormally, so a path that
                    // reaches one is reported as a failure.
                    ("core", "std::intrinsics::abort", [], None)
                    | ("std", "std::process::abort", [], None)
                        if !id.is_local() =>
                    {
                        t.op = Op::Panic;
                        message = "abort".into();
                    }
                    // Ends the run with any status, without running destructors.
                    ("std", "std::process::exit", [_], None) if !id.is_local() => {
                        t.op = Op::Assume;
                        t.arg = FfiOperand::bits(Type::Boolean, 0);
                    }
                    // `OnceLock::get_or_try_init`, which is unstable, calls it for an `Err`.
                    // The model of `Once` does not read what it sets.
                    ("std", "std::sync::OnceState::poison", [_], _) => t.op = Op::Unreachable,
                    ("std", "std::sync::lazy_lock::panic_poisoned", [], None) => {
                        t.op = Op::Panic;
                        message = "LazyLock instance has previously been poisoned".into();
                    }
                    // A single-threaded `Mutex` is contended only when the thread
                    // already holds it, and then `lock` never returns.
                    ("std", "std::sys::sync::mutex::futex::Mutex::lock_contended", [_], _) => {
                        t.op = Op::Panic;
                        message = "deadlock: Mutex locked by the current thread".into();
                    }
                    (
                        "std",
                        path @ ("std::sys::pal::unix::sync::mutex::Mutex::lock"
                        | "std::sys::pal::unix::sync::mutex::Mutex::try_lock"
                        | "std::sys::pal::unix::sync::mutex::Mutex::unlock"),
                        [mutex],
                        Some(target),
                    ) => {
                        let method = path.rsplit("::").next().unwrap_or_default();
                        let unlocked =
                            ctx.pthread_mutex(method, &mutex.node, term.source_info.span)?;
                        ctx.flush(&mut stmts, line);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                        match method {
                            "lock" => {
                                t.op = Op::Assert;
                                t.arg = unlocked;
                                t.expected = 1;
                                message = "deadlock: Mutex locked by the current thread".into();
                            }
                            "try_lock" => stmts.push(Statement {
                                line,
                                dst: ctx.local(*destination)?,
                                lhs: unlocked,
                                ..Default::default()
                            }),
                            _ => {}
                        }
                    }
                    // Reached only when the panic count is non-zero; a panic aborts
                    // (`-Cpanic=abort`), so no thread is panicking and a mutex is
                    // never poisoned.
                    ("std", "std::rt::panic_count::is_zero_slow_path", [], Some(target)) => {
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement {
                            op: Op::Use,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: FfiOperand::bits(Type::Boolean, 1),
                            ..Default::default()
                        });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `unlock` wakes a waiter only when the state is CONTENDED, which
                    // only `lock_contended` sets.
                    ("std", "std::sys::sync::mutex::futex::Mutex::wake", [_], Some(target)) => {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // Without contention, `read` and `write` reach their slow path
                    // only on a lock the thread holds itself, and then they never
                    // return.
                    (
                        "std",
                        "std::sys::sync::rwlock::futex::RwLock::read_contended"
                        | "std::sys::sync::rwlock::futex::RwLock::write_contended"
                        | "std::sys::sync::rwlock::queue::RwLock::lock_contended",
                        [..],
                        _,
                    ) => {
                        t.op = Op::Panic;
                        message = "deadlock: RwLock locked by the current thread".into();
                    }
                    // `RwLockWriteGuard::downgrade` with readers waiting, and macOS's slow
                    // paths for a lock with threads queued on it.
                    (
                        "std",
                        "std::sys::pal::unix::futex::futex_wake_all"
                        | "std::sys::sync::rwlock::queue::RwLock::read_unlock_contended"
                        | "std::sys::sync::rwlock::queue::RwLock::unlock_contended"
                        | "std::sys::sync::rwlock::queue::RwLock::downgrade_slow",
                        [..],
                        _,
                    ) => t.op = Op::Unreachable,
                    // Reached only with a waiting bit set, which only the slow paths
                    // above set.
                    ("std", "std::sys::sync::rwlock::futex::RwLock::wake_writer_or_readers", [_, _], Some(target)) => {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // The allocation models below never fail, so the only
                    // error left to report is a capacity overflow.
                    ("alloc", "alloc::raw_vec::handle_error", [_], None) => {
                        t.op = Op::Panic;
                        message = "capacity overflow".into();
                    }
                    ("alloc", "std::alloc::handle_alloc_error", [_], None) => {
                        t.op = Op::Panic;
                        message = "memory allocation failed".into();
                    }
                    // `Box::drop` of an unsized pointee, or a node of a `BTreeMap`.
                    ("core", _, [_, pointer, layout], Some(target))
                        if tcx.item_name(id).as_str() == "deallocate"
                            && (box_drop_method(tcx, body.source.def_id())
                                || btree_item(tcx, body.source.def_id())) =>
                    {
                        t.op = Op::Free;
                        t.arg = ctx.raw_pointer(&pointer.node)?;
                        let (layout, projection) = ctx.operand_place(&layout.node)?;
                        // The size and the alignment.
                        call_args.extend([0, 1].map(|field| {
                            let field = [Projection::Field(field)];
                            ctx.slot(layout, [&projection[..], &field].concat())
                        }));
                        t.target = target.as_usize();
                    }
                    // The global allocator's symbols, which `alloc::alloc`
                    // inlines. The C++ side models them as `malloc`, `realloc`
                    // and `free` and assumes allocation succeeds, as it does
                    // for `Box::new`.
                    ("alloc", _, [size, align], Some(target))
                        if tcx.item_name(id).as_str() == "__rust_alloc" =>
                    {
                        t.op = Op::Alloc;
                        t.dst = ctx.local(*destination)?;
                        t.arg = ctx.operand(&size.node)?;
                        call_args.push(ctx.operand(&align.node)?);
                        t.target = target.as_usize();
                    }
                    ("alloc", _, [size, align], Some(target))
                        if tcx.item_name(id).as_str() == "__rust_alloc_zeroed" =>
                    {
                        t.op = Op::AllocZeroed;
                        t.dst = ctx.local(*destination)?;
                        t.arg = ctx.operand(&size.node)?;
                        call_args.push(ctx.operand(&align.node)?);
                        t.target = target.as_usize();
                    }
                    ("alloc", _, [pointer, old_size, align, size], Some(target))
                        if tcx.item_name(id).as_str() == "__rust_realloc" =>
                    {
                        t.op = Op::Realloc;
                        t.dst = ctx.local(*destination)?;
                        t.arg = ctx.raw_pointer(&pointer.node)?;
                        call_args.push(ctx.operand(&size.node)?);
                        call_args.push(ctx.operand(&old_size.node)?);
                        call_args.push(ctx.operand(&align.node)?);
                        t.target = target.as_usize();
                    }
                    ("alloc", _, [pointer, size, align], Some(target))
                        if tcx.item_name(id).as_str() == "__rust_dealloc" =>
                    {
                        t.op = Op::Free;
                        t.arg = ctx.raw_pointer(&pointer.node)?;
                        call_args.push(ctx.operand(&size.node)?);
                        call_args.push(ctx.operand(&align.node)?);
                        t.target = target.as_usize();
                    }
                    ("alloc", _, [], Some(target))
                        if tcx.item_name(id).as_str() == "__rust_no_alloc_shim_is_unstable_v2" =>
                    {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // Dropping values without drop glue does nothing.
                    (_, _, [_], Some(target))
                        if tcx.is_lang_item(id, LangItem::DropInPlace)
                            && matches!(
                                ty::Instance::resolve_drop_in_place(
                                    tcx,
                                    fn_args.type_at(0)
                                )
                                .def,
                                ty::InstanceKind::DropGlue(_, None)
                            ) =>
                    {
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `NonNull::dangling` not inlined.
                    ("core", _, [], Some(target))
                        if tcx.item_name(id).as_str() == "dangling"
                            && tcx.impl_of_assoc(id).is_some_and(|i| {
                                matches!(tcx.type_of(i).skip_binder().kind(),
                                    ty::Adt(def, _) if tcx.is_diagnostic_item(rustc_span::sym::NonNull, def.did()))
                            }) =>
                    {
                        let (dst, mut projection) = ctx.place(*destination)?;
                        projection.push(Projection::Field(0));
                        let pointee = fn_args.type_at(0);
                        let dangling = ctx.dangling(pointee, ctx.slot(dst, projection))?;
                        ctx.flush(&mut stmts, line);
                        stmts.push(Statement { line, ..dangling });
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // Not exported as MIR; its body panics with this message.
                    ("core", _, [], None)
                        if tcx.def_path(id).to_string_no_crate_verbose()
                            == "::option::unwrap_failed" =>
                    {
                        t.op = Op::Panic;
                        message = "called `Option::unwrap()` on a `None` value".into();
                    }
                    ("std", "std::thread::local::panic_access_error", [_], None) => {
                        t.op = Op::Panic;
                        message = "cannot access a Thread Local Storage value during or after \
                                   destruction: {}"
                            .into();
                    }
                    // Not exported as MIR; they panic with `msg`, followed
                    // by the error for `unwrap_failed`.
                    ("core", _, [msg, ..], None)
                        if matches!(
                            tcx.def_path(id).to_string_no_crate_verbose().as_str(),
                            "::result::unwrap_failed" | "::option::expect_failed"
                        ) =>
                    {
                        let text = constant_str(tcx, &msg.node).unwrap_or_else(|| "{}".into());
                        t.op = Op::Panic;
                        message = if args.len() == 2 {
                            format!("{text}: {{}}")
                        } else {
                            text
                        };
                    }
                    // Not exported as MIR; each panics with its bounds message.
                    ("alloc", callee, [_, _], None)
                        if callee.ends_with("::assert_failed")
                            && callee.starts_with("std::vec::Vec::<T, A>::") =>
                    {
                        t.op = Op::Panic;
                        message = match &callee[23..callee.len() - 15] {
                            "insert_mut" => "insertion index (is {}) should be <= len (is {})",
                            "remove" => "removal index (is {}) should be < len (is {})",
                            "swap_remove" => "swap_remove index (is {}) should be < len (is {})",
                            "split_off" => "`at` split index (is {}) should be <= len (is {})",
                            _ => return ctx.fail(term.source_info.span, "call"),
                        }
                        .into();
                    }
                    // Its body formats the failing bound into the message.
                    ("core", "core::slice::index::slice_index_fail", [start, end, len], None) => {
                        t.op = Op::SliceIndexFail;
                        t.arg = ctx.operand(&start.node)?;
                        call_args.push(ctx.operand(&end.node)?);
                        call_args.push(ctx.operand(&len.node)?);
                    }
                    ("core", "core::panicking::panic" | "core::panicking::panic_nounwind", [arg], None) => {
                        let Some(text) = constant_str(tcx, &arg.node) else {
                            return ctx.fail(term.source_info.span, "panic message");
                        };
                        t.op = Op::Panic;
                        message = text;
                    }
                    // `panic!` with one argument before the 2021 edition: the argument is
                    // the payload, of any type, and not a format string.
                    ("std", "std::rt::begin_panic", [payload], None) => {
                        let payload_type = payload.node.ty(&body.local_decls, tcx);
                        t.op = Op::Panic;
                        message = match payload_type.peel_refs().is_str()
                            || is_string(tcx, payload_type)
                        {
                            true => constant_str(tcx, &payload.node).unwrap_or("{}".into()),
                            false => "Box<dyn Any>".into(),
                        };
                    }
                    // Neither is inline, so rustc exports no MIR for them;
                    // `count_chars` calls one or the other by length.
                    (
                        "core",
                        "core::str::count::do_count_chars"
                        | "core::str::count::char_count_general_case",
                        [text],
                        Some(target),
                    ) => {
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        let operands: Box<[FfiOperand]> = Box::new([ctx.slot(index, vec![])]);
                        let count = Statement {
                            op: Op::CountChars,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: ctx.operand(&text.node)?,
                            operands: Slice::from_slice(&operands),
                            ..Default::default()
                        };
                        ctx.arena.borrow_mut().operands.push(operands);
                        ctx.flush(&mut stmts, line);
                        stmts.push(count);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // `memrchr` is not inline, so rustc exports no MIR for it.
                    ("core", "core::slice::memchr::memrchr", [needle, text], Some(target)) => {
                        let index = ctx
                            .temp(tcx.types.usize, 0)
                            .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                        let operands: Box<[FfiOperand]> = Box::new([ctx.slot(index, vec![])]);
                        let search = Statement {
                            op: Op::Memrchr,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: ctx.operand(&needle.node)?,
                            rhs: ctx.operand(&text.node)?,
                            operands: Slice::from_slice(&operands),
                            ..Default::default()
                        };
                        ctx.arena.borrow_mut().operands.push(operands);
                        ctx.flush(&mut stmts, line);
                        stmts.push(search);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // Not inline, so rustc exports no MIR for it; core's merges
                    // call it when the comparison is not a total order.
                    ("core", _, [], None)
                        if core_sort_item(tcx, id)
                            && tcx.item_name(id).as_str() == "panic_on_ord_violation" =>
                    {
                        t.op = Op::Panic;
                        message = "user-provided comparison function does not correctly \
                                   implement a total order"
                            .into();
                    }
                    // Reached by a stable sort of more than 20 elements. Its
                    // scratch space is a byte buffer, where symex accesses a
                    // scalar but not a struct or pointer at a symbolic offset.
                    ("core", _, [_, _], Some(_))
                        if core_sort_item(tcx, id)
                            && tcx.item_name(id).as_str() == "driftsort_main"
                            && scalar(receiver).is_none() =>
                    {
                        t.op = Op::Panic;
                        message = "stable sort of more than 20 non-scalar elements \
                                   is not modelled"
                            .into();
                    }
                    // Not inline either; driftsort calls it for more than 4096
                    // elements. With `bits = 64 - (n | 1).leading_zeros()`, its
                    // `ilog2(n | 1).div_ceil(2)` is `bits / 2`, and it returns
                    // `((1 << bits / 2) + (n >> bits / 2)) / 2`.
                    ("core", _, [n], Some(target))
                        if core_sort_item(tcx, id)
                            && tcx.item_name(id).as_str() == "sqrt_approx" =>
                    {
                        let n = ctx.operand(&n.node)?;
                        let one = FfiOperand::bits(Type::U64, 1);
                        let small = |bits| FfiOperand::bits(Type::U32, bits);
                        let [u32, usize] = [tcx.types.u32, tcx.types.usize];
                        let mut steps = Vec::new();
                        let mut step = |t, op, lhs, rhs| {
                            let dst = ctx
                                .temp(t, 0)
                                .map(|index| ctx.slot(index, vec![]))
                                .map_or_else(|| ctx.fail(term.source_info.span, "call"), Ok)?;
                            steps.push(Statement { op, line, dst, lhs, rhs, ..Default::default() });
                            Ok::<_, String>(dst)
                        };
                        let odd = step(usize, Op::BitOr, n, one)?;
                        let zeros = step(u32, Op::CtlzNonzero, odd, FfiOperand::default())?;
                        let bits = step(u32, Op::Sub, small(64), zeros)?;
                        let shift = step(u32, Op::Shr, bits, small(1))?;
                        let power = step(usize, Op::Shl, one, shift)?;
                        let quotient = step(usize, Op::Shr, n, shift)?;
                        let sum = step(usize, Op::Add, power, quotient)?;
                        steps.push(Statement {
                            op: Op::Shr,
                            line,
                            dst: ctx.local(*destination)?,
                            lhs: sum,
                            rhs: small(1),
                            ..Default::default()
                        });
                        ctx.flush(&mut stmts, line);
                        stmts.extend(steps);
                        t.op = Op::Goto;
                        t.target = target.as_usize();
                    }
                    // Shared by every `ilog2` and `ilog10`; not inline, so
                    // rustc exports no MIR for it.
                    (
                        "core",
                        "core::num::imp::int_log10::panic_for_nonpositive_argument",
                        [],
                        None,
                    ) => {
                        t.op = Op::Panic;
                        message = "argument of integer logarithm must be positive".into();
                    }
                    (_, _, _, Some(target)) if id.is_local() && tcx.is_foreign_item(id) => {
                        let result = destination.ty(&body.local_decls, tcx).ty;
                        ctx.extern_call(id, args, result, term.source_info.span)?;
                        if result.is_unit() {
                            t.op = Op::Goto;
                        } else {
                            t.op = Op::Nondet;
                            t.dst = ctx.local(*destination)?;
                        }
                        t.target = target.as_usize();
                    }
                    _ if id.is_local() || resolved.is_some() => {
                        let callee = match resolved {
                            Some(callee)
                                if matches!(
                                    tcx.def_kind(callee.def_id()),
                                    DefKind::Fn
                                        | DefKind::AssocFn
                                        | DefKind::Closure
                                        | DefKind::Ctor(..)
                                ) =>
                            {
                                callee
                            }
                            _ => {
                                return ctx
                                    .fail(term.source_info.span, "generic or associated call")
                            }
                        };
                        if tcx.is_foreign_item(callee.def_id()) {
                            return ctx.fail(term.source_info.span, "call of an extern function");
                        }
                        t.op = Op::Call;
                        t.dst = ctx.local(*destination)?;
                        t.target = target.map_or(NO_TARGET, |block| block.as_usize());
                        t.callee = ctx.function_index(callee, term.source_info.span)?;
                        // A closure body or fn item takes the tuple of a
                        // Fn-trait call's arguments untupled; a fn item has
                        // no receiver.
                        let closure = tcx.def_kind(callee.def_id()) == DefKind::Closure
                            && !tcx.is_coroutine(callee.def_id());
                        for (i, a) in args.iter().enumerate() {
                            match (i, &a.node) {
                                (0, op) if ctx.unsized_operand(op) => {
                                    call_args.push(ctx.unsized_pointer(op)?)
                                }
                                (0, op) if by_ref => call_args.push(ctx.borrow(op)?),
                                (0, _) if fn_item => {}
                                (1, op) if closure || fn_item => call_args.extend(ctx.untuple(op)?),
                                (_, op) => call_args.push(ctx.operand(op)?),
                            }
                        }
                    }
                    _ => return ctx.fail(term.source_info.span, "call"),
                }
            }
            _ => return ctx.fail(term.source_info.span, "terminator"),
        }
        ctx.flush(&mut stmts, line);
        ctx.withdraw_extents(body.terminator_loc(id), &mut stmts, line)?;
        blocks.push(Block {
            statements: stmts,
            terminator: t,
            message,
            targets: switch_targets,
            args: call_args,
        });
    }
    blocks[0].statements.splice(0..0, init);
    let frozen = if crate_unsafe {
        frozen_captures(tcx, body, instance)
    } else {
        Vec::new()
    };
    let frozen = frozen
        .into_iter()
        .map(|p| ctx.local(p))
        .collect::<Result<_, _>>()?;
    declarations.extend(ctx.temps.into_inner());
    let mut name = tcx.def_path_str_with_args(instance.def_id(), instance.args);
    if clause {
        name += "::{contract clause}";
    }
    Ok(Function {
        name,
        arg_count: body.arg_count,
        locals: declarations,
        blocks,
        frozen,
        _arena: ctx.arena.into_inner(),
    })
}

// Every number is a little-endian u64 and every sequence follows its length.
// rust_mir_file.cpp reads the fields in the same order.
trait Encode {
    fn encode(&self, out: &mut Vec<u8>);
}
macro_rules! encode_as_u64 {
    ($($t:ty),*) => {$(
        impl Encode for $t {
            fn encode(&self, out: &mut Vec<u8>) {
                out.extend((*self as u64).to_le_bytes());
            }
        }
    )*};
}
encode_as_u64!(bool, u32, u64, usize, Type, Op, ValidityKind);
// The pattern names every field, so one that is not encoded does not compile.
macro_rules! encode_fields {
    ($t:ident { $($field:ident),* }) => {
        impl Encode for $t {
            fn encode(&self, out: &mut Vec<u8>) {
                let Self { $($field),* } = self;
                $($field.encode(out);)*
            }
        }
    };
}
encode_fields!(Validity { kind, start, start_high, end, end_high });
encode_fields!(FfiOperand { ty, is_local, value, projection, high });
encode_fields!(Local { ty, name, is_static, read_only });
encode_fields!(Statement { op, line, dst, overflow, lhs, rhs, operands, variant });
encode_fields!(SwitchTarget { value, target, high });
#[rustfmt::skip]
encode_fields!(TypeInfo {
    kind, pointee, name, fields, field_names, length, discriminants, offsets,
    align, untagged, niche_values, absent, uninhabited, niche_path, validity, size,
    is_bucket
});
impl Encode for String {
    fn encode(&self, out: &mut Vec<u8>) {
        self.len().encode(out);
        out.extend(self.as_bytes());
    }
}
impl<T: Encode> Encode for [T] {
    fn encode(&self, out: &mut Vec<u8>) {
        self.len().encode(out);
        self.iter().for_each(|x| x.encode(out));
    }
}
impl<T: Encode> Encode for Vec<T> {
    fn encode(&self, out: &mut Vec<u8>) {
        self.as_slice().encode(out);
    }
}
impl<T: Encode> Encode for Slice<T> {
    fn encode(&self, out: &mut Vec<u8>) {
        if self.size == 0 {
            return 0usize.encode(out);
        }
        // The Function that holds this Slice also holds the arena it points to.
        unsafe { std::slice::from_raw_parts(self.data, self.size) }.encode(out);
    }
}
impl Encode for Projection {
    fn encode(&self, out: &mut Vec<u8>) {
        let (kind, value, to, ty) = match *self {
            Self::Field(value) => (0u32, value, 0, 0),
            Self::Deref => (1, 0, 0, 0),
            Self::Index(value) => (2, value, 0, 0),
            Self::ConstantIndex(value) => (3, value, 0, 0),
            Self::Downcast(value) => (4, value, 0, 0),
            Self::ConstantIndexFromEnd(value) => (5, value, 0, 0),
            Self::Subslice(value, to, ty) => (6, value, to, ty),
        };
        [kind, value, to, ty].iter().for_each(|x| x.encode(out));
    }
}
impl Encode for Block {
    fn encode(&self, out: &mut Vec<u8>) {
        let Self {
            statements,
            terminator,
            message,
            targets,
            args,
        } = self;
        let Terminator {
            op,
            line,
            dst,
            target,
            otherwise,
            expected,
            arg,
            callee,
        } = terminator;
        statements.encode(out);
        op.encode(out);
        line.encode(out);
        dst.encode(out);
        target.encode(out);
        otherwise.encode(out);
        expected.encode(out);
        arg.encode(out);
        message.encode(out);
        targets.encode(out);
        args.encode(out);
        callee.encode(out);
    }
}
impl Encode for Function {
    fn encode(&self, out: &mut Vec<u8>) {
        let Self {
            name,
            arg_count,
            locals,
            blocks,
            frozen,
            _arena,
        } = self;
        name.encode(out);
        arg_count.encode(out);
        locals.encode(out);
        blocks.encode(out);
        frozen.encode(out);
    }
}

fn compile(sysroot: &str, source: &str, dir: &str, edition: &str) -> Result<(), String> {
    let write = |name: &str, contents: &[u8]| {
        let path = format!("{dir}/{name}");
        std::fs::write(&path, contents).map_err(|e| format!("cannot write {path}: {e}"))
    };
    write("libesbmc.rlib", include_bytes!(env!("ESBMC_RUST_RUNTIME")))?;
    let rustc_args = vec![
        "rustc".into(),
        source.into(),
        "--sysroot".into(),
        sysroot.into(),
        format!("--edition={edition}"),
        "-Coverflow-checks=on".into(),
        "-Cpanic=abort".into(),
        "-Zmir-opt-level=0".into(),
        "-Zmir-enable-passes=+ReorderBasicBlocks".into(),
        "-Zallow-features=unique_rc_arc,downcast_unchecked,get_mut_unchecked,nonzero_bitwise,thin_box,nonzero_from_mut,nonzero_ops,allocator_api,box_vec_non_null,box_into_boxed_slice,alloc_slice_into_array,widening_mul,cstr_bytes,string_remove_matches,str_from_utf16_endian".into(),
        "--extern".into(),
        // Loaded even if the source does not name it: `expand_format` and the
        // models of `HashMap` and `HashSet` call it.
        format!("force:esbmc={dir}/libesbmc.rlib"),
        "-Zunstable-options".into(),
    ];
    let mut driver = Driver {
        result: None,
        crate_unsafe: false,
    };
    rustc_driver::catch_fatal_errors(|| rustc_driver::run_compiler(&rustc_args, &mut driver))
        .map_err(|_| "Rust compilation failed")?;
    let (functions, types) = driver.result.ok_or("unsupported Rust compilation")??;
    let mut out = b"ESBMCMIR".to_vec();
    functions.encode(&mut out);
    types.encode(&mut out);
    driver.crate_unsafe.encode(&mut out);
    write("mir", &out)
}

// Usage: esbmc-rust-driver <sysroot> <source.rs> <dir>, which writes <dir>/mir.
fn main() -> ExitCode {
    let args: Result<Vec<_>, _> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.into_string())
        .collect();
    let result = match args.as_deref() {
        Ok([sysroot, source, dir, edition]) => compile(sysroot, source, dir, edition),
        Ok(_) => Err("expected a sysroot, a source, an output directory and an edition".into()),
        Err(arg) => Err(format!("invalid UTF-8 path {arg:?}")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
