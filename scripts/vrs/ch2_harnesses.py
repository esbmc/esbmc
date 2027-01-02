#!/usr/bin/env python3
"""Write native-frontend harness crates for the memory intrinsics of
verify-rust-std Challenge 2 (the `verify` module of library/core/src/
intrinsics/mod.rs at the pinned commit): copy_nonoverlapping, copy,
write_bytes, typed_swap_nonoverlapping, size_of_val, align_of_val,
vtable_size and vtable_align.

Each crate is OUT/<name>/main.rs. A `_fail` crate drops one clause of the
contract's precondition and must read FAILED; every other crate must read
SUCCESSFUL. The crates call the public wrappers (`ptr::copy`,
`ptr::copy_nonoverlapping`, `ptr::write_bytes`, `mem::swap`,
`mem::size_of_val`, `mem::align_of_val`), which are the stable entry points of
the intrinsics. They are not Kani's contract harnesses: `#[requires]` becomes
`esbmc::assume` over the same clauses written out for a stack buffer, and
`#[ensures]` becomes an assertion on one nondeterministic element (for all
indices) plus one nondeterministic byte outside the written range. Buffers are
initialised; the `MaybeUninit` init-state clause of `check_copy_untyped` is
not modelled.

A `zero_count_*` crate copies 0 to 2 elements within a 4-element array. The
alignment clause holds for a count of 0 too ("even if the effectively copied
size is 0"); a `_fail` crate drops it for that count only.

usage: ch2_harnesses.py OUT
"""
import itertools
import os
import sys

N = 100
TYPES = {"u8": "u8", "char": "char", "u32": "u32"}
ANY = {"u8": "esbmc::any_u8()", "char": "esbmc::any_char()",
       "u32": "esbmc::any_u32()", "u64": "esbmc::any_u64()",
       "i128": "esbmc::any_i128()", "i64": "esbmc::any_i64()"}


def buffer(name, t):
    return f"""    let mut {name} = [{ANY[t]}; {N}];
    let mut i = 0;
    while i < {N} {{
        {name}[i] = {ANY[t]};
        i += 1;
    }}
"""


def copy_like(op, t, fail):
    """copy_nonoverlapping (nonoverlap clause) or copy (no such clause)."""
    nonoverlap = op == "copy_nonoverlapping"
    call = f"core::ptr::{op}(src, dst, count)"
    pre = "src_ok && dst_ok" if fail else "ranges_ok"
    return f"""fn main() {{
    const N: usize = {N};
    let sz = core::mem::size_of::<{t}>();
{buffer("buffer1", t)}{buffer("buffer2", t)}    let o_src = esbmc::any_usize();
    let o_dst = esbmc::any_usize();
    esbmc::assume(o_src < N * sz && o_dst < N * sz);
    let dst_in_1 = esbmc::any_bool();
    let b1 = buffer1.as_mut_ptr() as *mut u8;
    let b2 = buffer2.as_mut_ptr() as *mut u8;
    let src = b1.wrapping_add(o_src) as *const {t};
    let dst_base = if dst_in_1 {{ b1 }} else {{ b2 }};
    let dst = dst_base.wrapping_add(o_dst) as *mut {t};
    let count = esbmc::any_usize();
    // requires: count * size does not overflow, both ranges are aligned and in bounds
    let src_ok = o_src % core::mem::align_of::<{t}>() == 0
        && count <= N && o_src + count * sz <= N * sz;
    let dst_ok = o_dst % core::mem::align_of::<{t}>() == 0
        && count <= N && o_dst + count * sz <= N * sz;
    let ranges_ok = src_ok && dst_ok
        && (!{str(nonoverlap).lower()} || !dst_in_1
            || o_src + count * sz <= o_dst || o_dst + count * sz <= o_src);
    esbmc::assume({pre});
    esbmc::assume(count > 0);
    // ensures: element k of the destination is element k of the source
    let k = esbmc::any_usize();
    esbmc::assume(k < count);
    let before = unsafe {{ *src.add(k) }};
    // ensures: bytes outside the destination range keep their value
    let m = esbmc::any_usize();
    esbmc::assume(m < N * sz && (m < o_dst || m >= o_dst + count * sz));
    let byte_before = unsafe {{ *dst_base.add(m) }};
    unsafe {{ {call} }};
    assert!(unsafe {{ *dst.add(k) }} == before);
    assert!(unsafe {{ *dst_base.add(m) }} == byte_before);
}}
"""


ZERO_COUNT = {
    "char": ("", "'a'"),
    "u32": ("", "1u32"),
    "pair": ("#[derive(Clone, Copy)]\nstruct T(#[allow(dead_code)] u8, "
             "#[allow(dead_code)] u16);\n\n", "T(1, 2)"),
    "wide": ("#[repr(align(8))]\n#[derive(Clone, Copy)]\nstruct T("
             "#[allow(dead_code)] u32);\n\n", "T(1)"),
}


def zero_count(op, t, fail):
    item, value = ZERO_COUNT[t]
    ty = "T" if item else t
    disjoint = "" if op == "copy" else """
        && (o_src + count * sz <= o_dst || o_dst + count * sz <= o_src)"""
    return f"""{item}fn main() {{
    let mut a = [{value}; 4];
    let sz = core::mem::size_of::<{ty}>();
    let al = core::mem::align_of::<{ty}>();
    let base = a.as_mut_ptr() as *mut u8;
    let (o_src, o_dst) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(o_src <= 4 * sz && o_dst <= 4 * sz);
    let count = esbmc::any_usize();
    esbmc::assume(count <= 2);
    let aligned = o_src % al == 0 && o_dst % al == 0;
    esbmc::assume({"count == 0 || " if fail else ""}aligned);
    esbmc::assume(count == 0
        || o_src + count * sz <= 4 * sz && o_dst + count * sz <= 4 * sz{disjoint});
    let src = base.wrapping_add(o_src) as *const {ty};
    let dst = base.wrapping_add(o_dst) as *mut {ty};
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let before = unsafe {{ *base.add(k * sz) }};
    unsafe {{ core::ptr::{op}(src, dst, count) }};
    assert!(count != 0 || unsafe {{ *base.add(k * sz) }} == before);
}}
"""


def write_bytes(t, fail):
    pre = "dst_ok" if not fail else f"o_dst % core::mem::align_of::<{t}>() == 0 && count <= 2 * N"
    return f"""fn main() {{
    const N: usize = {N};
    let sz = core::mem::size_of::<{t}>();
{buffer("buffer", t)}    let o_dst = esbmc::any_usize();
    esbmc::assume(o_dst < N * sz);
    let base = buffer.as_mut_ptr() as *mut u8;
    let dst = base.wrapping_add(o_dst) as *mut {t};
    let val = esbmc::any_u8();
    let count = esbmc::any_usize();
    let dst_ok = o_dst % core::mem::align_of::<{t}>() == 0
        && count <= N && o_dst + count * sz <= N * sz;
    esbmc::assume({pre});
    esbmc::assume(count > 0);
    let k = esbmc::any_usize();
    esbmc::assume(k < count * sz);
    let m = esbmc::any_usize();
    esbmc::assume(m < N * sz && (m < o_dst || m >= o_dst + count * sz));
    let byte_before = unsafe {{ *base.add(m) }};
    unsafe {{ core::ptr::write_bytes(dst, val, count) }};
    assert!(unsafe {{ *(dst as *const u8).add(k) }} == val);
    assert!(unsafe {{ *base.add(m) }} == byte_before);
}}
"""


def swap(t, fail):
    ty = {"u8": "u8", "char": "char", "nonzero": "core::num::NonZeroI32"}[t]
    mk = {"u8": "esbmc::any_u8()", "char": "esbmc::any_char()",
          "nonzero": "{ let v = esbmc::any_i32(); esbmc::assume(v != 0); "
                     "core::num::NonZeroI32::new(v).unwrap() }"}[t]
    distinct = "" if fail else "    esbmc::assume(!same_buffer || ia != ib);\n"
    return f"""fn main() {{
    let mut buffer1 = [{mk}; 4];
    let mut buffer2 = [{mk}; 4];
    buffer1[1] = {mk};
    buffer2[2] = {mk};
    let ia = esbmc::any_usize();
    let ib = esbmc::any_usize();
    esbmc::assume(ia < 4 && ib < 4);
    let same_buffer = esbmc::any_bool();
    let x: *mut {ty} = unsafe {{ buffer1.as_mut_ptr().add(ia) }};
    let y: *mut {ty} = if same_buffer {{
        unsafe {{ buffer1.as_mut_ptr().add(ib) }}
    }} else {{
        unsafe {{ buffer2.as_mut_ptr().add(ib) }}
    }};
{distinct}    let (vx, vy) = unsafe {{ (*x, *y) }};
    unsafe {{ core::mem::swap(&mut *x, &mut *y) }};
    assert!(unsafe {{ *x == vy && *y == vx }});
}}
"""


def size_align_sized(fn, t):
    expect = "core::mem::size_of::<%s>()" % t if fn == "size_of_val" \
        else "core::mem::align_of::<%s>()" % t
    bound = "    assert!(size <= isize::MAX as usize);\n" if fn == "size_of_val" \
        else "    assert!(size.is_power_of_two());\n"
    return f"""fn main() {{
    let val: {t} = {ANY[t] if t in ANY else "0"};
    let ptr: *const {t} = &val;
    let size = unsafe {{ core::mem::{fn}(&*ptr) }};
{bound}    assert_eq!(size, {expect});
}}
"""


def size_align_slice(fn, t):
    expect = "len * core::mem::size_of::<%s>()" % t if fn == "size_of_val" \
        else "core::mem::align_of::<%s>()" % t
    bound = "    assert!(size <= isize::MAX as usize);\n" if fn == "size_of_val" \
        else "    assert!(size.is_power_of_two());\n"
    return f"""fn main() {{
    const N: usize = 4;
    let arr: [{t}; N] = [{ANY[t]}; N];
    let len = esbmc::any_usize();
    esbmc::assume(len <= N);
    let ptr: *const [{t}] = core::ptr::slice_from_raw_parts(arr.as_ptr(), len);
    let size = unsafe {{ core::mem::{fn}(&*ptr) }};
{bound}    assert_eq!(size, {expect});
}}
"""


def size_align_dyn(fn, t):
    expect = "core::mem::size_of::<%s>()" % t if fn == "size_of_val" \
        else "core::mem::align_of::<%s>()" % t
    return f"""fn main() {{
    let val: {t} = {ANY[t]};
    let obj: &dyn core::fmt::Debug = &val;
    let size = core::mem::{fn}(obj);
    assert_eq!(size, {expect});
}}
"""


def vtable(fn, t):
    expect = "core::mem::size_of::<%s>()" % t if fn == "size" \
        else "core::mem::align_of::<%s>()" % t
    return f"""#![feature(core_intrinsics, ptr_metadata)]
#![allow(internal_features)]

fn main() {{
    let val: {t} = {ANY[t]};
    let obj: &dyn core::fmt::Debug = &val;
    let fat: *const dyn core::fmt::Debug = obj;
    let meta = core::ptr::metadata(fat);
    let vptr = unsafe {{
        core::mem::transmute::<core::ptr::DynMetadata<dyn core::fmt::Debug>, *const ()>(meta)
    }};
    let r = unsafe {{ core::intrinsics::vtable_{fn}(vptr) }};
    assert_eq!(r, {expect});
}}
"""


def main():
    out = sys.argv[1]
    crates = {}
    for t in TYPES:
        for op in ("copy_nonoverlapping", "copy"):
            crates[f"{op}_{t}"] = copy_like(op, t, False)
        crates[f"write_bytes_{t}"] = write_bytes(t, False)
    for op in ("copy_nonoverlapping",):
        for t in TYPES:
            crates[f"{op}_{t}_fail"] = copy_like(op, t, True)
    for t in TYPES:
        crates[f"write_bytes_{t}_fail"] = write_bytes(t, True)
    for op, t, fail in itertools.product(
            ("copy_nonoverlapping", "copy"), ZERO_COUNT, ("", "_fail")):
        crates[f"zero_count_{op}_{t}{fail}"] = zero_count(op, t, fail)
    for t in ("u8", "char", "nonzero"):
        crates[f"typed_swap_{t}"] = swap(t, False)
        crates[f"typed_swap_{t}_fail"] = swap(t, True)
    for fn in ("size_of_val", "align_of_val"):
        for t in ("u8", "u32", "u64", "i128", "char"):
            crates[f"{fn}_{t}"] = size_align_sized(fn, t)
        for t in ("u8", "u32", "i64"):
            crates[f"{fn}_slice_{t}"] = size_align_slice(fn, t)
        for t in ("u8", "u32", "i128"):
            crates[f"{fn}_dyn_{t}"] = size_align_dyn(fn, t)
    for fn in ("size", "align"):
        for t in ("u8", "u32", "u64", "i128"):
            crates[f"vtable_{fn}_{t}"] = vtable(fn, t)
    for name, src in crates.items():
        os.makedirs(os.path.join(out, name), exist_ok=True)
        with open(os.path.join(out, name, "main.rs"), "w") as f:
            f.write(src)
    print(len(crates), "crates in", out)


main()
