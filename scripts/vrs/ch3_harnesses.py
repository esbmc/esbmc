#!/usr/bin/env python3
"""Write native-frontend harness crates for verify-rust-std Challenge 3
(raw pointer arithmetic): add, sub, offset, byte_add, byte_sub, byte_offset,
offset_from and byte_offset_from on thin pointers to integers, `()` and a
struct with several non-zero-sized fields.

Each crate is OUT/<name>/main.rs. A `_fail` crate drops the contract's
precondition (or points the two pointers at different arrays) and must read
FAILED; every other crate must read SUCCESSFUL. The pointer is in bounds of an
8-element array and the count is nondeterministic, as Kani's
PointerGenerator harnesses do. These are not Kani's contracts.

The `()` pointee has no `_fail` crate: add, sub and offset on a zero-sized
pointee have no requirement, and a byte offset past a zero-sized allocation is
not flagged (esbmc#12258).

`offset_from_bytes` moves one pointer by a number of bytes: `offset_from`
requires a multiple of the element size (esbmc#13178). `offset_from_bounds`
moves one with `wrapping_add`, whose result may lie outside the array:
`offset_from` requires both pointers in bounds (esbmc#13201).
`offset_from_wrap` moves one by 2^64 bytes and three elements, which is three
elements (esbmc#13253); its `_fail` crate asserts another distance.

usage: ch3_harnesses.py OUT
"""
import os
import sys

N = 8
TYPES = {
    "u8": "esbmc::any_u8()", "u16": "esbmc::any_u16()", "u32": "esbmc::any_u32()",
    "u64": "esbmc::any_u64()", "u128": "esbmc::any_u128()", "i8": "esbmc::any_i8()",
    "i16": "esbmc::any_i16()", "i32": "esbmc::any_i32()", "i64": "esbmc::any_i64()",
    "i128": "esbmc::any_i128()", "isize": "esbmc::any_isize()",
    "usize": "esbmc::any_usize()", "unit": "()",
    "composite": "S { a: esbmc::any_u32(), b: esbmc::any_u16(), c: esbmc::any_u16() }",
}
POINTEE = {"composite": "S", "unit": "()"}
STRUCT = "#[derive(Clone, Copy)]\nstruct S {\n    a: u32,\n    b: u16,\n    c: u16,\n}\n\n"


ARITH = {  # operation: (count type, sign of the move)
    "add": ("usize", "+"), "sub": ("usize", "-"), "offset": ("isize", "+"),
    "byte_add": ("usize", "+"), "byte_sub": ("usize", "-"),
    "byte_offset": ("isize", "+"),
}


def arith(ty, op, fail):
    t = POINTEE.get(ty, ty)
    cty, sign = ARITH[op]
    scale = "sz" if op.startswith("byte_") else "1"
    room = {"+": f"({N} - k) * {scale}", "-": f"k * {scale}"}[sign]
    limit = f"{2 * N} * {scale}" if fail else room
    if cty == "isize":
        reach = limit if fail else f"k * {scale}"
        pre = f"c >= -(({reach}) as isize) && c <= ({limit}) as isize"
    else:
        pre = f"c <= {limit}"
    delta = {"isize": "c", "usize": f"{sign.replace('+', '')}(c as isize)"}[cty]
    check = "r == p" if ty == "unit" else (
        f"unsafe {{ r.byte_offset_from(base) }} == (k * sz) as isize + ({delta})"
        if scale == "sz" else
        f"unsafe {{ r.offset_from(base) }} == k as isize + ({delta})")
    body = f"""    let sz = core::mem::size_of::<{t}>();
    let buf = [{TYPES[ty]}; {N}];
    let base = &raw const buf as *const {t};
    let k = esbmc::any_usize();
    esbmc::assume(k <= {N});
    let p = unsafe {{ base.add(k) }};
    let c = esbmc::any_{cty}();
    esbmc::assume({pre});
    let r = unsafe {{ p.{op}(c) }};
    assert!({check});
"""
    return ("" if ty != "composite" else STRUCT) + "fn main() {\n" + body + "}\n"


def distance(ty, byte, fail):
    t = POINTEE.get(ty, ty)
    op = "byte_offset_from" if byte else "offset_from"
    other = "other" if fail else "buf"
    body = f"""    let buf = [{TYPES[ty]}; {N}];
    let other = [{TYPES[ty]}; {N}];
    let base = &raw const buf as *const {t};
    let far = &raw const {other} as *const {t};
    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= {N} && j <= {N});
    let p = unsafe {{ base.add(i) }};
    let q = unsafe {{ far.add(j) }};
    let d = unsafe {{ p.{op}(q) }};
"""
    sz = "core::mem::size_of::<%s>() as isize * " % t if byte else ""
    body += f"    assert!(d == {sz}(i as isize - j as isize));\n"
    return ("" if ty != "composite" else STRUCT) + "fn main() {\n" + body + "}\n"


def partial(ty, fail):
    t = POINTEE.get(ty, ty)
    pre = f"b <= {N} * sz" + ("" if fail else " && b % sz == 0")
    body = f"""    let sz = core::mem::size_of::<{t}>();
    let buf = [{TYPES[ty]}; {N}];
    let base = &raw const buf as *const {t};
    let b = esbmc::any_usize();
    esbmc::assume({pre});
    let p = unsafe {{ base.byte_add(b) }};
    let d = unsafe {{ p.offset_from(base) }};
    assert!(d == (b / sz) as isize);
"""
    return ("" if ty != "composite" else STRUCT) + "fn main() {\n" + body + "}\n"


def bounds(ty, fail):
    t = POINTEE.get(ty, ty)
    body = f"""    let buf = [{TYPES[ty]}; {N}];
    let base = &raw const buf as *const {t};
    let k = esbmc::any_usize();
    esbmc::assume(k <= {2 * N if fail else N});
    let p = base.wrapping_add(k);
    let d = unsafe {{ p.offset_from(base) }};
    assert!(d == k as isize);
"""
    return ("" if ty != "composite" else STRUCT) + "fn main() {\n" + body + "}\n"


def wrap(ty, fail):
    t = POINTEE.get(ty, ty)
    body = f"""    let buf = [{TYPES[ty]}; {N}];
    let base = &raw const buf as *const {t};
    let k = usize::MAX / core::mem::size_of::<{t}>() + 4;
    let p = base.wrapping_add(k);
    let d = unsafe {{ p.offset_from(base) }};
    assert!(d {"!=" if fail else "=="} 3);
"""
    return ("" if ty != "composite" else STRUCT) + "fn main() {\n" + body + "}\n"


def main():
    out = sys.argv[1]
    n = 0
    for ty in TYPES:
        crates = {}
        for op in ("add", "sub", "offset", "byte_add", "byte_sub", "byte_offset"):
            crates[f"{op}_{ty}"] = arith(ty, op, False)
            if ty != "unit":
                crates[f"{op}_{ty}_fail"] = arith(ty, op, True)
        if ty != "unit":
            for byte in (False, True):
                name = ("byte_" if byte else "") + "offset_from"
                crates[f"{name}_{ty}"] = distance(ty, byte, False)
                crates[f"{name}_{ty}_fail"] = distance(ty, byte, True)
            crates[f"offset_from_bounds_{ty}"] = bounds(ty, False)
            crates[f"offset_from_bounds_{ty}_fail"] = bounds(ty, True)
        if ty not in ("unit", "u8", "i8"):
            crates[f"offset_from_bytes_{ty}"] = partial(ty, False)
            crates[f"offset_from_bytes_{ty}_fail"] = partial(ty, True)
            crates[f"offset_from_wrap_{ty}"] = wrap(ty, False)
            crates[f"offset_from_wrap_{ty}_fail"] = wrap(ty, True)
        for name, src in crates.items():
            os.makedirs(os.path.join(out, name), exist_ok=True)
            with open(os.path.join(out, name, "main.rs"), "w") as f:
                f.write(src)
            n += 1
    print(n, "crates in", out)


main()
