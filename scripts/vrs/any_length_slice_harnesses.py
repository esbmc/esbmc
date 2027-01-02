#!/usr/bin/env python3
"""Write harness crates of Challenges 26 (`Rc`), 27 (`Arc`) and 29 (`Box`) whose
slices have any length, for the native Rust frontend, one directory per harness,
each with a main.rs.

`*_from_*` makes an `Rc`, `Arc` or `Box` of a slice of each primitive type,
`*_vec_*` of a `Vec`, and `*_uninit_*` calls `new_uninit_slice`. `*_raw_*` passes the
pointer of an `Rc` or `Arc` to one of the functions that take one. The length is
nondeterministic, from 1 to the largest one that fits in an allocation. The
source holds zeros and one nondeterministic value at a nondeterministic index,
and the assertions are on a nondeterministic index, so there is no loop and no
bound. They call alloc's own functions; no code is copied. A directory name that
ends in `_fail` states a wrong value and must read FAILED.

usage: any_length_slice_harnesses.py <output directory>
"""
import sys
from pathlib import Path

TYPES = ("u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize bool char f32 f64").split()
# `to_bits` of a NaN may be any NaN's bits, so only other values are compared by bits.
FLOATS_EQUAL = "if v[i].is_nan() { r[i].is_nan() } else { r[i].to_bits() == v[i].to_bits() }"
OWNERS = {"Rc": "std::rc::Rc", "Arc": "std::sync::Arc", "Box": "std::boxed::Box"}
# RcInner and ArcInner put 16 bytes of counts before the elements.
LENGTH = """
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= (isize::MAX as usize - 32) / size_of::<TYPE>());
    let (i, j) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(i < n && j < n);
    let x = esbmc::any_TYPE();"""
FROM = """use std::alloc::{alloc_zeroed, Layout};
use PATH;

fn main() {LENGTH
    let v = unsafe {
        let layout = Layout::from_size_align_unchecked(n * size_of::<TYPE>(), align_of::<TYPE>());
        let p = alloc_zeroed(layout) as *mut TYPE;
        *p.add(j) = x;
        std::slice::from_raw_parts(p, n)
    };
    let r: OWNER<[TYPE]> = OWNER::from(v);
    assert!(r.len() == n && EQUAL);
}
"""
VEC = """use PATH;

fn main() {LENGTH
    let mut v = vec![0TYPE; n];
    v[j] = x;
    let r: OWNER<[TYPE]> = OWNER::from(v);
    assert!(r.len() == n && r[i] OP if i == j { x } else { 0 });
}
"""
UNINIT = """use PATH;

fn main() {LENGTH
    let mut r = OWNER::<[TYPE]>::new_uninit_slice(n);
    let s = SLICE;
    s[i].write(x);
    assert!(r.len() == n && unsafe { r[i].assume_init_read() } OP x);
}
"""
RAW = """use PATH;
use WEAK;

fn main() {LENGTH
    let mut v = vec![0TYPE; n];
    v[j] = x;
    let r: OWNER<[TYPE]> = OWNER::from(v);
    CALL
    assert!(r.len() == n && r[i] == if i == j { x } else { 0 });
    assert!((OWNER::strong_count(&r), OWNER::weak_count(&r)) OP COUNTS);
}
"""
RAW_CALLS = {
    "from_raw": ("let r = unsafe { OWNER::from_raw(OWNER::into_raw(r)) };", "(1, 0)"),
    "increment": ("unsafe { OWNER::increment_strong_count(OWNER::as_ptr(&r)) };", "(2, 0)"),
    "decrement": (
        "unsafe { OWNER::decrement_strong_count(OWNER::into_raw(r.clone())) };",
        "(1, 0)",
    ),
    "weak": (
        "let _w = unsafe { Weak::from_raw(Weak::into_raw(OWNER::downgrade(&r))) };",
        "(1, 1)",
    ),
}


def crates():
    for owner, path in OWNERS.items():
        shared = f"{owner}::get_mut(&mut r).unwrap()"
        templates = [(f"from_{t}", FROM, t) for t in TYPES]
        templates += [("vec_u32", VEC, "u32"), ("uninit_u32", UNINIT, "u32")]
        if owner != "Box":
            for name, (call, counts) in RAW_CALLS.items():
                template = RAW.replace("CALL", call).replace("COUNTS", counts)
                templates += [(f"raw_{name}_{t}", template, t) for t in TYPES[:5]]
        for name, template, rust_type in templates:
            equal = FLOATS_EQUAL if rust_type[0] == "f" else "r[i] == v[i]"
            for suffix, op, condition in (("", "==", f"({equal})"), ("_fail", "!=", f"!({equal})")):
                source = template
                for key, value in (
                    ("LENGTH", LENGTH),
                    ("SLICE", "&mut r[..]" if owner == "Box" else shared),
                    ("PATH", path),
                    ("WEAK", path.replace(owner, "Weak")),
                    ("OWNER", owner),
                    ("TYPE", rust_type),
                    ("EQUAL", condition),
                    ("OP", op),
                ):
                    source = source.replace(key, value)
                yield f"{owner.lower()}_{name}{suffix}", source


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for name, source in crates():
        crate = Path(sys.argv[1]) / name
        crate.mkdir(parents=True, exist_ok=True)
        (crate / "main.rs").write_text(source)


if __name__ == "__main__":
    main()
