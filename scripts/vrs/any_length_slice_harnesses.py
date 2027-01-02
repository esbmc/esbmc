#!/usr/bin/env python3
"""Write harness crates of Challenges 26 (`Rc`), 27 (`Arc`) and 29 (`Box`) whose
slices have any length, for the native Rust frontend, one directory per harness,
each with a main.rs.

`*_from_*` makes an `Rc`, `Arc` or `Box` of a slice of each primitive type,
`*_vec_*` of a `Vec`, and `*_uninit_*` calls `new_uninit_slice`. `*_raw_*` passes the
pointer of an `Rc`, `Arc` or `Box` to one of the functions that take one.
`*_get_mut_unchecked_*` writes through one of two pointers to a slice or `str`. The length is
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

# A borrowed slice `v` of any length, zero but for one value, for the crates below.
SOURCE = FROM[:FROM.index("    let r: ")].replace("use PATH;",
                                                  "#[allow(unused_imports)]\nuse PATH;")
# Each body ends with the condition to assert; OP is `!=` in the `_fail` twin.
SHARED_BODIES = {
    "make_mut_shared": (
        """let y = esbmc::any_TYPE();
    let mut r: OWNER<[TYPE]> = OWNER::from(v);
    let s = r.clone();
    OWNER::make_mut(&mut r)[i] = y;""",
        "r[i] OP y && s[i] == v[i] && r.len() == n && OWNER::strong_count(&s) == 1",
    ),
    "make_mut_weak": (
        """let y = esbmc::any_TYPE();
    let mut r: OWNER<[TYPE]> = OWNER::from(v);
    let w = OWNER::downgrade(&r);
    OWNER::make_mut(&mut r)[j] = y;""",
        "r[i] OP (if i == j { y } else { 0 }) && r.len() == n && w.upgrade().is_none()",
    ),
    "make_mut_unique": (
        """let y = esbmc::any_TYPE();
    let mut r: OWNER<[TYPE]> = OWNER::from(v);
    OWNER::make_mut(&mut r)[i] = y;""",
        "r[i] OP y && r.len() == n && OWNER::strong_count(&r) == 1",
    ),
    "weak": (
        """let r: OWNER<[TYPE]> = OWNER::from(v);
    let w = OWNER::downgrade(&r);
    let s = w.upgrade().unwrap();
    drop(r);""",
        "s[i] OP v[i] && s.len() == n && OWNER::strong_count(&s) == 1",
    ),
    "from_box": (
        """let b: Box<[TYPE]> = Box::from(v);
    let r: OWNER<[TYPE]> = OWNER::from(b);""",
        "r[i] OP v[i] && r.len() == n",
    ),
}
COMMON_BODIES = {
    "try_from": (
        """let r: OWNER<[TYPE]> = OWNER::from(v);
    let k = i % 4;
    let a = <OWNER<[TYPE; 4]>>::try_from(r);""",
        "match a { Ok(a) => n == 4 && a[k] OP v[k], Err(r) => n != 4 && r[i] OP v[i] }",
    ),
    "zeroed": (
        """let mut r = unsafe { OWNER::<[TYPE]>::new_zeroed_slice(n).assume_init() };
    OWNER_GET_MUT[j] = x;""",
        "r[i] OP v[i] && r.len() == n",
    ),
}
BOX_BODIES = {
    "clone": ("let b: Box<[TYPE]> = Box::from(v);\n    let r = b.clone();",
              "r[i] OP b[i] && r[i] == v[i] && r.len() == n"),
    "into_vec": ("let b: Box<[TYPE]> = Box::from(v);\n    let r = b.into_vec();",
                 "r[i] OP v[i] && r.len() == n"),
}
STR = """esbmc::assume(x < 0x80);
    let t = unsafe { std::str::from_utf8_unchecked(v) };
    """
STR_CONDITION = "r.as_bytes()[i] OP v[i] && r.len() == n"
STR_BODIES = {
    "from_str": (STR + "let r: OWNER<str> = OWNER::from(t);", STR_CONDITION),
    "from_string":
    (STR + "let s = String::from(t);\n    let r: OWNER<str> = OWNER::from(s);", STR_CONDITION),
    "str_bytes": (
        STR + "let s: OWNER<str> = OWNER::from(t);\n    let r: OWNER<[u8]> = OWNER::from(s);",
        "r[i] OP v[i] && r.len() == n",
    ),
}
# The functions of `Box` that take a pointer, on the pointer of the box `b`.
BOX_RAW_CALLS = {
    "from_raw":
    "unsafe { Box::from_raw(Box::into_raw(b)) }",
    "from_raw_in":
    "{ let (p, a) = Box::into_raw_with_allocator(b); unsafe { Box::from_raw_in(p, a) } }",
    "from_non_null":
    "unsafe { Box::from_non_null(Box::into_non_null(b)) }",
    "from_non_null_in":
    "{ let (p, a) = Box::into_non_null_with_allocator(b); unsafe { Box::from_non_null_in(p, a) } }",
}
BOX_RAW_FEATURES = "#![feature(allocator_api, box_vec_non_null)]\n"
BOX_STR_BODIES = {
    "str_clone": (STR + "let b: Box<str> = Box::from(t);\n    let r = b.clone();", STR_CONDITION),
    "into_string":
    (STR + "let b: Box<str> = Box::from(t);\n    let r = b.into_string();", STR_CONDITION),
}


def operations(owner):
    """The crates of `owner` that call a function on a slice or a string of any length."""
    bodies = {**COMMON_BODIES, **(BOX_BODIES if owner == "Box" else SHARED_BODIES)}
    strings = {**STR_BODIES, **(BOX_STR_BODIES if owner == "Box" else {})}
    cases = [(f"{n}_{t}", b, t) for n, b in bodies.items() for t in ("u8", "u32", "i64")]
    cases += [(n, b, "u8") for n, b in strings.items()]
    get_mut = "r" if owner == "Box" else f"{owner}::get_mut(&mut r).unwrap()"
    for name, (body, condition), rust_type in cases:
        for suffix, op in (("", "=="), ("_fail", "!=")):
            source = SOURCE + f"    {body}\n    assert!({condition.replace('OP', op)});\n}}\n"
            source = source.replace("LENGTH", LENGTH).replace("PATH", OWNERS[owner])
            source = source.replace("OWNER_GET_MUT", get_mut).replace("OWNER", owner)
            yield f"{owner.lower()}_{name}{suffix}", source.replace("TYPE", rust_type)


def box_raw():
    """The crates that pass the pointer of a `Box<[T]>` or `Box<str>` back to `Box`."""
    for name, call in BOX_RAW_CALLS.items():
        cases = [(t, f"let b: Box<[{t}]> = Box::from(v);", "r[i] OP v[i] && r.len() == n", t)
                 for t in TYPES[:5]]
        cases.append(("str", STR + "let b: Box<str> = Box::from(t);", STR_CONDITION, "u8"))
        for kind, make, condition, rust_type in cases:
            for suffix, op in (("", "=="), ("_fail", "!=")):
                source = BOX_RAW_FEATURES + SOURCE + f"    {make}\n    let r = {call};\n"
                source += f"    assert!({condition.replace('OP', op)});\n}}\n"
                source = source.replace("LENGTH", LENGTH).replace("PATH", OWNERS["Box"])
                yield f"box_raw_{name}_{kind}{suffix}", source.replace("TYPE", rust_type)


def get_mut_unchecked(owner):
    """The crates that write to a shared `owner<[T]>` or `owner<str>` and read the other pointer."""
    write = "let s = r.clone();\n    "
    write += f"let m = unsafe {{ {owner}::get_mut_unchecked(&mut r) }};\n    "
    make = f"let y = esbmc::any_TYPE();\n    let mut r: {owner}<[TYPE]> = {owner}::from(v);\n    "
    counts = f" && s.len() == n && {owner}::strong_count(&s) == 2"
    cases = [(t, make + write + "m[j] = y;", "s[i] OP (if i == j { y } else { 0 })", t)
             for t in TYPES[:5]]
    text = f"let mut r: {owner}<str> = {owner}::from(t);\n    "
    cases.append(("str", STR + text + write + "m[j..j + 1].make_ascii_uppercase();",
                  "s.as_bytes()[i] OP v[i].to_ascii_uppercase()", "u8"))
    for kind, body, condition, rust_type in cases:
        for suffix, op in (("", "=="), ("_fail", "!=")):
            source = "#![feature(get_mut_unchecked)]\n" + SOURCE + f"    {body}\n"
            source += f"    assert!({condition.replace('OP', op)}{counts});\n}}\n"
            source = source.replace("LENGTH", LENGTH).replace("PATH", OWNERS[owner])
            yield (f"{owner.lower()}_get_mut_unchecked_{kind}{suffix}",
                   source.replace("TYPE", rust_type))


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
        yield from operations(owner)
        if owner != "Box":
            yield from get_mut_unchecked(owner)
    yield from box_raw()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for name, source in crates():
        crate = Path(sys.argv[1]) / name
        crate.mkdir(parents=True, exist_ok=True)
        (crate / "main.rs").write_text(source)


if __name__ == "__main__":
    main()
