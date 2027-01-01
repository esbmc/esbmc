#!/usr/bin/env python3
"""Write the Challenge 29 (`alloc::boxed`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

Every harness calls the public `Box` function named in the challenge on a
nondeterministic payload and asserts the specification (the value survives,
the pointer round-trips). A `_fail` crate asserts a wrong value or violates a
safety precondition and must read FAILED. The harnesses call alloc's own
bodies; no code is copied. They are not Kani's `proof_for_contract`
harnesses and carry no contracts.

usage: ch29_harnesses.py <output directory>
"""
import sys
from pathlib import Path

cases = {}


def case(name, body):
    cases[name] = body


for t in ("u8", "u32", "i64"):
    case(f"new_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b = Box::new(x);
    assert!(*b == x);
}}
''')
    case(f"new_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b = Box::new(x);
    assert!(*b != x);
}}
''')
    case(f"into_raw_from_raw_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let p = Box::into_raw(Box::new(x));
    let b = unsafe {{ Box::from_raw(p) }};
    assert!(*b == x);
}}
''')
    case(f"from_raw_interior_{t}_fail", f'''
fn main() {{
    let mut v = esbmc::any_{t}();
    let b = unsafe {{ Box::from_raw(&mut v as *mut {t}) }};
    assert!(*b == v);
}}
''')
    case(f"from_raw_twice_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let p = Box::into_raw(Box::new(x));
    let a = unsafe {{ Box::from_raw(p) }};
    let b = unsafe {{ Box::from_raw(p) }};
    assert!(*a == *b);
}}
''')
    case(f"from_non_null_{t}", f'''
#![feature(box_vec_non_null)]
use std::ptr::NonNull;
fn main() {{
    let x = esbmc::any_{t}();
    let p: NonNull<{t}> = Box::into_non_null(Box::new(x));
    let b = unsafe {{ Box::from_non_null(p) }};
    assert!(*b == x);
}}
''')
    case(f"leak_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let r: &mut {t} = Box::leak(Box::new(x));
    assert!(*r == x);
    *r = x.wrapping_add(1);
    assert!(*r == x.wrapping_add(1));
}}
''')
    case(f"default_{t}", f'''
fn main() {{
    let b: Box<{t}> = Box::default();
    assert!(*b == 0);
}}
''')
    case(f"clone_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Box::new(x);
    let mut b = a.clone();
    assert!(*a == *b);
    *b = x.wrapping_add(1);
    assert!(*a == x && *b != x);
}}
''')
    case(f"clone_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Box::new(x);
    let b = a.clone();
    assert!(*a != *b);
}}
''')
    case(f"default_{t}_fail", f'''
fn main() {{
    let b: Box<{t}> = Box::default();
    assert!(*b == 1);
}}
''')
    case(f"new_uninit_write_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b = Box::<{t}>::new_uninit();
    let b = Box::write(b, x);
    assert!(*b != x);
}}
''')
    case(f"into_pin_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let p = Box::into_pin(Box::new(x));
    assert!(*p == x);
}}
''')
    case(f"pin_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let p = Box::pin(x);
    assert!(*p == x);
}}
''')
    case(f"new_uninit_write_assume_init_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b = Box::<{t}>::new_uninit();
    let b = Box::write(b, x);
    assert!(*b == x);
}}
''')
    case(f"new_uninit_assume_init_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let mut b = Box::<{t}>::new_uninit();
    b.write(x);
    let b = unsafe {{ b.assume_init() }};
    assert!(*b == x);
}}
''')
    case(f"new_uninit_unwritten_{t}_fail", f'''
fn main() {{
    let b = Box::<{t}>::new_uninit();
    let _b = unsafe {{ b.assume_init() }};
}}
''')
    case(f"new_zeroed_{t}", f'''
fn main() {{
    let b = Box::<{t}>::new_zeroed();
    let b = unsafe {{ b.assume_init() }};
    assert!(*b == 0);
}}
''')
    case(f"into_boxed_slice_{t}", f'''
#![feature(box_into_boxed_slice)]
fn main() {{
    let x = esbmc::any_{t}();
    let s: Box<[{t}]> = Box::into_boxed_slice(Box::new(x));
    assert!(s.len() == 1 && s[0] == x);
}}
''')

for t in ("u8", "u32"):
    case(f"new_uninit_slice_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let mut s = Box::<[{t}]>::new_uninit_slice(2);
    s[0].write(x);
    s[1].write(7);
    let s = unsafe {{ s.assume_init() }};
    assert!(s.len() == 2 && s[0] == x && s[1] == 7);
}}
''')
    case(f"new_uninit_slice_partial_{t}_fail", f'''
fn main() {{
    let mut s = Box::<[{t}]>::new_uninit_slice(2);
    s[0].write(esbmc::any_{t}());
    let s = unsafe {{ s.assume_init() }};
    assert!(s.len() == 2);
}}
''')
    case(f"new_zeroed_slice_{t}", f'''
fn main() {{
    let s = Box::<[{t}]>::new_zeroed_slice(3);
    let s = unsafe {{ s.assume_init() }};
    assert!(s.len() == 3 && s[0] == 0 && s[2] == 0);
}}
''')
    case(f"from_slice_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = [x, 5];
    let b: Box<[{t}]> = Box::from(&a[..]);
    assert!(b.len() == 2 && b[0] == x && b[1] == 5);
}}
''')
    case(f"slice_clone_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b: Box<[{t}]> = Box::new([x, 5]);
    let c = b.clone();
    assert!(c.len() == 2 && c[0] == x && c[1] == 5);
}}
''')
    case(f"into_array_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b: Box<[{t}]> = Box::new([x, 5]);
    let a: Box<[{t}; 2]> = b.try_into().unwrap();
    assert!(a[0] == x && a[1] == 5);
}}
''')
    case(f"try_into_array_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let b: Box<[{t}]> = Box::new([x, 5]);
    let a: Result<Box<[{t}; 3]>, _> = b.try_into();
    assert!(a.is_ok());
}}
''')

case("str_from", '''
fn main() {
    let b: Box<str> = Box::from("ab");
    assert!(b.len() == 2 && b.as_bytes()[0] == b'a');
}
''')
case("str_clone", '''
fn main() {
    let b: Box<str> = Box::from("ab");
    let c = b.clone();
    assert!(c.len() == 2 && c.as_bytes()[1] == b'b');
}
''')
case("str_default", '''
fn main() {
    let b: Box<str> = Box::default();
    assert!(b.len() == 0);
}
''')
case("str_into_bytes", '''
fn main() {
    let b: Box<str> = Box::from("ab");
    let c: Box<[u8]> = b.into();
    assert!(c.len() == 2 && c[1] == b'b');
}
''')
case("downcast_ok", '''
use std::any::Any;
fn main() {
    let x = esbmc::any_u8();
    let b: Box<dyn Any> = Box::new(x);
    let c = b.downcast::<u8>().unwrap();
    assert!(*c == x);
}
''')
case("downcast_wrong_fail", '''
use std::any::Any;
fn main() {
    let x = esbmc::any_u8();
    let b: Box<dyn Any> = Box::new(x);
    assert!(b.downcast::<u32>().is_ok());
}
''')
case("thin_box", '''
#![feature(thin_box)]
use std::boxed::ThinBox;
fn main() {
    let x = esbmc::any_u8();
    let b = ThinBox::new(x);
    assert!(*b == x);
}
''')
case("box_from_value", '''
fn main() {
    let x = esbmc::any_u8();
    let b: Box<u8> = Box::from(x);
    assert!(*b == x);
}
''')

# The functions behind unstable features, with the allocator `Global`. A crate
# names only the features it uses, as Kani's rustc no longer has some of them.
FEATURES = {
    "allocator_api": ("Global", "try_new", "_with_allocator"),
    "alloc_slice_into_array": ("into_array",),
    "box_into_boxed_slice": ("into_boxed_slice",),
    "box_vec_non_null": ("into_non_null(", "from_non_null("),
    "thin_box": ("ThinBox",),
}


def unstable(name, body):
    features = [f for f, uses in FEATURES.items() if any(use in body for use in uses)]
    imports = [i for i in ("std::alloc::Global", "std::boxed::ThinBox", "std::ptr::NonNull")
               if i.rsplit("::", 1)[1] in body]
    head = f"#![feature({', '.join(features)})]\n" + "".join(f"use {i};\n" for i in imports)
    case(name, f"{head}fn main() {{\n{body}}}\n")


def pair(name, steps, holds, fails):
    """A crate that asserts `holds` after `steps`, and its twin that asserts `fails`."""
    for suffix, claim in (("", holds), ("_fail", fails)):
        unstable(name + suffix, f"{steps}    assert!({claim});\n")


def undefined(name, steps):
    """A crate that violates a safety contract."""
    unstable(name + "_fail", steps)


for t in ("u8", "u32", "i64"):
    any_x = f"    let x = esbmc::any_{t}();\n"
    length = f"""    let n = esbmc::any_usize();
    let i = esbmc::any_usize();
    esbmc::assume(n <= isize::MAX as usize / size_of::<{t}>() && i < n);
"""
    for name, value in {
        "new_in": "Box::new_in(x, Global)",
        "try_new": "Box::try_new(x).unwrap()",
        "try_new_in": "Box::try_new_in(x, Global).unwrap()",
        "pin_in": "Box::pin_in(x, Global)",
    }.items():
        pair(f"{name}_{t}", f"{any_x}    let b = {value};\n", "*b == x", "*b != x")
    for name, value in {
        "new_uninit_in": f"Box::<{t}>::new_uninit_in(Global)",
        "try_new_uninit": f"Box::<{t}>::try_new_uninit().unwrap()",
        "try_new_uninit_in": f"Box::<{t}>::try_new_uninit_in(Global).unwrap()",
    }.items():
        pair(f"{name}_{t}", f"""{any_x}    let mut b = {value};
    b.write(x);
    let b = unsafe {{ b.assume_init() }};
""", "*b == x", "*b != x")
        undefined(f"{name}_unwritten_{t}", f"""    let b = {value};
    let _b = unsafe {{ b.assume_init() }};
""")
    for name, value in {
        "new_zeroed_in": f"Box::<{t}>::new_zeroed_in(Global)",
        "try_new_zeroed": f"Box::<{t}>::try_new_zeroed().unwrap()",
        "try_new_zeroed_in": f"Box::<{t}>::try_new_zeroed_in(Global).unwrap()",
    }.items():
        pair(f"{name}_{t}", f"    let b = unsafe {{ {value}.assume_init() }};\n",
             "*b == 0", "*b != 0")
    for name, value in {
        "new_uninit_slice_in": f"Box::<[{t}]>::new_uninit_slice_in(n, Global)",
        "try_new_uninit_slice": f"Box::<[{t}]>::try_new_uninit_slice(n).unwrap()",
        "try_new_uninit_slice_in": f"Box::<[{t}]>::try_new_uninit_slice_in(n, Global).unwrap()",
    }.items():
        pair(f"{name}_{t}", f"""{length}{any_x}    let mut b = {value};
    b[i].write(x);
""", "b.len() == n && unsafe { b[i].assume_init() } == x", "b.len() != n")
        undefined(f"{name}_unwritten_{t}", f"""{length}    let b = {value};
    let _b = unsafe {{ b.assume_init() }};
""")
    for name, value in {
        "new_zeroed_slice_in": f"Box::<[{t}]>::new_zeroed_slice_in(n, Global)",
        "try_new_zeroed_slice": f"Box::<[{t}]>::try_new_zeroed_slice(n).unwrap()",
        "try_new_zeroed_slice_in": f"Box::<[{t}]>::try_new_zeroed_slice_in(n, Global).unwrap()",
    }.items():
        pair(f"{name}_{t}", f"{length}    let b = unsafe {{ {value}.assume_init() }};\n",
             "b.len() == n && b[i] == 0", "b[i] != 0")
    pair(f"try_slice_overflow_{t}", f"""    let n = esbmc::any_usize();
    esbmc::assume(n > isize::MAX as usize / size_of::<{t}>());
    let a = Box::<[{t}]>::try_new_uninit_slice(n);
    let b = Box::<[{t}]>::try_new_zeroed_slice_in(n, Global);
""", "a.is_err() && b.is_err()", "a.is_ok() || b.is_ok()")
    pair(f"into_boxed_slice_in_{t}", f"""{any_x}    let b = Box::into_boxed_slice(Box::new_in(x, Global));
""", "b.len() == 1 && b[0] == x", "b.len() != 1 || b[0] != x")
    pair(f"into_array_method_{t}", f"""{any_x}    let b: Box<[{t}]> = Box::new([1, x, 3]);
    let a: Box<[{t}; 3]> = b.into_array::<3>().unwrap();
""", "a[1] == x && a[2] == 3", "a[1] != x")
    pair(f"into_array_length_{t}", f"""{any_x}    let b: Box<[{t}]> = Box::new([1, x, 3]);
    let a = b.into_array::<2>();
""", "a.is_none()", "a.is_some()")
    for name, into, back in (
        ("from_raw_in", "Box::into_raw_with_allocator(b)", "Box::from_raw_in(p, a)"),
        ("from_non_null_in", "Box::into_non_null_with_allocator(b)", "Box::from_non_null_in(p, a)"),
        ("into_non_null", "(Box::into_non_null(b), ())", "Box::from_non_null(p)"),
    ):
        unused = "    let _ = a;\n" if name == "into_non_null" else ""
        setup = f"    let b = Box::new(x);\n    let (p, a) = {into};\n{unused}"
        pair(f"{name}_{t}", f"{any_x}{setup}    let b = unsafe {{ {back} }};\n",
             "*b == x", "*b != x")
        undefined(f"{name}_twice_{t}", f"""{any_x}{setup}    let b = unsafe {{ {back} }};
    drop(b);
    let _b = unsafe {{ {back} }};
""")
        stack = "&raw mut v" if name == "from_raw_in" else "NonNull::from(&mut v)"
        owner = "" if name == "into_non_null" else "    let a = Global;\n"
        undefined(f"{name}_stack_{t}", f"""    let mut v = esbmc::any_{t}();
    let p = {stack};
{owner}    std::mem::forget(unsafe {{ {back} }});
""")
        inner = "p as *mut u16" if name == "from_raw_in" else "p.cast::<u16>()"
        undefined(f"{name}_layout_{t}", f"""{any_x}{setup}    let p = {inner};
    std::mem::forget(unsafe {{ {back} }});
""")

# `Box::clone` of the primitive types that are not integers of at most 64 bits, and of a
# struct and an enum: each value, and one that differs from it (none for a type of one value).
for name, (t, value, other) in {
    "bool": ("bool", "x > 5", "x <= 5"),
    "char": ("char", "if x > 5 { 'a' } else { '\\u{10ffff}' }", "'b'"),
    "f64": ("f64", "x as f64", "x as f64 + 1.0"),
    "u128": ("u128", "(x as u128) << 90", "1"),
    "unit": ("()", "()", None),
    "array": ("[u32; 2]", "[x, 7]", "[x, 8]"),
    "array_nested": ("[[u8; 2]; 2]", "[[x as u8, 1], [2, 3]]", "[[x as u8, 1], [2, 4]]"),
    "array_empty": ("[u32; 0]", "[]", None),
    "array_bool": ("[bool; 2]", "[x > 5, true]", "[x > 5, false]"),
    "tuple": ("(u8, u32)", "(1, x)", "(2, x)"),
    "reference": ("&u32", "&x", "&y"),
    "pointer": ("*const u32", "&raw const x", "&raw const y"),
    "struct": ("S", "S { a: 1, b: x }", "S { a: 2, b: x }"),
    "enum": ("E", "if x > 5 { E::A(x) } else { E::B(1, 2) }", "E::C"),
}.items():
    setup = f"""    let x = esbmc::any_u32();
    let y = x ^ 1;
    let v: {t} = {value};
    let a = Box::new(v);
    let mut b = a.clone();
"""
    write = "" if other is None else f"    *b = {other};\n    assert!(*a == v && *b != v);\n"
    types = """
#[derive(Copy, Clone, PartialEq)]
struct S { a: u8, b: u32 }
#[derive(Copy, Clone, PartialEq)]
enum E { A(u32), B(u8, u16), C }
"""
    case(f"clone_{name}", f"{types}fn main() {{\n{setup}    assert!(*a == v && *b == v);\n{write}}}\n")
    case(f"clone_{name}_fail", f"{types}fn main() {{\n{setup}    assert!(*b != v);\n}}\n")

# `ThinBox`. Its `meta`, `with_header` and `header`, and `WithHeader::new`, `try_new` and
# `new_unsize_zst`, are private: `new`, `try_new`, `new_unsize`, `*b` and drop call them.
for t in ("u8", "u32", "i64"):
    any_x = f"    let x = esbmc::any_{t}();\n"
    for name, value in {
        "new": "ThinBox::new(x)",
        "try_new": "ThinBox::try_new(x).unwrap()",
        "from": "ThinBox::from(x)",
    }.items():
        pair(f"thin_{name}_{t}", f"{any_x}    let b = {value};\n", "*b == x", "*b != x")
    pair(f"thin_deref_mut_{t}", f"""{any_x}    let mut b = ThinBox::new(x);
    *b = x.wrapping_add(1);
""", "*b == x.wrapping_add(1)", "*b == x")
    pair(f"thin_slice_{t}", f"""{any_x}    let mut b = ThinBox::<[{t}]>::new_unsize([1, x, 3]);
    b[2] = x;
""", "b.len() == 3 && b[1] == x && b[2] == x", "b[2] == 3")
    pair(f"thin_slice_empty_{t}", f"""    let b = ThinBox::<[{t}]>::new_unsize([0; 0]);
""", "b.is_empty()", "b.len() == 1")
    pair(f"thin_dyn_{t}", f"""{any_x}    let mut b: ThinBox<dyn std::any::Any> = ThinBox::new_unsize(x);
    *b.downcast_mut::<{t}>().unwrap() ^= 1;
""", f"b.downcast_ref::<{t}>() == Some(&(x ^ 1))", f"b.downcast_ref::<{t}>() == Some(&x)")
    undefined(f"thin_drop_twice_{t}", f"""{any_x}    let a = ThinBox::new(x);
    let _b = unsafe {{ std::ptr::read(&a) }};
""")
    undefined(f"thin_slice_freed_{t}", f"""{any_x}    let b = ThinBox::<[{t}]>::new_unsize([x; 2]);
    let p = &raw const b[1];
    drop(b);
    assert!(unsafe {{ *p }} == x);
""")
pair("thin_dyn_zero_sized", """    let b: ThinBox<dyn std::any::Any> = ThinBox::new_unsize(());
""", "b.is::<()>()", "b.is::<u8>()")
pair("thin_drop", """    let drops = std::cell::Cell::new(0);
    struct D<'a>(&'a std::cell::Cell<u8>);
    impl Drop for D<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    drop(ThinBox::new(D(&drops)));
    drop(ThinBox::<[D]>::new_unsize([D(&drops), D(&drops)]));
""", "drops.get() == 3", "drops.get() == 2")

# `downcast` of the five `dyn` types that are not `dyn Any`: to the type of the value, and
# to another.
ERROR = """
#[derive(Debug)]
struct Code(u8);
impl std::fmt::Display for Code {
    fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Ok(())
    }
}
impl std::error::Error for Code {}
"""
for name, object_type in {
    "any_send": "std::any::Any + Send",
    "any_send_sync": "std::any::Any + Send + Sync",
    "error": "std::error::Error",
    "error_send": "std::error::Error + Send",
    "error_send_sync": "std::error::Error + Send + Sync",
}.items():
    types = ERROR if "error" in name else "\nstruct Code(u8);\n"
    setup = f"""{types}fn main() {{
    let x = esbmc::any_u8();
    let b: Box<dyn {object_type}> = Box::new(Code(x));
"""
    case(f"downcast_{name}", f"{setup}    assert!(b.downcast::<Code>().unwrap().0 == x);\n}}\n")
    case(f"downcast_{name}_fail", f"{setup}    assert!(b.downcast::<std::fmt::Error>().is_ok());\n}}\n")

# `downcast_unchecked` to the type of the value, and to another of its layout.
for name, object_type in {
    "any": "Any",
    "any_send": "Any + Send",
    "any_send_sync": "Any + Send + Sync",
}.items():
    for t, other in (("u8", "i8"), ("u32", "i32"), ("i64", "u64")):
        for suffix, to, check in (("", t, "=="), ("_value_fail", t, "!="), ("_wrong_fail", other, "==")):
            case(f"downcast_unchecked_{name}_{t}{suffix}", f"""
#![feature(downcast_unchecked)]
use std::any::Any;

fn main() {{
    let x = esbmc::any_{t}();
    let b: Box<dyn {object_type}> = Box::new(x);
    let d = unsafe {{ b.downcast_unchecked::<{to}>() }};
    assert!(*d {check} x as {to});
}}
""")

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, body in cases.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(body.lstrip("\n"))
    print(f"{len(cases)} crates")
