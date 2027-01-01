#!/usr/bin/env python3
"""Write the Challenge 26 (`alloc::rc::Rc` and `rc::Weak`) harness crates for
the native Rust frontend, one directory per harness, each with a main.rs.

Every harness calls the public `Rc`/`Weak` method named in the challenge on a
nondeterministic payload and states the specification as assertions on the
payload and on `strong_count`/`weak_count`. A `_fail` crate violates the
method's precondition or asserts a wrong value and must read FAILED. The
harnesses use alloc's own bodies; no code is copied. They are not Kani's
`proof_for_contract` harnesses and carry no contracts.

usage: ch26_harnesses.py <output directory>
"""
import sys
from pathlib import Path

cases = {}


def case(name, body, pre="use std::rc::{Rc, Weak};\n"):
    cases[name] = pre + body


for t in ("u8", "u32", "i64"):
    case(f"new_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let r = Rc::new(x);
    assert!(*r == x);
    assert!(Rc::strong_count(&r) == 1 && Rc::weak_count(&r) == 0);
}}
''')
    case(f"new_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let r = Rc::new(x);
    assert!(*r != x);
}}
''')
    case(f"clone_drop_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let b = Rc::clone(&a);
    assert!(Rc::strong_count(&a) == 2 && Rc::ptr_eq(&a, &b) && *b == x);
    drop(b);
    assert!(Rc::strong_count(&a) == 1);
}}
''')
    case(f"try_unwrap_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    match Rc::try_unwrap(a) {{
        Ok(v) => assert!(v == x),
        Err(_) => panic!(),
    }}
    let a = Rc::new(x);
    let b = a.clone();
    assert!(Rc::try_unwrap(a).is_err());
    assert!(Rc::strong_count(&b) == 1);
}}
''')
    case(f"try_unwrap_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let _b = a.clone();
    assert!(Rc::try_unwrap(a).is_ok());
}}
''')
    case(f"into_inner_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let b = a.clone();
    assert!(Rc::into_inner(a).is_none());
    assert!(Rc::into_inner(b) == Some(x));
}}
''')
    case(f"get_mut_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let y = esbmc::any_{t}();
    let mut a = Rc::new(x);
    *Rc::get_mut(&mut a).unwrap() = y;
    assert!(*a == y);
    let b = a.clone();
    assert!(Rc::get_mut(&mut a).is_none());
    drop(b);
    assert!(Rc::get_mut(&mut a).is_some());
}}
''')
    case(f"get_mut_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let mut a = Rc::new(x);
    let _b = a.clone();
    assert!(Rc::get_mut(&mut a).is_some());
}}
''')
    case(f"downgrade_upgrade_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let w = Rc::downgrade(&a);
    assert!(Rc::weak_count(&a) == 1);
    assert!(*w.upgrade().unwrap() == x);
    drop(a);
    assert!(w.upgrade().is_none());
}}
''')
    case(f"as_ptr_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let p = Rc::as_ptr(&a);
    assert!(unsafe {{ *p }} == x);
}}
''')
    case(f"into_raw_from_raw_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let p = Rc::into_raw(a);
    let a = unsafe {{ Rc::from_raw(p) }};
    assert!(*a == x && Rc::strong_count(&a) == 1);
}}
''')
    case(f"increment_strong_count_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let p = Rc::into_raw(a);
    unsafe {{ Rc::increment_strong_count(p) }};
    let a = unsafe {{ Rc::from_raw(p) }};
    assert!(Rc::strong_count(&a) == 2);
    unsafe {{ Rc::decrement_strong_count(p) }};
    assert!(Rc::strong_count(&a) == 1 && *a == x);
}}
''')
    case(f"decrement_strong_count_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let p = Rc::into_raw(a);
    unsafe {{ Rc::decrement_strong_count(p) }};
    let a = unsafe {{ Rc::from_raw(p) }};
    assert!(*a == x);
}}
''')
    case(f"weak_into_raw_from_raw_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let w = Rc::downgrade(&a);
    let p = Weak::into_raw(w);
    let w = unsafe {{ Weak::from_raw(p) }};
    assert!(*w.upgrade().unwrap() == x && Rc::weak_count(&a) == 1);
}}
''')
    case(f"default_{t}", f'''
fn main() {{
    let a: Rc<{t}> = Rc::default();
    assert!(*a == 0 && Rc::strong_count(&a) == 1);
}}
''')
    case(f"new_uninit_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let mut a = Rc::<{t}>::new_uninit();
    Rc::get_mut(&mut a).unwrap().write(x);
    let a = unsafe {{ a.assume_init() }};
    assert!(*a == x);
}}
''')
    case(f"new_uninit_unwritten_{t}_fail", f'''
fn main() {{
    let a = Rc::<{t}>::new_uninit();
    let a = unsafe {{ a.assume_init() }};
    assert!(Rc::strong_count(&a) == 1);
}}
''')
    case(f"new_zeroed_{t}", f'''
fn main() {{
    let a = Rc::<{t}>::new_zeroed();
    let a = unsafe {{ a.assume_init() }};
    assert!(*a == 0);
}}
''')
    case(f"pin_{t}", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let p = Rc::pin(x);
    assert!(*p == x);
}}
''')
    case(f"ptr_eq_{t}_fail", f'''
fn main() {{
    let x = esbmc::any_{t}();
    let a = Rc::new(x);
    let b = Rc::new(x);
    assert!(Rc::ptr_eq(&a, &b));
}}
''')

case("from_slice_copy", '''
fn main() {
    let x = esbmc::any_u8();
    let s = [x, 7u8];
    let r: Rc<[u8]> = Rc::from(&s[..]);
    assert!(r.len() == 2 && r[0] == x && r[1] == 7);
}
''')
case("from_vec", '''
fn main() {
    let x = esbmc::any_u8();
    let r: Rc<[u8]> = Rc::from(vec![x, 7u8]);
    assert!(r.len() == 2 && r[0] == x);
}
''')
case("from_box", '''
fn main() {
    let x = esbmc::any_u8();
    let r: Rc<u8> = Rc::from(Box::new(x));
    assert!(*r == x);
}
''')
case("new_cyclic", '''
fn main() {
    let x = esbmc::any_u8();
    struct S { v: u8, me: Weak<S> }
    let r = Rc::new_cyclic(|w| S { v: x, me: w.clone() });
    assert!(r.v == x && Rc::ptr_eq(&r, &r.me.upgrade().unwrap()));
}
''')
case("downcast", '''
use std::any::Any;
fn main() {
    let x = esbmc::any_u8();
    let r: Rc<dyn Any> = Rc::new(x);
    assert!(*r.downcast::<u8>().unwrap() == x);
}
''', pre="use std::rc::Rc;\n")
case("make_mut", '''
fn main() {
    let x = esbmc::any_u8();
    let mut a = Rc::new(x);
    let b = a.clone();
    *Rc::make_mut(&mut a) = x.wrapping_add(1);
    assert!(*b == x && *a == x.wrapping_add(1));
}
''')
case("unwrap_or_clone", '''
fn main() {
    let x = esbmc::any_u8();
    let a = Rc::new(x);
    let b = a.clone();
    assert!(Rc::unwrap_or_clone(a) == x);
    assert!(Rc::unwrap_or_clone(b) == x);
}
''')

SLICES = {
    "from_box_slice": ("""
    let b: Box<[u16]> = Box::new([x, 7]);
    let r: Rc<[u16]> = Rc::from(b);""", "r.len() == 2 && r[1] == 7", "r[0] == x", "r[0] != x"),
    "from_slice_clone": ("""
    let s = [Box::new(x), Box::new(7)];
    let r: Rc<[Box<u16>]> = Rc::from(&s[..]);
    drop(s);""", "r.len() == 2 && *r[1] == 7", "*r[0] == x", "*r[0] != x"),
    "from_array": ("""
    let r: Rc<[u16]> = Rc::from([x, 7]);""", "r.len() == 2 && r[1] == 7", "r[0] == x", "r[0] != x"),
    "from_str": ("""
    let r: Rc<str> = Rc::from("ab");
    let r: Rc<[u8]> = r.into();""", "r.len() == 2 && x == x", "r[1] == b'b'", "r[1] == b'a'"),
    "collect": ("""
    let r: Rc<[u16]> = [x, 7].into_iter().collect();""", "r.len() == 2 && r[1] == 7", "r[0] == x", "r[0] != x"),
    "slice_make_mut": ("""
    let mut r: Rc<[u16]> = Rc::from(&[1u16, 7][..]);
    let q = r.clone();
    Rc::make_mut(&mut r)[0] = x;""", "r.len() == 2 && q[0] == 1", "r[0] == x", "r[1] == x"),
    "new_uninit_slice": ("""
    let mut r = Rc::<[u16]>::new_uninit_slice(2);
    let s = Rc::get_mut(&mut r).unwrap();
    s[0].write(x);
    s[1].write(7);
    let r = unsafe { r.assume_init() };""", "r.len() == 2 && r[1] == 7", "r[0] == x", "r[0] != x"),
    "new_zeroed_slice": ("""
    let r = Rc::<[u16]>::new_zeroed_slice(3);
    let r = unsafe { r.assume_init() };""", "r.len() == 3 && r[2] == 0", "r[0] == 0", "r[0] == x"),
}
for slice_name, (setup, always, holds, fails) in SLICES.items():
    for suffix, last in (("", holds), ("_fail", fails)):
        case(slice_name + suffix, f"""
fn main() {{
    let x = esbmc::any_u16();{setup}
    assert!({always});
    assert!({last});
}}
""")
case("new_uninit_slice_partial_fail", """
fn main() {
    let mut r = Rc::<[u16]>::new_uninit_slice(2);
    Rc::get_mut(&mut r).unwrap()[0].write(esbmc::any_u16());
    let _r = unsafe { r.assume_init() };
}
""")

# `downcast_unchecked` to the type of the value, and to another of its layout.
for t, other in (("u8", "i8"), ("u32", "i32"), ("i64", "u64")):
    for suffix, to, check in (("", t, "=="), ("_value_fail", t, "!="), ("_wrong_fail", other, "==")):
        case(f"downcast_unchecked_{t}{suffix}", f"""#![feature(downcast_unchecked)]
use std::any::Any;
use std::rc::Rc;

fn main() {{
    let x = esbmc::any_{t}();
    let r: Rc<dyn Any> = Rc::new(x);
    let d = unsafe {{ r.downcast_unchecked::<{to}>() }};
    assert!(*d {check} x as {to} && Rc::strong_count(&d) == 1);
}}
""", pre="")

# The functions that take the allocator, and `get_mut_unchecked`: a body, a true
# assertion and, for the `_fail` crate, a false one or a call outside the contract.
ALLOCATOR = {
    "from_raw_in": ("""
    let (p, alloc) = Rc::into_raw_with_allocator(Rc::new_in(x, Global));
    let a = unsafe { Rc::from_raw_in(p, alloc) };""", "*a == x && Rc::strong_count(&a) == 1", """
    let _a = std::mem::ManuallyDrop::new(unsafe { Rc::from_raw_in(&x, Global) });"""),
    "increment_strong_count_in": ("""
    let a = Rc::new(x);
    unsafe { Rc::increment_strong_count_in(Rc::as_ptr(&a), Global) };""", "*a == x && Rc::strong_count(&a) == 2", """
    let w = Rc::downgrade(&Rc::new(x));
    unsafe { Rc::increment_strong_count_in(w.as_ptr(), Global) };"""),
    "decrement_strong_count_in": ("""
    let a = Rc::new(x);
    unsafe { Rc::decrement_strong_count_in(Rc::into_raw(a.clone()), Global) };""", "*a == x && Rc::strong_count(&a) == 1", """
    let w = Rc::downgrade(&Rc::new(x));
    unsafe { Rc::decrement_strong_count_in(w.as_ptr(), Global) };"""),
    "weak_from_raw_in": ("""
    let a = Rc::new(x);
    let (p, alloc) = Rc::downgrade(&a).into_raw_with_allocator();
    let w = unsafe { Weak::from_raw_in(p, alloc) };""", "*w.upgrade().unwrap() == x && Rc::weak_count(&a) == 1", """
    let _w = std::mem::ManuallyDrop::new(unsafe { Weak::from_raw_in(&x, Global) });"""),
    "get_mut_unchecked": ("""
    let mut a = Rc::new(0);
    *unsafe { Rc::get_mut_unchecked(&mut a) } = x;""", "*a == x", None),
    "get_mut_unchecked_shared": ("""
    let mut a = Rc::new(0);
    let b = a.clone();
    *unsafe { Rc::get_mut_unchecked(&mut a) } = x;""", "*b == x && Rc::strong_count(&b) == 2", None),
    "new_uninit_in": ("""
    let mut a = Rc::new_uninit_in(Global);
    Rc::get_mut(&mut a).unwrap().write(x);
    let a = unsafe { a.assume_init() };""", "*a == x", """
    let _a: Rc<TYPE> = unsafe { Rc::new_uninit_in(Global).assume_init() };"""),
    "new_zeroed_in": ("""
    let a: Rc<TYPE> = unsafe { Rc::new_zeroed_in(Global).assume_init() };""", "*a == 0", None),
    "try_new": ("""
    let a = Rc::try_new(x).unwrap();""", "*a == x", None),
    "try_new_in": ("""
    let a = Rc::try_new_in(x, Global).unwrap();""", "*a == x", None),
    "try_new_uninit": ("""
    let mut a = Rc::try_new_uninit().unwrap();
    Rc::get_mut(&mut a).unwrap().write(x);
    let a = unsafe { a.assume_init() };""", "*a == x", """
    let _a: Rc<TYPE> = unsafe { Rc::try_new_uninit().unwrap().assume_init() };"""),
    "try_new_uninit_in": ("""
    let mut a = Rc::try_new_uninit_in(Global).unwrap();
    Rc::get_mut(&mut a).unwrap().write(x);
    let a = unsafe { a.assume_init() };""", "*a == x", """
    let _a: Rc<TYPE> = unsafe { Rc::try_new_uninit_in(Global).unwrap().assume_init() };"""),
    "try_new_zeroed": ("""
    let a: Rc<TYPE> = unsafe { Rc::try_new_zeroed().unwrap().assume_init() };""", "*a == 0", None),
    "try_new_zeroed_in": ("""
    let a: Rc<TYPE> = unsafe { Rc::try_new_zeroed_in(Global).unwrap().assume_init() };""", "*a == 0", None),
    "pin_in": ("""
    let a = Rc::pin_in(x, Global);""", "*a == x", None),
    "new_cyclic_in": ("""
    struct S { v: TYPE, me: Weak<S> }
    let a = Rc::new_cyclic_in(|w| S { v: x, me: w.clone() }, Global);""", "a.me.upgrade().unwrap().v == x", None),
    "new_uninit_slice_in": ("""
    let mut a = Rc::<[TYPE]>::new_uninit_slice_in(2, Global);
    for e in Rc::get_mut(&mut a).unwrap() {
        e.write(x);
    }
    let a = unsafe { a.assume_init() };""", "a.len() == 2 && a[1] == x", """
    let mut a = Rc::<[TYPE]>::new_uninit_slice_in(2, Global);
    Rc::get_mut(&mut a).unwrap()[1].write(x);
    let _a = unsafe { a.assume_init() };"""),
    "new_zeroed_slice_in": ("""
    let a = unsafe { Rc::<[TYPE]>::new_zeroed_slice_in(3, Global).assume_init() };""", "a.len() == 3 && a[2] == 0", None),
    "into_array": ("""
    let a: Rc<[TYPE]> = Rc::from(&[x, 7][..]);
    let a = a.into_array::<2>().unwrap();""", "*a == [x, 7]", """
    let a: Rc<[TYPE]> = Rc::from(&[x, 7][..]);
    assert!(a.into_array::<3>().is_some());"""),
}
for t in ("u8", "u32", "i64"):
    for function, (setup, holds, violates) in ALLOCATOR.items():
        feature = {"into_array": "alloc_slice_into_array"}.get(function, "allocator_api")
        feature = "get_mut_unchecked" if "unchecked" in function else feature
        for suffix, last in (
            ("", f"{setup}\n    assert!({holds});"),
            ("_fail", violates or f"{setup}\n    assert!(!({holds}));"),
        ):
            case(f"{function}_{t}{suffix}", f"""#![feature({feature})]
#![allow(unused_imports)]
{"use std::alloc::Global;" if feature == "allocator_api" else ""}
use std::rc::{{Rc, Weak}};

fn main() {{
    let x = esbmc::any_{t}();{last.replace("TYPE", t)}
}}
""", pre="")

# `UniqueRc` (feature `unique_rc_arc`): a body, a true assertion and, for the
# `_fail` crate, its negation or a use outside the contract.
UNIQUE = {
    "new": ("""
    let u = UniqueRc::new(x);""", "*u == x", None),
    "new_in": ("""
    let u = UniqueRc::new_in(x, std::alloc::Global);""", "*u == x", None),
    "deref_mut": ("""
    let mut u = UniqueRc::new(0);
    *u = x;""", "*u == x", None),
    "into_rc": ("""
    let a = UniqueRc::into_rc(UniqueRc::new(x));""", "*a == x && Rc::strong_count(&a) == 1 && Rc::weak_count(&a) == 0", None),
    "downgrade": ("""
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);""", "w.upgrade().is_none() && w.strong_count() == 0 && *u == x", None),
    "downgrade_into_rc": ("""
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);
    let a = UniqueRc::into_rc(u);""", "*w.upgrade().unwrap() == x && Rc::weak_count(&a) == 1", None),
    "downgrade_drop": ("""
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);
    drop(u);""", "w.upgrade().is_none()", """
    let u = UniqueRc::new(x);
    let p: *const TYPE = &*u;
    let w = UniqueRc::downgrade(&u);
    drop(u);
    drop(w);
    assert!(unsafe { *p } == x);"""),
    "from_raw": ("""
    let u = UniqueRc::new(x);
    let p = UniqueRc::downgrade(&u).into_raw();
    let a = UniqueRc::into_rc(u);
    unsafe { Rc::increment_strong_count(p) };
    let b = unsafe { Rc::from_raw(p) };
    drop(unsafe { Weak::from_raw(p) });""", "*b == x && Rc::strong_count(&a) == 2", """
    let u = UniqueRc::new(x);
    let w = UniqueRc::downgrade(&u);
    let _a = std::mem::ManuallyDrop::new(unsafe { Rc::from_raw(w.as_ptr()) });"""),
    "slice": ("""
    let mut u: UniqueRc<[TYPE]> = UniqueRc::new([0, x]);
    u.swap(0, 1);
    let a = UniqueRc::into_rc(u);""", "a.len() == 2 && a[0] == x && a[1] == 0", None),
    "dyn": ("""
    let u: UniqueRc<dyn std::any::Any> = UniqueRc::new(x);""", "u.downcast_ref::<TYPE>() == Some(&x)", None),
    "cyclic": ("""
    struct S { v: TYPE, me: Weak<S> }
    let mut u = UniqueRc::new(S { v: x, me: Weak::new() });
    u.me = UniqueRc::downgrade(&u);
    let a = UniqueRc::into_rc(u);""", "a.me.upgrade().unwrap().v == x", None),
}
for t in ("u8", "u32", "i64"):
    for function, (setup, holds, violates) in UNIQUE.items():
        feature = "unique_rc_arc, allocator_api" if function == "new_in" else "unique_rc_arc"
        for suffix, last in (
            ("", f"{setup}\n    assert!({holds});"),
            ("_fail", violates or f"{setup}\n    assert!(!({holds}));"),
        ):
            case(f"unique_{function}_{t}{suffix}", f"""#![feature({feature})]
#![allow(unused_imports)]
use std::rc::{{Rc, UniqueRc, Weak}};

fn main() {{
    let x = esbmc::any_{t}();{last.replace("TYPE", t)}
}}
""", pre="")


def main():
    out = Path(sys.argv[1])
    for name, src in cases.items():
        d = out / f"rc_{name}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(src.lstrip("\n"))
    print(len(cases), "crates")


main()
