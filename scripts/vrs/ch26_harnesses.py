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


def main():
    out = Path(sys.argv[1])
    for name, src in cases.items():
        d = out / f"rc_{name}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(src.lstrip("\n"))
    print(len(cases), "crates")


main()
