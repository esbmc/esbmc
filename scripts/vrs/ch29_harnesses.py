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
fn main() {{
    let x = esbmc::any_{t}();
    let s: Box<[{t}]> = Box::new(x).into_boxed_slice();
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

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, body in cases.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(body.lstrip("\n"))
    print(f"{len(cases)} crates")
