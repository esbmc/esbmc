use std::ptr::NonNull;

struct S {
    a: u16,
    b: u16,
}

fn main() {
    let s = S { a: 1, b: 2 };
    let p = NonNull::from(&s);
    let q = unsafe { p.byte_add(2) };
    let d = unsafe { q.offset_from(p) };
    assert!(d == 0 && s.a < s.b);
}
