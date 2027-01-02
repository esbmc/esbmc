use std::mem;

struct S {
    a: u8,
    b: u16,
}

fn main() {
    let mut s = S { a: esbmc::any_u8(), b: 7 };
    s = unsafe { mem::zeroed() };
    assert!(s.a == 0);
    assert!(s.b == 7);
}
