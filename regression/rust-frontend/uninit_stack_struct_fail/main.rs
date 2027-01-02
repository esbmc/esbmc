use std::mem::MaybeUninit;

struct S {
    n: u8,
    m: MaybeUninit<u32>,
}
fn main() {
    let s = S {
        n: 1,
        m: MaybeUninit::uninit(),
    };
    let t = s;
    let x = unsafe { *t.m.as_ptr() };
    assert!(x == x && t.n == 1);
}
