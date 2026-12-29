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
    let mut t = s;
    t.m = MaybeUninit::new(4);
    let r = &t;
    assert!(unsafe { *r.m.as_ptr() } == 4 && r.n == 1);
}
