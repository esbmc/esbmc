use std::mem::MaybeUninit;

#[repr(C)]
#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
}
fn main() {
    let mut u = MaybeUninit::<P>::uninit();
    u.write(P { a: 1, b: 2 });
    let p = unsafe { *u.as_ptr() };
    let q = &p;
    assert!(q.a == 1 && q.b == 2);
}
