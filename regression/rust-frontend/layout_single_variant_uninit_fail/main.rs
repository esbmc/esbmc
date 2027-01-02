use std::mem::MaybeUninit;
enum E {
    A(u8),
}
fn main() {
    let e = MaybeUninit::<E>::uninit();
    let E::A(x) = unsafe { e.assume_init_read() };
    assert!(x == x);
}
