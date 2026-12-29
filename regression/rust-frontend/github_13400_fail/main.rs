use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u8>::uninit();
    let v = unsafe { u.assume_init() };
    assert!(v == v);
}
