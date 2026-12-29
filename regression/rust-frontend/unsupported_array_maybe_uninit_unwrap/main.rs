use std::mem::{transmute, MaybeUninit};

fn main() {
    let x = esbmc::any_u8();
    let wrapped: [MaybeUninit<u8>; 2] = [MaybeUninit::new(x), MaybeUninit::new(1)];
    let plain: [u8; 2] = unsafe { transmute(wrapped) };
    assert!(plain[0] == x);
}
