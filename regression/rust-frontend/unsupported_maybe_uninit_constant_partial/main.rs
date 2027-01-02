use std::mem::{transmute, MaybeUninit};

const HALF: MaybeUninit<[u8; 2]> =
    unsafe { transmute([MaybeUninit::new(1u8), MaybeUninit::uninit()]) };

fn main() {
    let half = HALF;
    assert!(unsafe { *(half.as_ptr() as *const u8) } == 1);
}
