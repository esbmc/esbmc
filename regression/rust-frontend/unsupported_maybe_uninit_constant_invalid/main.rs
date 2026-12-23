use std::mem::{transmute, MaybeUninit};

const TWO: MaybeUninit<bool> = unsafe { transmute(2u8) };

fn main() {
    let two = TWO;
    assert!(unsafe { *(two.as_ptr() as *const u8) } == 2);
}
