use std::mem::{transmute, MaybeUninit};

#[repr(C)]
struct Padded(u8, u32);

const FIVES: &MaybeUninit<Padded> = &unsafe { transmute([5u8; 8]) };

fn main() {
    // The byte lies in the padding, which a Padded does not keep.
    assert!(unsafe { *(FIVES.as_ptr() as *const u8).add(1) } == 0);
}
