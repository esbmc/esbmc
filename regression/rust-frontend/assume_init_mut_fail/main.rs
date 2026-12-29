use std::mem::MaybeUninit;

fn main() {
    let mut slot = MaybeUninit::new(1u32);
    *unsafe { slot.assume_init_mut() } += 1;
    assert!(unsafe { slot.assume_init() } == 1);
}
