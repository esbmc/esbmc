use std::mem::MaybeUninit;

fn main() {
    let mut slot = MaybeUninit::<u32>::uninit();
    slot.write(7);
    assert!(unsafe { slot.assume_init_read() } == 7);
    assert!(*unsafe { slot.assume_init_ref() } == 7);
    let v = unsafe { slot.assume_init() };
    assert!(v == 7);
}
