use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    let mut slot = MaybeUninit::<u32>::uninit();
    slot.write(x);
    let v = unsafe { slot.assume_init() };
    assert!(v != 9);
}
