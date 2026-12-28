use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut slot = MaybeUninit::new((x, 1u32));
    let r = unsafe { slot.assume_init_mut() };
    r.1 += 1;
    assert!(unsafe { slot.assume_init() } == (x, 2));
}
