use std::mem::MaybeUninit;

fn main() {
    let from = [MaybeUninit::new(7u32), MaybeUninit::uninit()];
    let mut to = [MaybeUninit::new(1u32); 2];
    to.copy_from_slice(&from);
    unsafe { to[1].assume_init() };
}
