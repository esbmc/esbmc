use std::mem::MaybeUninit;

fn main() {
    let slot = MaybeUninit::<fn(u8) -> u8>::uninit();
    let raw: *const dyn Fn(u8) -> u8 = slot.as_ptr();
    unsafe { (*raw)(1) };
}
