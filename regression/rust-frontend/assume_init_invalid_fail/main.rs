use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<bool>::uninit();
    unsafe { u.as_mut_ptr().cast::<u8>().write(2) };
    let b = unsafe { u.assume_init() };
    let _b = b;
}
