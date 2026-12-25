use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    let mut m = MaybeUninit::<char>::uninit();
    unsafe { m.as_mut_ptr().cast::<u32>().write(x) };
    let c = unsafe { m.assume_init() };
    assert!(c as u32 == x);
}
