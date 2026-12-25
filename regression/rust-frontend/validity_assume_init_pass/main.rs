use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let mut m = MaybeUninit::<char>::uninit();
    unsafe { m.as_mut_ptr().cast::<u32>().write(x) };
    let c = unsafe { m.assume_init() };
    assert!(c as u32 == x);
}
