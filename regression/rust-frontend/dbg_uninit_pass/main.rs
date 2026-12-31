use std::mem::MaybeUninit;

fn main() {
    let n = esbmc::any_u8();
    let mut byte = MaybeUninit::<u8>::uninit();
    let ptr = byte.as_mut_ptr();
    // SAFETY: `ptr` points to `byte`.
    unsafe { ptr.write(n) };
    // SAFETY: the byte is written.
    let value: &u8 = unsafe { &*ptr };
    dbg!(value);
}
