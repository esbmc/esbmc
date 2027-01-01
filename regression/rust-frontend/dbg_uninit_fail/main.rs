use std::mem::MaybeUninit;

fn main() {
    let n = esbmc::any_u8();
    let mut byte = MaybeUninit::<u8>::uninit();
    let ptr = byte.as_mut_ptr();
    let _ = n;
    // The byte is not written: this read is undefined behaviour.
    let value: &u8 = unsafe { &*ptr };
    dbg!(value);
}
