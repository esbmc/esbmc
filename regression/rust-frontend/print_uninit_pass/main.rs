use std::mem::MaybeUninit;

fn main() {
    let n = esbmc::any_u8();
    let mut byte = MaybeUninit::<u8>::uninit();
    let ptr = byte.as_mut_ptr();
    let byte = ptr as *mut u8;
    // SAFETY: `byte` points to a `u8`.
    unsafe { byte.write(n) };
    // SAFETY: the byte is written.
    let value: &&u8 = &unsafe { &*ptr };
    println!("{}", value);
}
