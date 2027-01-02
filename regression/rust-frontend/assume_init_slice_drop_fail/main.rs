use std::mem::MaybeUninit;

// No drop glue runs for a `u8`, but the elements must still be initialised.
fn main() {
    let mut buf = [MaybeUninit::<u8>::uninit(); 2];
    buf[0].write(1);
    unsafe { buf.assume_init_drop() };
}
