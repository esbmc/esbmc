use std::mem::MaybeUninit;

// `assume_init_mut` must not be used to initialise the slice.
fn main() {
    let mut buf = [MaybeUninit::<u16>::uninit(); 2];
    let s = unsafe { buf.assume_init_mut() };
    s[0] = 1;
    s[1] = 2;
    assert!(s[0] == 1);
}
