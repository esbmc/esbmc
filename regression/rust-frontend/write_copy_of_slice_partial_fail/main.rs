use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut buf = [const { MaybeUninit::<u8>::uninit() }; 3];
    buf[..2].write_copy_of_slice(&[x, 2]);
    let s = unsafe { buf.assume_init_ref() };
    assert!(s[0] == x);
}
