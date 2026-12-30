use std::mem::MaybeUninit;

fn main() {
    let mut buf = [MaybeUninit::new([1u8, 2]), MaybeUninit::uninit()];
    unsafe {
        buf[1].as_mut_ptr().cast::<u8>().write(3);
        let s = buf.assume_init_ref();
        assert!(s[1][0] == 3);
    }
}
