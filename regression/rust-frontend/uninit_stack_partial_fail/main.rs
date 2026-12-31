use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<[u8; 2]>::uninit();
    unsafe {
        u.as_mut_ptr().cast::<u8>().write(1);
        let a = *u.as_ptr();
        assert!(a[0] == 1);
    }
}
