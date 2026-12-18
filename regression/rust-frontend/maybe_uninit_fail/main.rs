use std::mem::MaybeUninit;

fn main() {
    let x = esbmc::any_u8();
    let mut u = MaybeUninit::<u8>::uninit();
    u.write(x);
    unsafe {
        assert!(*u.as_ptr() != x);
    }
}
