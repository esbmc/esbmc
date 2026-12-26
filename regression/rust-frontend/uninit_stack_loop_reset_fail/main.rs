use std::mem::MaybeUninit;

fn main() {
    let mut i = 0;
    while i < 2 {
        let mut u = MaybeUninit::<u8>::uninit();
        if i == 0 {
            u.write(1);
        }
        let x = unsafe { *u.as_ptr() };
        assert!(x == x);
        i += 1;
    }
}
