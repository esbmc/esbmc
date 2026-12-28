use std::mem::MaybeUninit;

fn main() {
    let mut x = 5u32;
    let u = MaybeUninit::<u32>::uninit();
    unsafe {
        std::ptr::copy_nonoverlapping(u.as_ptr(), &mut x, 1);
    }
    x = 6;
    let y = x;
    assert!(y == 6);
}
