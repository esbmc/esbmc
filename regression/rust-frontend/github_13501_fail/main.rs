use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u32>::uninit();
    let x = unsafe { u.as_ptr().read() };
    assert!(x == x);
}
