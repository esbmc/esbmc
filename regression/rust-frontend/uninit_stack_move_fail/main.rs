use std::mem::MaybeUninit;

fn main() {
    let u = MaybeUninit::<u32>::uninit();
    let v = u;
    let x = unsafe { v.as_ptr().read() };
    assert!(x == x);
}
