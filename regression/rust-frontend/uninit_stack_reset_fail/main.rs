use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::new(7u32);
    let p = u.as_ptr();
    u = MaybeUninit::uninit();
    let x = unsafe { *p };
    assert!(x == x);
    let _ = u;
}
