use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::new(7u32);
    assert!(unsafe { u.as_ptr().read() } == 7);
    u = MaybeUninit::uninit();
    let x = unsafe { u.as_ptr().read() };
    assert!(x == x);
}
