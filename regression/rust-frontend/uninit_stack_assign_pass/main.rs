use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<u32>::uninit();
    assert!(!u.as_ptr().is_null());
    u = MaybeUninit::new(7);
    assert!(unsafe { u.as_ptr().read() } == 7);
}
