use std::mem::MaybeUninit;

fn main() {
    let mut u = MaybeUninit::<u32>::uninit();
    let p = u.as_ptr();
    u = MaybeUninit::new(7);
    assert!(unsafe { *p } == 7);
    let _ = u;
}
