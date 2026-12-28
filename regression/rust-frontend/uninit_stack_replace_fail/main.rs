use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::<u32>::uninit();
    let old = std::mem::replace(&mut a, MaybeUninit::new(2));
    assert!(unsafe { *a.as_ptr() } == 2);
    let x = unsafe { *old.as_ptr() };
    assert!(x == x);
}
