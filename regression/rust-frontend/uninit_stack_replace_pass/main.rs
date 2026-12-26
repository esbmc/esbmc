use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::<u32>::new(1);
    let old = std::mem::replace(&mut a, MaybeUninit::uninit());
    assert!(unsafe { *old.as_ptr() } == 1);
}
