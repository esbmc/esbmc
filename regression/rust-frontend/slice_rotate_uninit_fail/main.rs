use std::mem::MaybeUninit;

fn main() {
    let mut a = [MaybeUninit::new(1u32), MaybeUninit::uninit(), MaybeUninit::new(3)];
    a.rotate_left(1);
    assert!(unsafe { a[1].assume_init() } == 3);
    let _x = unsafe { a[0].assume_init() };
}
