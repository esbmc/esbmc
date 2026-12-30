use std::mem::MaybeUninit;

fn main() {
    let mut a = [MaybeUninit::new(1u32), MaybeUninit::new(2), MaybeUninit::new(3)];
    a.rotate_left(1);
    assert!(unsafe { a[0].assume_init() } == 2);
}
