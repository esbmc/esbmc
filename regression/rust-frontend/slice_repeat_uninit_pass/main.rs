use std::mem::MaybeUninit;

fn main() {
    let v = [MaybeUninit::<u8>::uninit(), MaybeUninit::new(1)].repeat(3);
    assert!(unsafe { v[5].assume_init() } == 1);
}
