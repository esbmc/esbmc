use std::mem::MaybeUninit;

fn main() {
    let v = [MaybeUninit::<u8>::uninit(), MaybeUninit::new(1)].repeat(3);
    let _x = unsafe { v[4].assume_init() };
}
