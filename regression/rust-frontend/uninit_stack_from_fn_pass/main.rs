use std::mem::MaybeUninit;

fn main() {
    let a: [MaybeUninit<u8>; 2] = std::array::from_fn(|i| MaybeUninit::new(i as u8));
    assert!(unsafe { *a[1].as_ptr() } == 1);
}
