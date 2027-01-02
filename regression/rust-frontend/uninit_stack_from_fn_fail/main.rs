use std::mem::MaybeUninit;

fn main() {
    let a: [MaybeUninit<u8>; 2] = std::array::from_fn(|_| MaybeUninit::uninit());
    let x = unsafe { *a[1].as_ptr() };
    assert!(x == x);
}
