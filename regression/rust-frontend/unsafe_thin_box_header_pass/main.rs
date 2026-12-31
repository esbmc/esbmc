#![feature(thin_box)]
use std::boxed::ThinBox;

// A `ThinBox` is a pointer to its elements, right before which is their number.
fn main() {
    let n = esbmc::any_usize();
    let mut b = ThinBox::<[u32]>::new_unsize([1, 2, 3]);
    let b_pointer = &raw mut b as *mut *mut usize;
    let header = unsafe { (*b_pointer).sub(1) };
    assert!(unsafe { *header } == 3);
    esbmc::assume(n <= 3);
    unsafe { *header = n };
    assert!(b.len() == n);
    unsafe { *header = 3 };
}
