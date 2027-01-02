// The layout is right, but the second element was never written.
use std::alloc::{alloc, Layout};

fn main() {
    let b = unsafe {
        let p = alloc(Layout::array::<u8>(2).unwrap());
        p.write(1);
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, 2))
    };
    assert!(b[1] <= 255);
}
