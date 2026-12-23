// A dangling pointer is aligned for its own layout, not for another one that
// the same call site asks for later.
use std::alloc::Layout;
fn main() {
    let mut p = [0usize; 2];
    let mut i = 0;
    while i < 2 {
        let layout = Layout::from_size_align(0, if i == 0 { 1 } else { 64 }).unwrap();
        p[i] = layout.dangling_ptr().as_ptr() as usize;
        i += 1;
    }
    assert!(p[1] % 64 == 0);
    assert!(p[0] % 64 == 0);
}
