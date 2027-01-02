// `realloc` keeps the alignment of the layout, here one too low for a u32.
use std::alloc::{alloc, realloc, Layout};
fn main() {
    unsafe {
        let layout = Layout::from_size_align(2, 2).unwrap();
        let p = alloc(layout) as *mut u16;
        p.write(7);
        let p = realloc(p as *mut u8, layout, 4) as *mut u32;
        p.write(1);
    }
}
