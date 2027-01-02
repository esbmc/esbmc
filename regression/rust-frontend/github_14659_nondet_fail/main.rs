// One of the alignments is too low for a u32.
use std::alloc::{alloc, Layout};
fn main() {
    let align = esbmc::any_usize();
    esbmc::assume(align == 2 || align == 4);
    unsafe {
        let p = alloc(Layout::from_size_align(4, align).unwrap()) as *mut u32;
        p.write(5);
    }
}
