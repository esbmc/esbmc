// The alignments agree for every input but one.
use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 6);
    let freed = if k == 5 { 4 } else { k };
    unsafe {
        let p = alloc(Layout::from_size_align(8, 1 << k).unwrap());
        dealloc(p, Layout::from_size_align(8, 1 << freed).unwrap());
    }
}
