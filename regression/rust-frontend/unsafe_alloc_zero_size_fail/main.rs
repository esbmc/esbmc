use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 2);
    let layout = Layout::from_size_align(n as usize, 1).unwrap();
    unsafe {
        let p = alloc(layout);
        dealloc(p, layout);
    }
}
