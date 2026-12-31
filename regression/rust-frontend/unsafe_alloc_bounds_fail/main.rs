use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let layout = Layout::new::<u32>();
    unsafe {
        let p = alloc(layout);
        *p.add(3) = 1;
        *p.add(4) = 1;
        dealloc(p, layout);
    }
}
