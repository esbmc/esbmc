use std::alloc::{alloc, realloc, Layout};

fn main() {
    unsafe {
        let layout = Layout::new::<u32>();
        let p = alloc(layout);
        let _q = realloc(p, layout, 0);
    }
}
