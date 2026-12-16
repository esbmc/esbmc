use std::alloc::{alloc, dealloc, realloc, Layout};

fn main() {
    unsafe {
        let layout = Layout::new::<u32>();
        let p = alloc(layout);
        let q = realloc(p, layout, 8);
        *q.add(7) = 1;
        *q.add(8) = 1;
        dealloc(q, Layout::from_size_align(8, 4).unwrap());
    }
}
