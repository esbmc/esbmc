use std::alloc::{alloc_zeroed, dealloc, Layout};

fn main() {
    let layout = Layout::new::<u64>();
    unsafe {
        let p = alloc_zeroed(layout);
        assert!(*p.add(7) == 0);
        *p.add(3) = 9;
        assert!(*p.add(3) == 0);
        dealloc(p, layout);
    }
}
