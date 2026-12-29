use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let layout = Layout::new::<u32>();
    unsafe {
        let p = alloc(layout) as *mut u32;
        *p = 5;
        dealloc(p as *mut u8, layout);
        assert!(*p == 5);
    }
}
