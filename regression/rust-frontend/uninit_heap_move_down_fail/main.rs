use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let layout = Layout::array::<u32>(3).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u32;
        p.write(1);
        p.add(2).write(3);
        // Element 0 receives element 1, which was never written.
        std::ptr::copy(p.add(1), p, 2);
        let x = p.read();
        assert!(x == x);
        dealloc(p as *mut u8, layout);
    }
}
