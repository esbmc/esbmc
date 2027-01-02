use std::alloc::{alloc, dealloc, Layout};

fn main() {
    let layout = Layout::array::<u32>(3).unwrap();
    unsafe {
        let p = alloc(layout) as *mut u32;
        p.add(1).write(1);
        p.add(2).write(3);
        std::ptr::copy(p.add(1), p, 2);
        assert!(p.read() == 1 && p.add(1).read() == 3 && p.add(2).read() == 3);
        dealloc(p as *mut u8, layout);
    }
}
