use std::alloc::{alloc, dealloc, realloc, Layout};

fn main() {
    let v = esbmc::any_u32();
    unsafe {
        let p = alloc(Layout::new::<u32>()) as *mut u32;
        *p = v;
        let q = realloc(p as *mut u8, Layout::new::<u32>(), 8) as *mut u32;
        assert!(*q == v.wrapping_add(1));
        dealloc(q as *mut u8, Layout::from_size_align(8, 4).unwrap());
    }
}
