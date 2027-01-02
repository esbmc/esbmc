// A heap object is aligned as its layout asks, whichever function allocates it.
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
fn main() {
    let x = esbmc::any_u32();
    let b = Box::new(x);
    assert!((&raw const *b) as usize % 4 == 0 && *b == x);
    let mut v = Vec::with_capacity(1);
    v.push(x);
    v.push(1);
    assert!(v.as_ptr() as usize % 4 == 0 && v[0] == x);
    unsafe {
        let layout = Layout::from_size_align(4, 4).unwrap();
        let p = alloc(layout) as *mut u32;
        p.write(x);
        let p = realloc(p as *mut u8, layout, 8) as *mut u32;
        p.add(1).write(x);
        assert!(*p == x && *p.add(1) == x);
        dealloc(p as *mut u8, Layout::from_size_align(8, 4).unwrap());
        // An access that needs no alignment.
        let byte = Layout::from_size_align(4, 1).unwrap();
        let q = alloc_zeroed(byte);
        assert!((q as *const u32).read_unaligned() == 0);
        *q.add(3) = 1;
        assert!((q as *const u32).read_unaligned() == 1 << 24);
        dealloc(q, byte);
    }
}
