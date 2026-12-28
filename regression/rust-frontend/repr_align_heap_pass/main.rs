// The allocator honours the layout's alignment: a box, a vector before and
// after it grows, and `alloc`, `alloc_zeroed` and `realloc` themselves.
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};
#[repr(align(64))]
struct A(u8);
fn main() {
    let x: u8 = esbmc::any_u8();
    let b = Box::new(A(x));
    assert!((&raw const *b) as usize % 64 == 0 && b.0 == x);
    let mut v = Vec::with_capacity(1);
    v.push(A(1));
    assert!(v.as_ptr() as usize % 64 == 0);
    v.push(A(x));
    assert!(v.as_ptr() as usize % 64 == 0);
    assert!(v[0].0 == 1 && v[1].0 == x);
    let layout = Layout::from_size_align(4, 32).unwrap();
    unsafe {
        let p = alloc(layout);
        assert!(p as usize % 32 == 0);
        let p = realloc(p, layout, 8);
        assert!(p as usize % 32 == 0);
        dealloc(p, Layout::from_size_align(8, 32).unwrap());
        let q = alloc_zeroed(layout);
        assert!(q as usize % 32 == 0 && *q == 0);
        dealloc(q, layout);
    }
}
