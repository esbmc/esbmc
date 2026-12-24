// Each live allocation keeps the alignment of its own layout, whichever of
// `alloc`, `alloc_zeroed`, `realloc` and `Box::new` made it.
use std::alloc::{alloc, alloc_zeroed, dealloc, realloc, Layout};

fn main() {
    let k = esbmc::any_u8();
    esbmc::assume(k < 6);
    let layout = Layout::from_size_align(4, 1 << k).unwrap();
    unsafe {
        let p = alloc(layout);
        let q = alloc_zeroed(Layout::from_size_align(4, 64).unwrap());
        let p = realloc(p, layout, 8);
        dealloc(q, Layout::from_size_align(4, 64).unwrap());
        dealloc(p, Layout::from_size_align(8, 1 << k).unwrap());

        let b = Box::into_raw(Box::new(7u32));
        dealloc(b as *mut u8, Layout::new::<u32>());

        let r = alloc(Layout::new::<u64>()) as *mut u64;
        r.write(9);
        let b = Box::from_raw(r);
        assert!(*b == 9);
    }
}
