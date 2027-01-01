// The `Arc` that the pointer stood for is gone; a `Weak` keeps the allocation.
use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u32());
    let _w = Arc::downgrade(&a);
    let p = Arc::into_raw(a);
    drop(unsafe { Arc::from_raw(p) });
    let a = unsafe { Arc::from_raw(p) };
    drop(a);
}
