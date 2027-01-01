// A `Weak` keeps the allocation, but no `Arc` is left.
use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u32());
    let w = Arc::downgrade(&a);
    let p = Arc::as_ptr(&a);
    drop(a);
    unsafe { Arc::increment_strong_count(p) };
    assert!(w.weak_count() == 0);
}
