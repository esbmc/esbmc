// A `Arc<u64>` has the same layout as a `Arc<u32>`, whose allocation ends in padding.
use std::sync::Arc;

fn main() {
    let p = Arc::into_raw(Arc::new(1u32)) as *const u64;
    let a = unsafe { Arc::from_raw(p) };
    let x = *a;
    assert!(x == x);
}
