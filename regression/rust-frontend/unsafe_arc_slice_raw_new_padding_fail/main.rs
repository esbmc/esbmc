// `Arc::new` moves the array in; the allocation ends in four bytes of padding.
use std::sync::Arc;

fn main() {
    let a: Arc<[u32]> = Arc::new([1]);
    let p = std::ptr::slice_from_raw_parts(Arc::into_raw(a) as *const u32, 2);
    let a = unsafe { Arc::from_raw(p) };
    let x = a[1];
    assert!(x == x);
}
