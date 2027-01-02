// The allocation has room for two elements, not for the four of the pointer.
use std::sync::Arc;

fn main() {
    let a: Arc<[u32]> = Arc::from([1, 2].as_slice());
    let p = std::ptr::slice_from_raw_parts(Arc::into_raw(a) as *const u32, 4);
    let a = unsafe { Arc::from_raw(p) };
    assert!(a[0] == 1);
}
