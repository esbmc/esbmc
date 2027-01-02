// The static behind `Arc::<[u8]>::default()` holds an `Arc` of an empty slice only.
use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let p = std::ptr::slice_from_raw_parts(Arc::into_raw(a) as *const u8, 1);
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.len() == 1);
}
