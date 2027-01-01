use std::ffi::CStr;
use std::sync::Arc;

fn main() {
    let a: Arc<CStr> = Arc::default();
    assert!(a.to_bytes_with_nul() == [0]);
    let b: Arc<CStr> = Arc::default();
    assert!(Arc::ptr_eq(&a, &b) && Arc::strong_count(&b) == 3);
}
