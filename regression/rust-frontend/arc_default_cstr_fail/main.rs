use std::ffi::CStr;
use std::sync::Arc;

fn main() {
    let a: Arc<CStr> = Arc::default();
    assert!(a.to_bytes_with_nul().is_empty());
}
