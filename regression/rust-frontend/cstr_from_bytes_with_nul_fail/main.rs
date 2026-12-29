use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), 0];
    assert!(CStr::from_bytes_with_nul(&b).is_ok());
}
