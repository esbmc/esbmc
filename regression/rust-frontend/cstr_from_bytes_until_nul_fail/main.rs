use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let c = CStr::from_bytes_until_nul(&b).unwrap();
    assert!(c.count_bytes() < 3);
}
