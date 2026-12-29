use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    match CStr::from_bytes_with_nul(&b) {
        Ok(c) => {
            assert!(b[3] == 0 && b[0] != 0 && b[1] != 0 && b[2] != 0);
            assert!(c.count_bytes() == 3);
            assert!(!c.is_empty());
            assert!(c.to_bytes() == &b[..3]);
            assert!(c.to_bytes_with_nul() == &b[..]);
        }
        Err(_) => assert!(b[3] != 0 || b[0] == 0 || b[1] == 0 || b[2] == 0),
    }
}
