use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(b[0] != 0 && b[1] != 0);
    let c = unsafe { CStr::from_bytes_with_nul_unchecked(&b) };
    assert!(c.count_bytes() <= 3);
}
