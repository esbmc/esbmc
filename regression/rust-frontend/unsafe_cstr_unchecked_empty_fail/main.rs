use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8()];
    let n = esbmc::any_usize();
    esbmc::assume(n == 0);
    let s: &[u8] = &b[..n];
    let c = unsafe { CStr::from_bytes_with_nul_unchecked(s) };
    assert!(c.is_empty());
}
