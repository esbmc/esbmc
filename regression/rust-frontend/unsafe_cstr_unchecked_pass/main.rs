use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(b[3] == 0 && b[0] != 0 && b[1] != 0 && b[2] != 0);
    let s: &[u8] = &b;
    let c = unsafe { CStr::from_bytes_with_nul_unchecked(s) };
    assert!(c.count_bytes() == 3);
    assert!(c.to_bytes() == &b[..3]);
    assert!(c.to_bytes_with_nul() == s);
    let t: &[u8] = &b[1..];
    let d = unsafe { CStr::from_bytes_with_nul_unchecked(t) };
    assert!(d.to_bytes_with_nul() == t);
    let lone = unsafe { CStr::from_bytes_with_nul_unchecked(&[0u8]) };
    assert!(lone.is_empty());
}
