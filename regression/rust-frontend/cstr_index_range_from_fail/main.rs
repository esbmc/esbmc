use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), 0];
    esbmc::assume(b[0] != 0);
    let c = CStr::from_bytes_with_nul(&b).unwrap();
    let i = esbmc::any_usize();
    let _ = &c[i..];
}
