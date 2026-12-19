use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), 0];
    esbmc::assume(b[0] != 0 && b[1] != 0 && b[2] != 0);
    let c = CStr::from_bytes_with_nul(&b).unwrap();
    let i = esbmc::any_usize();
    esbmc::assume(i <= 3);
    let d = &c[i..];
    assert!(d.count_bytes() == 3 - i);
    assert!(d.to_bytes_with_nul().len() == 4 - i);
}
