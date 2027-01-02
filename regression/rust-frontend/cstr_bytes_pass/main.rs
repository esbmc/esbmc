#![feature(cstr_bytes)]
use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    if let Ok(c) = CStr::from_bytes_with_nul(&b) {
        let mut it = c.bytes();
        let mut k = 0;
        while let Some(x) = it.next() {
            assert!(x == b[k]);
            k += 1;
        }
        assert!(k == c.count_bytes() && k == 2);
    }
}
