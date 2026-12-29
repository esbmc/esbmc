use std::ffi::CStr;
fn main() {
    let b = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 4);
    let s = &b[..n];
    match CStr::from_bytes_until_nul(s) {
        Ok(c) => {
            let w = c.to_bytes_with_nul();
            assert!(w.len() >= 1 && w.len() <= n);
            assert!(w[w.len() - 1] == 0);
            assert!(c.count_bytes() + 1 == w.len());
            assert!(c.is_empty() == (c.count_bytes() == 0));
            let mut i = 0;
            while i + 1 < w.len() {
                assert!(w[i] != 0 && w[i] == s[i]);
                i += 1;
            }
        }
        Err(_) => {
            let mut i = 0;
            while i < n {
                assert!(s[i] != 0);
                i += 1;
            }
        }
    }
}
