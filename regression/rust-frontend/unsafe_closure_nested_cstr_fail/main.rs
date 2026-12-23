use std::ffi::CStr;

fn main() {
    let b = [b'a', esbmc::any_u8()];
    let c: &CStr = unsafe { (|| (|| CStr::from_bytes_with_nul_unchecked(&b))())() };
    assert!(c.to_bytes_with_nul().len() == 2);
}
