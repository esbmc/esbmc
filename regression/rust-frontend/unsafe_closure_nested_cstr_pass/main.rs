use std::ffi::CStr;

fn main() {
    let b = [b'a', 0];
    let c: &CStr = unsafe { (|| (|| CStr::from_bytes_with_nul_unchecked(&b))())() };
    assert!(c.to_bytes_with_nul().len() == 2);
}
