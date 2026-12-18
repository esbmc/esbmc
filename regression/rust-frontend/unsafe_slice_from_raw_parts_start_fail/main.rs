use std::slice;

fn main() {
    let a = [1u8, 2, 3, 4];
    let s = unsafe { slice::from_raw_parts(a.as_ptr().add(2), 3) };
    assert!(s.len() == 3);
}
