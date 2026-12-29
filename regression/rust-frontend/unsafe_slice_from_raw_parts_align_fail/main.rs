use std::slice;

fn main() {
    let a = [0u8; 16];
    let p = unsafe { a.as_ptr().add(1) } as *const u32;
    let s = unsafe { slice::from_raw_parts(p, 1) };
    assert!(s.len() == 1);
}
