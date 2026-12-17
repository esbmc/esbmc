use std::slice;

fn main() {
    let mut a = [1u8, 2, 3, 4];
    let s = unsafe { slice::from_raw_parts_mut(a.as_mut_ptr().add(1), 2) };
    s[1] = 7;
    assert!(a[2] == 3);
}
