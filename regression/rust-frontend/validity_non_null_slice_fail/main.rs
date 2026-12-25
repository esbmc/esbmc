use std::ptr::NonNull;

fn main() {
    let mut values = [1u8, 2];
    let mut s = NonNull::from(&mut values[..]);
    unsafe { *(&raw mut s as *mut usize) = 0 };
    let t = s;
    assert!(t.len() == 2);
}
