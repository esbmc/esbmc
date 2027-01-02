// `NonNull::read` needs an aligned pointer for a zero-sized type too.
use std::ptr::NonNull;

fn main() {
    let mut a = [0u32; 2];
    let p = unsafe { NonNull::from(&mut a).byte_add(2) }.cast::<[u32; 0]>();
    unsafe { let _ = p.read(); }
}
