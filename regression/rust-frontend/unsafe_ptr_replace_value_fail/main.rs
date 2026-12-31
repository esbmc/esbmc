use std::ptr;

fn main() {
    let mut x = 5u32;
    let r = unsafe { ptr::replace(&mut x, 7) };
    assert!(r == 7);
}
