use std::ptr;

fn main() {
    let a = 1.5f64;
    let mut b = 2.0f64;
    unsafe {
        let from = (&raw const a as *const f32).add(1);
        ptr::copy_nonoverlapping(from, (&raw mut b as *mut f32).add(1), 1);
    }
    assert!(b == 1.5);
}
