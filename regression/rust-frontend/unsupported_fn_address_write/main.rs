// Rust leaves open whether two functions have different addresses.
fn a() {}

fn b() {}

fn main() {
    let (mut first, mut second) = (0usize, 0usize);
    unsafe {
        *(&raw mut first as *mut *const ()) = a as *const ();
        *(&raw mut second as *mut *const ()) = b as *const ();
    }
    assert!(first != second);
}
