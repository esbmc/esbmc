// Rust leaves open whether two functions have different addresses.
fn a() {}

fn b() {}

fn main() {
    let (p, q) = (a as *const (), b as *const ());
    let first = unsafe { *(&p as *const *const () as *const usize) };
    let second = unsafe { *(&q as *const *const () as *const usize) };
    assert!(first != second);
}
