// Rust leaves open whether two functions have different addresses.
fn a() {}

fn b() {}

fn main() {
    let (f, g): (fn(), fn()) = (a, b);
    let p = unsafe { *(&raw const f).cast::<*const ()>() };
    let q = unsafe { *(&raw const g).cast::<*const ()>() };
    assert!(p as usize != q as usize);
}
