fn main() {
    let (mut x, mut y) = (esbmc::any_u32(), esbmc::any_u32());
    let x0 = x;
    core::mem::swap(&mut x, &mut y);
    // After the swap x holds y's value, not its own.
    assert!(x == x0);
}
