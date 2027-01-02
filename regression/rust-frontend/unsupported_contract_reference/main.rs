fn bump(x: &mut u32) {
    esbmc::requires(|| *x < 10);
    *x += 1;
}
fn main() {
    let mut x = 3;
    bump(&mut x);
    assert!(x == 4);
}
