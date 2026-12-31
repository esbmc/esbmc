fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 100);
    let a = [1, 2, x].map(|v| v + 100);
    assert!(a[0] == 101);
}
