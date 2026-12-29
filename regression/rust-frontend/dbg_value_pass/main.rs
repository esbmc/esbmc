fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 100);
    let twice = dbg!(n * 2) + 1;
    assert!(twice % 2 == 1);
}
