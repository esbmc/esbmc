fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0);
    assert!(x.ilog2() < 31);
}
