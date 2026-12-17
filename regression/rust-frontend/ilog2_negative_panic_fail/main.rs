fn main() {
    let x = esbmc::any_i64();
    esbmc::assume(x < 0);
    let _ = x.ilog2();
}
