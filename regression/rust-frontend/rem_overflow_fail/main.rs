fn main() {
    let a = esbmc::any_i64();
    let b = esbmc::any_i64();
    esbmc::assume(b < 0 && b > -2);
    let _ = a % b;
}
