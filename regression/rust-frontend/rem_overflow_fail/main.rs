fn main() {
    let a: i64 = i64::MIN;
    let b = esbmc::any_i64();
    esbmc::assume(b == -1);
    let _ = a % b;
}
