fn main() {
    let a = esbmc::any_i32();
    esbmc::assume(a < -2147483000);
    let n = -a;
    assert!(n > 0);
}
