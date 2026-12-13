fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_i8();
    esbmc::assume(b != 0);
    esbmc::assume(a != i8::MIN || b != -1);
    let r = a % b;
    assert!(a >= 0 || r >= 0);
}
