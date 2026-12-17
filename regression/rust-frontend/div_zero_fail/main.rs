fn main() {
    let a = esbmc::any_i8();
    let b = esbmc::any_i8();
    esbmc::assume(b == 0);
    let _ = a / b;
}
