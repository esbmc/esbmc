fn main() {
    let a: i8 = i8::MIN;
    let b = esbmc::any_i8();
    esbmc::assume(b == -1);
    let _ = a / b;
}
