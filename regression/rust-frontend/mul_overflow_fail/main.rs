fn main() {
    let a = esbmc::any_i16();
    esbmc::assume(a > 181 || a < -181);
    let _ = a * a;
}
