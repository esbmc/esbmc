fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x > 0);
    let _ = x + x;
}
