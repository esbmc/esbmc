fn main() {
    let s = esbmc::any_i16();
    esbmc::assume(s > 0);
    let _ = s * s;
}
