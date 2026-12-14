fn main() {
    let a = esbmc::any_u16();
    let b = esbmc::any_u16();
    esbmc::assume(b == 0);
    let _ = a % b;
}
