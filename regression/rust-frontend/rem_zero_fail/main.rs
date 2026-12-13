fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    esbmc::assume(a > 0);
    let _ = a % b;
}
