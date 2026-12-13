fn main() {
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    assert!(a & b == a | b);
}
