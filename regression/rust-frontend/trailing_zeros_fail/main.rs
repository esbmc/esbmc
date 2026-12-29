fn main() {
    let x = esbmc::any_u32();
    assert!(x.trailing_zeros() < 32);
}
