fn main() {
    let x = esbmc::any_u32();
    assert!(x.leading_zeros() < 32);
}
