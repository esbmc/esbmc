fn main() {
    let x = esbmc::any_u16();
    assert!(x.swap_bytes() != x);
}
