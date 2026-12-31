fn main() {
    let x = esbmc::any_u8();
    assert!(x.count_ones() < 8);
}
