fn main() {
    let x = esbmc::any_u16();
    assert!(x.rotate_right(4) == x >> 4);
}
