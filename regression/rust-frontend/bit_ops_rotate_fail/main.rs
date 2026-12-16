fn main() {
    let x = esbmc::any_u8();
    let n = esbmc::any_u32();
    assert!(x.rotate_left(n) == x << (n % 8));
}
