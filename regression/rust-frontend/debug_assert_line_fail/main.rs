fn main() {
    let x = esbmc::any_u8();
    debug_assert!(x != 5);
}
