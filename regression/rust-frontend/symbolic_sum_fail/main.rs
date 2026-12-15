fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    assert!(x as u16 + y as u16 != 42);
}
