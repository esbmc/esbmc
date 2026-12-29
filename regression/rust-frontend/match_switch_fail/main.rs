fn main() {
    let x = esbmc::any_u8();
    let y: u8 = match x {
        0 => 10,
        1 => 20,
        _ => 30,
    };
    assert!(y != 20);
}
