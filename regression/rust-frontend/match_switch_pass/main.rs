fn main() {
    let x = esbmc::any_u8();
    let y: u8 = match x {
        0 => 10,
        1 => 20,
        _ => 30,
    };
    assert!(x != 0 || y == 10);
    assert!(x != 1 || y == 20);
    assert!(x < 2 || y == 30);
}
