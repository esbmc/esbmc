fn main() {
    let x = esbmc::any_i8();
    let y: u8 = match x {
        -128 => 1,
        -1 => 2,
        _ => 3,
    };
    assert!(x != -128 || y == 1);
    assert!(y != 2);
}
