fn main() {
    let x = esbmc::any_i64();
    let y: u8 = match x {
        i64::MIN => 1,
        -1 => 2,
        i64::MAX => 3,
        _ => 4,
    };
    assert!(x != i64::MIN || y == 1);
    assert!(x != -1 || y == 2);
    assert!(y != 2 && y != 1 || x < 0);
    assert!(y != 3);
}
