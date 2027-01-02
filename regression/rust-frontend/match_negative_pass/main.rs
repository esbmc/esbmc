fn main() {
    let x = esbmc::any_i8();
    let y: i64 = match x {
        -128 => -1,
        -1 => i64::MIN,
        0 => 0,
        _ => 1,
    };
    assert!(x != -128 || y == -1);
    assert!(x != -1 || y == i64::MIN);
    assert!(x >= 0 || x == -128 || x == -1 || y == 1);
}
