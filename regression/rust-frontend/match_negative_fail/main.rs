fn main() {
    let x = esbmc::any_i8();
    let y: i64 = match x {
        -128 => -1,
        -1 => i64::MIN,
        _ => 1,
    };
    assert!(y != i64::MIN);
}
