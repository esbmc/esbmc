fn main() {
    let x = esbmc::any_u8();
    let inc: fn(u8) -> u8 = |v| v + 1;
    assert!(inc(x) != 0 || x == 255);
}
