fn main() {
    let first = esbmc::any_bool();
    let f: fn(u8) -> u8 = if first { |v| v ^ 1 } else { |v| v ^ 2 };
    let x = esbmc::any_u8();
    assert!(f(x) == x ^ 1);
}
