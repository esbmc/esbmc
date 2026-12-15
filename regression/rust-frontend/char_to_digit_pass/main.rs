fn main() {
    let c = esbmc::any_char();
    if let Some(d) = c.to_digit(10) {
        assert!(d < 10);
    }
    let n = esbmc::any_u32();
    if let Some(digit) = char::from_digit(n, 16) {
        assert!(n < 16 && digit.to_digit(16) == Some(n));
    }
}
