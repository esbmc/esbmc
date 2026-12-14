fn main() {
    let c = esbmc::any_char();
    if let Some(d) = c.to_digit(10) {
        assert!(d < 10);
    }
}
