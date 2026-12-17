fn main() {
    let c = esbmc::any_char();
    if let Some(d) = c.to_digit(16) {
        assert!(d < 15);
    }
}
