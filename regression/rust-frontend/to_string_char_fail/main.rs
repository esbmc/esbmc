fn main() {
    let c = esbmc::any_char();
    assert!(c.to_string().len() < 4);
}
