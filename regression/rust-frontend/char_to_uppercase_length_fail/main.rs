fn main() {
    let c = esbmc::any_char();
    assert!(c.to_uppercase().len() < 3);
}
