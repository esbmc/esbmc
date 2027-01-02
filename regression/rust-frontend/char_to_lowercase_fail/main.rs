fn main() {
    let c = esbmc::any_char();
    esbmc::assume(c.is_uppercase());
    let lower = c.to_lowercase().next().unwrap();
    assert!(lower.to_uppercase().next() == Some(c));
}
