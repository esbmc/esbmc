fn main() {
    let c = esbmc::any_char();
    if 'Ā' <= c && c <= 'ķ' {
        assert!(c.is_lowercase() == (c as u32 % 2 == 1));
    }
    assert!(!c.is_lowercase() || !c.is_uppercase());
}
