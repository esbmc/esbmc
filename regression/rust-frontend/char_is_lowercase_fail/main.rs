fn main() {
    let c = esbmc::any_char();
    // 'ĸ' breaks the alternation.
    if 'Ā' <= c && c <= 'ĸ' {
        assert!(c.is_lowercase() == (c as u32 % 2 == 1));
    }
}
