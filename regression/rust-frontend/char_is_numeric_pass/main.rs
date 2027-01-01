fn main() {
    let c = esbmc::any_char();
    let numeric = c.is_numeric();
    if c <= '\u{65F}' {
        assert!(numeric == matches!(c, '0'..='9' | '²' | '³' | '¹' | '¼'..='¾'));
    }
    assert!(!numeric || c <= '\u{1FBF9}');
}
