fn main() {
    let c = esbmc::any_char();
    let alphabetic = c.is_alphabetic();
    if c <= '\u{2C5}' {
        let expected = matches!(c, 'a'..='z' | 'A'..='Z' | 'ª' | 'µ' | 'º' | 'À'..='Ö')
            || matches!(c, 'Ø'..='ö' | 'ø'..='\u{2C1}');
        assert!(alphabetic == expected);
    }
    assert!(!alphabetic || c <= '\u{33479}');
}
