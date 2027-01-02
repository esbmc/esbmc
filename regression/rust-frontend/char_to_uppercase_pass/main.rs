fn main() {
    let c = esbmc::any_char();
    let first = c.to_uppercase().next().unwrap();
    if c <= '\u{FF}' {
        let expected = match c {
            'a'..='z' | 'à'..='ö' | 'ø'..='þ' => (c as u8 - 32) as char,
            'ß' => 'S',
            'µ' => '\u{39C}',
            'ÿ' => 'Ÿ',
            _ => c,
        };
        assert!(first == expected);
    }
    assert!('ß'.to_uppercase().eq(['S', 'S']));
}
