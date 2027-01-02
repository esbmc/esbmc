fn main() {
    let c = esbmc::any_char();
    let mut lower = c.to_lowercase();
    assert!(lower.len() == if c == 'İ' { 2 } else { 1 });
    let first = lower.next().unwrap();
    if c >= 'Α' && c <= 'Ω' && c != '\u{3A2}' {
        assert!(first as u32 == c as u32 + 32);
    }
    if c.is_ascii() {
        assert!(first == c.to_ascii_lowercase());
    }
    assert!('İ'.to_lowercase().eq(['i', '\u{307}']));
}
