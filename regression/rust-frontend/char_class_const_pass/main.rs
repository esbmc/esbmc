fn main() {
    assert!('é'.is_alphabetic() && 'あ'.is_alphabetic() && '𝒜'.is_alphabetic());
    assert!(!'×'.is_alphabetic() && !'…'.is_alphabetic() && !'🦀'.is_alphabetic());
    assert!('½'.is_numeric() && '٣'.is_numeric() && '①'.is_numeric());
    assert!(!'é'.is_numeric() && !'三'.is_numeric());
    // Ranges where every second character is a letter: 0x386 and 0x388, not 0x387.
    assert!('Ά'.is_alphabetic() && !'\u{387}'.is_alphabetic() && 'Έ'.is_alphabetic());
    assert!('ß'.is_lowercase() && 'Ω'.is_uppercase() && !'あ'.is_lowercase());
    assert!('\u{2003}'.is_whitespace() && !'\u{200B}'.is_whitespace());
}
