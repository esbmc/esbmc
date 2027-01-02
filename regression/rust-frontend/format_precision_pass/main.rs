fn main() {
    let (name, wide, count) = ("abc", String::from("é→z"), 1234u16);
    assert!(format!("{name:.2}|{name:.0}|{name:.3}|{name:.9}").as_str() == "ab||abc|abc");
    // It counts characters, not bytes.
    assert!(format!("{wide:.1}|{wide:.2}").as_str() == "é|é→");
    // The text is truncated first, then padded.
    assert!(format!("{name:4.1}|{name:*>4.2}|{wide:-^5.2}").as_str() == "a   |**ab|-é→--");
    // Integers and the `Debug` of text ignore it.
    assert!(format!("{count:.2}|{count:06.2}|{name:.1?}").as_str() == "1234|001234|\"abc\"");
}
