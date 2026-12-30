fn main() {
    assert!("aZ@[`{\u{e9}".to_ascii_uppercase() == "AZ@[`{\u{e9}");
    assert!("Az@[`{\u{c9}".to_ascii_lowercase() == "az@[`{\u{c9}");
    let text = String::from("aB");
    assert!(text.to_ascii_uppercase() == "AB" && text == "aB");
}
