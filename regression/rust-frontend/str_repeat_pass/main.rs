fn main() {
    assert!("ab".repeat(5) == "ababababab");
    assert!("\u{e9}".repeat(2) == "\u{e9}\u{e9}");
    assert!("ab".repeat(0).is_empty());
    assert!("".repeat(3).is_empty());
}
