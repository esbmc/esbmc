fn main() {
    // std copies separators of up to 4 bytes in loops of their own.
    let parts = ["a", "", "bc"];
    assert!(parts.join("") == "abc");
    assert!(parts.join("-") == "a--bc");
    assert!(parts.join(", ") == "a, , bc");
    assert!(parts.join("\u{20ac}") == "a\u{20ac}\u{20ac}bc");
    assert!(parts.join("1234") == "a12341234bc");
    assert!(parts.join("12345") == "a1234512345bc");
    assert!(["one"].join("-") == "one");
    let none: [&str; 0] = [];
    assert!(none.join("-").is_empty());
}
