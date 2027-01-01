fn main() {
    // std copies separators of up to 4 bytes in loops of their own.
    let parts = ["a", "", "bc"];
    assert!(parts.join("") == "abc");
    assert!(parts.join("-") == "a--bc");
    assert!(parts.join(", ") == "a, , bc");
    assert!(["one"].join("-") == "one");
    let none: [&str; 0] = [];
    assert!(none.join("-").is_empty());
}
