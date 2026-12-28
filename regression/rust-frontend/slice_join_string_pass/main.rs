fn main() {
    let words = [String::from("ab"), String::new(), String::from("c")];
    assert!(words.join("/") == "ab//c");
    assert!(words[..2].join("::") == "ab::");
    assert!(words[0] == "ab");
}
