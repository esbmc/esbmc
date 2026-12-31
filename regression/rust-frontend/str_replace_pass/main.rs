fn main() {
    // std replaces one ASCII character by another in a loop of its own.
    assert!("a-b-".replace('-', "+") == "a+b+");
    assert!("a-b".replace("-", "+") == "a+b");
    assert!("a::b".replace("::", "") == "ab");
    assert!("aaa".replace("aa", "b") == "ba");
    assert!("ab".replace("", "-") == "-a-b-");
    assert!("ab".replace("c", "de") == "ab");
    assert!("a\u{e9}".replace("\u{e9}", "e") == "ae");
    assert!("".replace("a", "b").is_empty());
}
