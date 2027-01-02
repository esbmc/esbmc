use std::collections::HashSet;

fn main() {
    let mut s = HashSet::new();
    s.insert(String::from("a"));
    assert!(s.contains("a") && !s.contains("b"));
    assert!(s.take("a").as_deref() == Some("a"));
    let words = HashSet::from(["x", "yz"]);
    assert!(words.contains("yz") && !words.contains("y"));
}
