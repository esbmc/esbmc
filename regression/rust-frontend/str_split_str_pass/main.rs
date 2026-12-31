fn main() {
    let mut parts = "a::bc::".split("::");
    assert!(parts.next() == Some("a"));
    assert!(parts.next() == Some("bc"));
    assert!(parts.next() == Some(""));
    assert!(parts.next().is_none());
    assert!("a::b::c".rsplit_once("::") == Some(("a::b", "c")));
    assert!("a::b::c".split_once("::") == Some(("a", "b::c")));
    assert!("abab".trim_start_matches("ab").is_empty());
    assert!("k=v".splitn(2, "=").count() == 2);
}
