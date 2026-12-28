fn main() {
    // A partial match before the match, from both ends.
    assert!("aaab".find("aab") == Some(1));
    assert!("abbb".rfind("abb") == Some(0));
    // Matches do not overlap, so the two ends differ.
    assert!("aaa".find("aa") == Some(0));
    assert!("aaa".rfind("aa") == Some(1));
    assert!("aaa".matches("aa").count() == 1);
    // An empty pattern matches at each character boundary.
    assert!("\u{e9}a".find("") == Some(0));
    assert!("\u{e9}a".rfind("") == Some(3));
    assert!("\u{e9}a".matches("").count() == 3);
    assert!("ab".find("abc").is_none() && "".find("a").is_none());
}
