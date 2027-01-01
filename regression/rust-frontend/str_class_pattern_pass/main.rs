fn main() {
    assert!("né3".find(char::is_numeric) == Some(3));
    assert!("½né3".trim_matches(char::is_numeric) == "né");
    assert!("né3".chars().all(char::is_alphanumeric));
    let digits = "a½b3".chars().filter(|c| c.is_numeric()).count();
    assert!(digits == 2);
}
