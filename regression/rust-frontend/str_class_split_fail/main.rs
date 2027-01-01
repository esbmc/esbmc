fn main() {
    let mut parts = "é½b".split(char::is_alphabetic);
    // The text before 'é' is empty.
    assert!(parts.next() == Some("½"));
}
