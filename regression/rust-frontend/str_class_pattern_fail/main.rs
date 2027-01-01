fn main() {
    // 'é' takes two bytes.
    assert!("né3".find(char::is_numeric) == Some(2));
}
