fn main() {
    let (name, owned, letter, yes) = ("ab", String::from("cd"), 'é', true);
    assert!(format!("{name:4}|{owned:>4}|{name:-^5}").as_str() == "ab  |  cd|-ab--");
    // The width counts characters, not bytes, and `0` does not apply to text.
    assert!(format!("{letter:3}|{yes:>5}|{yes:<5?}|{name:04}").as_str() == "é  | true|true |ab  ");
    assert!(format!("{name:1}").as_str() == "ab");
}
