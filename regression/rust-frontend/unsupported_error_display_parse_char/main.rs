fn main() {
    let error = "ab".parse::<char>().unwrap_err();
    assert!(error.to_string() == "too many characters in string");
}
