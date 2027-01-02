fn main() {
    let text = "".parse::<i8>().unwrap_err().to_string();
    assert!(text == "cannot parse integer from empty string");
    let text = "1x".parse::<i8>().unwrap_err().to_string();
    assert!(text == "invalid digit found in string");
    let text = "128".parse::<i8>().unwrap_err().to_string();
    assert!(text == "number too large to fit in target type");
    let text = "-129".parse::<i8>().unwrap_err().to_string();
    assert!(text == "number too small to fit in target type");
}
