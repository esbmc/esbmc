fn main() {
    // rustc would put a literal argument into the text.
    let (zero, yes, no, accent) = (0i64, true, false, 'é');
    assert!(format!("{}{}{}", i8::MIN, zero, u16::MAX).as_str() == "-128065535");
    assert!(format!("{} {:?} {}", yes, no, accent).as_str() == "true false é");
    assert!(format!("{{}}").as_str() == "{}");
    assert!(format!("").is_empty());
}
