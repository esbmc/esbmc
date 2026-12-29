fn main() {
    let name = "abc";
    assert!(format!("{name:4.2}").as_str() == "abc ");
}
