fn main() {
    let name = "abc";
    let s = format!("{name:.2}");
    assert!(s.len() == 2);
}
