fn main() {
    let mut t = String::from("a");
    "bc".clone_into(&mut t);
    assert!(t.len() == 2);
}
