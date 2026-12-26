fn main() {
    let pattern = String::from("b");
    assert!("ab".find(&pattern) == Some(1));
}
