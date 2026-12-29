fn main() {
    let from = String::from("a");
    assert!("ab".replace(&from, "c") == "cb");
}
